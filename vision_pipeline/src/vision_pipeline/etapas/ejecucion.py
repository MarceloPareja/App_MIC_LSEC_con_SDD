"""Ejecución transaccional común a las cuatro etapas del pipeline local."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .bloqueo import BloqueoSalida
from .comun import ErrorEtapa, ahora_iso, dependencias_relevantes, nuevo_run_id
from .configuracion import (
    ConfiguracionEtapas,
    RutasResueltas,
    confirmar_salida_configurada,
    resolver_rutas,
)
from .manifests import (
    crear_entrada_salida,
    crear_manifest,
    escribir_manifest_atomico,
    leer_manifest,
    marcar_completado,
    marcar_fallido,
    reemplazar_salida,
)


@dataclass
class ContextoEtapa:
    """Estado mutable de una ejecución de etapa dentro de su transacción."""

    etapa: str
    config: ConfiguracionEtapas
    rutas: RutasResueltas
    base_dir: Path
    base_manifest: Path
    salida: Path
    temporal: Path
    lock: BloqueoSalida
    manifest: dict[str, Any]
    config_path: str | Path | None = None
    manifest_fallido_path: Path | None = None
    manifest_incompleto_path: Path | None = None
    _publicado: bool = field(default=False, init=False)
    _cerrado: bool = field(default=False, init=False)

    def entrada(
        self,
        ruta: str | Path,
        kind: str,
        *,
        ruta_fisica: str | Path | None = None,
        count: int | None = None,
    ) -> dict[str, Any]:
        """Registra una entrada con ruta relativa a la base del manifest."""

        entrada = crear_entrada_salida(
            ruta,
            kind,
            base_dir=self.base_manifest,
            ruta_fisica=ruta_fisica,
            count=count,
        )
        self.manifest["inputs"].append(entrada)
        return entrada

    def completar(
        self,
        *,
        rutas_salida: list[tuple[str | Path, str, int | None]],
        rendimiento: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Valida la salida temporal, escribe su manifest y la publica atómicamente."""

        if self._cerrado or self._publicado:
            raise ErrorEtapa("La transacción ya fue finalizada", codigo="transaccion_cerrada")
        salidas: list[dict[str, Any]] = []
        vistos: set[str] = set()
        salida_resuelta = self.salida.resolve()
        for ruta, kind, count in rutas_salida:
            ruta_resuelta = Path(ruta).resolve()
            ruta_fisica: Path | None = None
            try:
                relativa_salida = ruta_resuelta.relative_to(salida_resuelta)
            except ValueError:
                relativa_salida = None
            if relativa_salida is not None:
                ruta_fisica = (
                    self.temporal
                    if relativa_salida == Path(".")
                    else self.temporal / relativa_salida
                )
            entrada = crear_entrada_salida(
                ruta,
                kind,
                base_dir=self.base_manifest,
                ruta_fisica=ruta_fisica,
                count=count,
            )
            if entrada["path"] in vistos:
                continue
            vistos.add(entrada["path"])
            salidas.append(entrada)
        marcar_completado(
            self.manifest,
            salidas=salidas,
            rendimiento=rendimiento,
        )
        escribir_manifest_atomico(self.temporal / "manifest.json", self.manifest)
        reemplazar_salida(
            self.temporal,
            self.salida,
            salidas_permitidas=[self.salida],
        )
        self._publicado = True
        self._cerrado = True
        return self.manifest

    def _registrar_cierre(self, estado: str, codigo: str, mensaje: str) -> dict[str, Any]:
        if self._publicado:
            return self.manifest
        if self._cerrado and self.manifest.get("status") == estado:
            return self.manifest
        salida_manifest = self.manifest
        try:
            marcar_fallido(salida_manifest, codigo=codigo, mensaje=mensaje, estado=estado)
        except ErrorEtapa:
            salida_manifest = crear_manifest(
                self.etapa,
                self.manifest.get("configuration", {}),
                entradas=[],
                dependencias=self.manifest.get("dependencies", {}),
                run_id=self.manifest.get("run_id"),
                iniciado=self.manifest.get("started_at"),
            )
            marcar_fallido(salida_manifest, codigo=codigo, mensaje=mensaje, estado=estado)
        sufijo = "fallido" if estado == "fallido" else "incompleto"
        destino = self.salida.with_name(f"{self.salida.name}.{sufijo}.json")
        escribir_manifest_atomico(destino, salida_manifest)
        if estado == "fallido":
            self.manifest_fallido_path = destino
        else:
            self.manifest_incompleto_path = destino
        self.manifest = salida_manifest
        self._cerrado = True
        return salida_manifest


@contextmanager
def transaccion_etapa(
    etapa: str,
    config: ConfiguracionEtapas,
    *,
    base_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    dependencias: dict[str, Any] | None = None,
) -> Iterator[ContextoEtapa]:
    """Adquiere el bloqueo, abre un temporal hermano y cierra la etapa con su manifest."""

    rutas = resolver_rutas(config, base_dir=base_dir)
    base_actual = (
        Path(base_dir).expanduser().resolve()
        if base_dir is not None
        else Path.cwd().resolve()
    )
    salida = confirmar_salida_configurada(
        rutas.salida(etapa),
        etapa=etapa,
        config=config,
        base_dir=base_actual,
    )
    run_id = nuevo_run_id(etapa)
    deps = dict(dependencias) if dependencias is not None else dependencias_relevantes(())
    manifest = crear_manifest(etapa, {}, dependencias=deps, run_id=run_id)
    lock = BloqueoSalida(salida, etapa=etapa, run_id=run_id).__enter__()
    temporal = salida.with_name(f".{salida.name}.tmp-{run_id}")
    if temporal.exists():
        shutil.rmtree(temporal, ignore_errors=True)
    temporal.mkdir(parents=True, exist_ok=False)
    contexto = ContextoEtapa(
        etapa=etapa,
        config=config,
        rutas=rutas,
        base_dir=base_actual,
        base_manifest=rutas.base_manifest,
        salida=salida,
        temporal=temporal,
        lock=lock,
        manifest=manifest,
        config_path=config_path,
    )
    try:
        yield contexto
    except KeyboardInterrupt as exc:
        contexto._registrar_cierre(
            "incompleto", "interrupcion", "ejecución interrumpida por el usuario"
        )
        shutil.rmtree(temporal, ignore_errors=True)
        exc.manifest = contexto.manifest  # type: ignore[attr-defined]
        raise
    except BaseException as exc:
        codigo = getattr(exc, "codigo", None) or "error_etapa"
        mensaje = str(exc)
        contexto._registrar_cierre("fallido", str(codigo), mensaje)
        shutil.rmtree(temporal, ignore_errors=True)
        if isinstance(exc, ErrorEtapa):
            exc.manifest = contexto.manifest
            exc.ruta_manifest = (
                contexto.manifest_fallido_path
                if contexto.manifest["status"] == "fallido"
                else contexto.manifest_incompleto_path
            )
        raise
    finally:
        if not contexto._publicado:
            shutil.rmtree(temporal, ignore_errors=True)
        lock.liberar()


def cargar_manifest_previo_si_existe(
    ruta: str | Path,
) -> dict[str, Any] | None:
    """Lee el manifest existente de una salida sin exigir que esté completado."""

    destino = Path(ruta)
    if destino.is_dir():
        destino = destino / "manifest.json"
    if not destino.is_file():
        return None
    return leer_manifest(destino)
