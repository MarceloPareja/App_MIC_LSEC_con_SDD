"""Bloqueo exclusivo por carpeta de salida mediante archivo hermano ``<salida>.lock``."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .comun import ErrorEtapa, ahora_iso


class ErrorSalidaEnUso(ErrorEtapa):
    """Otra ejecución posee el bloqueo de la salida configurada."""

    def __init__(self, salida: Path, propietario: dict[str, Any] | None = None) -> None:
        detalle = ""
        if propietario:
            pid = propietario.get("pid")
            inicio = propietario.get("iniciado")
            detalle = f" (pid={pid}, iniciado={inicio})"
        super().__init__(
            f"La salida {salida} está bloqueada por otra ejecución{detalle}; "
            "espera a que termine o retira manualmente el lock huérfano",
            codigo="salida_en_uso",
        )
        self.salida = salida
        self.propietario = propietario


def ruta_bloqueo(salida: str | Path) -> Path:
    ruta = Path(salida)
    return ruta.with_name(f"{ruta.name}.lock")


def _leer_propietario(ruta: Path) -> dict[str, Any] | None:
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return datos if isinstance(datos, dict) else None


class BloqueoSalida:
    """Context manager que adquiere y libera el bloqueo exclusivo de una salida."""

    def __init__(
        self,
        salida: str | Path,
        *,
        etapa: str = "",
        run_id: str = "",
        descripcion: str = "",
    ) -> None:
        self.salida = Path(salida)
        self.ruta = ruta_bloqueo(self.salida)
        self.etapa = etapa
        self.run_id = run_id
        self.descripcion = descripcion
        self._token = ""
        self._adquirido = False

    def adquirir(self) -> Path:
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        contenido = json.dumps(
            {
                "etapa": self.etapa,
                "run_id": self.run_id,
                "pid": os.getpid(),
                "iniciado": ahora_iso(),
                "descripcion": self.descripcion,
            },
            ensure_ascii=False,
        )
        bandera = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            descriptor = os.open(self.ruta, bandera, 0o644)
        except FileExistsError as error:
            raise ErrorSalidaEnUso(
                self.salida, _leer_propietario(self.ruta)
            ) from error
        with os.fdopen(descriptor, "w", encoding="utf-8") as manejador:
            manejador.write(contenido)
            manejador.flush()
            os.fsync(manejador.fileno())
        self._token = self.run_id
        self._adquirido = True
        return self.ruta

    def liberar(self) -> None:
        if not self._adquirido:
            return
        try:
            self.ruta.unlink(missing_ok=True)
        finally:
            self._adquirido = False

    def __enter__(self) -> "BloqueoSalida":
        self.adquirir()
        return self

    def __exit__(self, tipo, valor, traza) -> None:
        self.liberar()


def adquirir_bloqueo(
    salida: str | Path, *, etapa: str = "", run_id: str = ""
) -> BloqueoSalida:
    bloqueo = BloqueoSalida(salida, etapa=etapa, run_id=run_id)
    bloqueo.adquirir()
    return bloqueo
