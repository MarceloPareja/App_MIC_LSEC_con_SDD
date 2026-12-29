"""Manifest JSON 1.0 de etapa, hashes SHA-256, validación y reemplazo transaccional."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from .comun import ErrorEtapa, ahora_iso, dependencias_relevantes, nuevo_run_id

ESQUEMA_VERSION = "1.0"
ETAPAS = ("preprocesamiento", "aumentacion", "entrenamiento", "inferencia")
ESTADOS = ("en_progreso", "completado", "fallido", "incompleto")
TIPOS_RECURSO = ("archivo", "directorio", "video", "dataset", "paquete", "manifest")
_CLAVES_MANIFEST = {
    "schema_version",
    "run_id",
    "stage",
    "status",
    "started_at",
    "finished_at",
    "inputs",
    "outputs",
    "configuration",
    "dependencies",
    "error",
    "rendimiento",
}
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
_ETAPAS_CON_RENDIMIENTO = {"preprocesamiento", "inferencia"}


class ErrorManifest(ErrorEtapa):
    """El manifest no cumple el esquema 1.0 o sus invariantes."""

    def __init__(self, mensaje: str) -> None:
        super().__init__(mensaje, codigo="manifest_invalido")


class ErrorContrato(ErrorEtapa):
    """El contrato de una etapa anterior no es consumible."""

    def __init__(self, mensaje: str, *, codigo: str = "contrato_invalido") -> None:
        super().__init__(mensaje, codigo=codigo)


class ErrorSalidaNoAutorizada(ErrorEtapa):
    """El reemplazo intenta escribir fuera de la salida configurada."""

    def __init__(self, mensaje: str) -> None:
        super().__init__(mensaje, codigo="salida_no_autorizada")


def validar_ruta_relativa(path: Any) -> str:
    """Valida una ruta relativa normalizada según el contrato 1.0."""

    if not isinstance(path, str) or not path:
        raise ErrorManifest("path debe ser una cadena no vacía")
    if "\x00" in path:
        raise ErrorManifest("path no puede contener caracteres nulos")
    if "\\" in path:
        raise ErrorManifest(f"path no puede contener barras invertidas: {path!r}")
    if path.startswith("/") or path.endswith("/"):
        raise ErrorManifest(f"path no puede ser absoluto ni terminar en '/': {path!r}")
    if ":" in path:
        raise ErrorManifest(f"path no puede contener ':' ni unidad Windows: {path!r}")
    if "//" in path:
        raise ErrorManifest(f"path no puede contener '//': {path!r}")
    partes = path.split("/")
    if any(parte in ("", ".", "..") for parte in partes):
        raise ErrorManifest(f"path contiene segmentos no normalizados: {path!r}")
    if re.match(r"^[A-Za-z]:", path):
        raise ErrorManifest(f"path no puede declarar unidad Windows: {path!r}")
    return path


def sha256_archivo(path: str | Path, bloque: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as manejador:
        while True:
            datos = manejador.read(bloque)
            if not datos:
                break
            digest.update(datos)
    return digest.hexdigest()


def _archivos_arbol(raiz: Path) -> list[Path]:
    """Lista archivos del árbol excluyendo el ``manifest.json`` de la raíz.

    El propio manifest vive dentro de la carpeta de salida; excluirlo evita
    una dependencia circular entre su hash y el contenido que describe.
    """

    archivos = [
        item
        for item in raiz.rglob("*")
        if item.is_file()
        and not (
            item.parent == raiz
            and item.name == "manifest.json"
        )
    ]
    return sorted(archivos, key=lambda item: item.relative_to(raiz).as_posix())


def sha256_arbol(path: str | Path) -> str:
    """Hash determinista de un árbol ordenado por ruta relativa posix."""

    raiz = Path(path)
    if not raiz.is_dir():
        raise ErrorManifest(f"Se esperaba un directorio para calcular el hash: {raiz}")
    digest = hashlib.sha256()
    for archivo in _archivos_arbol(raiz):
        relativa = archivo.relative_to(raiz).as_posix()
        digest.update(relativa.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_archivo(archivo)))
        digest.update(b"\n")
    return digest.hexdigest()


def contar_archivos(path: str | Path) -> int:
    raiz = Path(path)
    if raiz.is_dir():
        return len(_archivos_arbol(raiz))
    return 1


def hash_recurso(path: str | Path, kind: str) -> str:
    if kind not in TIPOS_RECURSO:
        raise ErrorManifest(f"kind inválido: {kind!r}")
    ruta = Path(path)
    if kind in ("directorio", "dataset", "paquete"):
        return sha256_arbol(ruta)
    if not ruta.is_file():
        raise ErrorManifest(f"No existe el archivo para {kind}: {ruta}")
    return sha256_archivo(ruta)


def crear_entrada_salida(
    ruta: str | Path,
    kind: str,
    *,
    base_dir: str | Path,
    ruta_fisica: str | Path | None = None,
    count: int | None = None,
) -> dict[str, Any]:
    """Crea una entrada ``{path, kind, sha256, count?}`` relativa a ``base_dir``."""

    if kind not in TIPOS_RECURSO:
        raise ErrorManifest(f"kind inválido: {kind!r}")
    base = Path(base_dir).resolve()
    final = Path(ruta).resolve()
    try:
        relativa = final.relative_to(base).as_posix()
    except ValueError as error:
        raise ErrorManifest(
            f"La ruta {final} no es relativa a la base del manifest {base}"
        ) from error
    validar_ruta_relativa(relativa)
    fisica = Path(ruta_fisica) if ruta_fisica is not None else final
    if not fisica.exists():
        raise ErrorManifest(f"No existe el recurso a registrar: {fisica}")
    sha = hash_recurso(fisica, kind)
    entrada: dict[str, Any] = {"path": relativa, "kind": kind, "sha256": sha}
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ErrorManifest("count debe ser un entero >= 0")
        entrada["count"] = count
    elif fisica.is_dir():
        entrada["count"] = contar_archivos(fisica)
    return entrada


def _validar_fecha(valor: Any, campo: str) -> None:
    if not isinstance(valor, str) or not valor.strip():
        raise ErrorManifest(f"{campo} debe ser una fecha ISO-8601 con zona horaria")
    try:
        fecha = datetime.fromisoformat(valor.replace("Z", "+00:00"))
    except ValueError as error:
        raise ErrorManifest(f"{campo} no es una fecha ISO-8601 válida: {valor!r}") from error
    if fecha.tzinfo is None:
        raise ErrorManifest(f"{campo} debe incluir zona horaria")


def _validar_lista_recursos(lista: Any, campo: str) -> None:
    if not isinstance(lista, list):
        raise ErrorManifest(f"{campo} debe ser una lista")
    for posicion, item in enumerate(lista):
        prefijo = f"{campo}[{posicion}]"
        if not isinstance(item, dict):
            raise ErrorManifest(f"{prefijo} debe ser un objeto")
        extras = set(item) - {"path", "kind", "sha256", "count"}
        if extras:
            raise ErrorManifest(f"{prefijo} contiene claves no permitidas: {sorted(extras)}")
        for clave in ("path", "kind", "sha256"):
            if clave not in item:
                raise ErrorManifest(f"{prefijo} requiere {clave}")
        validar_ruta_relativa(item["path"])
        if item["kind"] not in TIPOS_RECURSO:
            raise ErrorManifest(f"{prefijo}.kind inválido: {item['kind']!r}")
        sha = item["sha256"]
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            raise ErrorManifest(f"{prefijo}.sha256 debe ser 64 hex minúsculas")
        if "count" in item:
            count = item["count"]
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ErrorManifest(f"{prefijo}.count debe ser un entero >= 0")


def _validar_rendimiento(valor: Any) -> None:
    if not isinstance(valor, dict):
        raise ErrorManifest("rendimiento debe ser un objeto")
    claves = {
        "unidad",
        "latencia_ms_media",
        "latencia_ms_p95",
        "tasa_unidad_s",
        "condiciones",
    }
    if set(valor) != claves:
        raise ErrorManifest(
            "rendimiento debe tener exactamente unidad, latencia_ms_media, "
            "latencia_ms_p95, tasa_unidad_s y condiciones"
        )
    if valor["unidad"] not in ("muestra", "video", "frame"):
        raise ErrorManifest("rendimiento.unidad inválida")
    for campo in ("latencia_ms_media", "latencia_ms_p95"):
        numero = valor[campo]
        if isinstance(numero, bool) or not isinstance(numero, (int, float)):
            raise ErrorManifest(f"rendimiento.{campo} debe ser numérico")
        if numero < 0 or numero != numero or numero in (float("inf"), float("-inf")):
            raise ErrorManifest(f"rendimiento.{campo} debe ser finito y >= 0")
    tasa = valor["tasa_unidad_s"]
    if isinstance(tasa, bool) or not isinstance(tasa, (int, float)):
        raise ErrorManifest("rendimiento.tasa_unidad_s debe ser numérico")
    if tasa <= 0 or tasa != tasa or tasa in (float("inf"), float("-inf")):
        raise ErrorManifest("rendimiento.tasa_unidad_s debe ser finito y > 0")
    condiciones = valor["condiciones"]
    if not isinstance(condiciones, dict):
        raise ErrorManifest("rendimiento.condiciones debe ser un objeto")
    for clave in ("equipo", "sistema_operativo", "descripcion_carga"):
        if clave not in condiciones:
            raise ErrorManifest(f"rendimiento.condiciones requiere {clave}")
        if not isinstance(condiciones[clave], str) or not condiciones[clave].strip():
            raise ErrorManifest(f"rendimiento.condiciones.{clave} debe ser texto no vacío")
    for clave, texto in condiciones.items():
        if not isinstance(texto, str):
            raise ErrorManifest(f"rendimiento.condiciones.{clave} debe ser texto")


def validar_manifest(datos: Any) -> dict[str, Any]:
    """Valida forma, tipos e invariantes de estado del manifest 1.0."""

    if not isinstance(datos, dict):
        raise ErrorManifest("El manifest debe ser un objeto JSON")
    extras = set(datos) - _CLAVES_MANIFEST
    if extras:
        raise ErrorManifest(f"El manifest contiene claves no permitidas: {sorted(extras)}")
    obligatorias = (
        "schema_version",
        "run_id",
        "stage",
        "status",
        "started_at",
        "inputs",
        "outputs",
        "configuration",
        "dependencies",
    )
    for clave in obligatorias:
        if clave not in datos:
            raise ErrorManifest(f"El manifest requiere {clave}")
    if datos["schema_version"] != ESQUEMA_VERSION:
        raise ErrorManifest(
            "Versión de esquema incompatible: "
            f"{datos['schema_version']!r}; se espera {ESQUEMA_VERSION!r}"
        )
    if not isinstance(datos["run_id"], str) or not datos["run_id"].strip():
        raise ErrorManifest("run_id debe ser texto no vacío")
    if datos["stage"] not in ETAPAS:
        raise ErrorManifest(f"stage inválido: {datos['stage']!r}")
    if datos["status"] not in ESTADOS:
        raise ErrorManifest(f"status inválido: {datos['status']!r}")
    _validar_fecha(datos["started_at"], "started_at")
    for campo in ("inputs", "outputs"):
        _validar_lista_recursos(datos[campo], campo)
    if not isinstance(datos["configuration"], dict):
        raise ErrorManifest("configuration debe ser un objeto")
    if not isinstance(datos["dependencies"], dict) or any(
        not isinstance(k, str) or not isinstance(v, str)
        for k, v in datos["dependencies"].items()
    ):
        raise ErrorManifest("dependencies debe ser un objeto de texto a texto")
    if "finished_at" not in datos or "error" not in datos:
        raise ErrorManifest("finished_at y error son obligatorios en el manifest")
    estado = datos["status"]
    error = datos["error"]
    finished = datos["finished_at"]
    if estado == "en_progreso":
        if finished is not None:
            raise ErrorManifest("en_progreso exige finished_at: null")
        if error is not None:
            raise ErrorManifest("en_progreso exige error: null")
    else:
        _validar_fecha(finished, "finished_at")
        if estado == "completado":
            if error is not None:
                raise ErrorManifest("completado exige error: null")
        else:
            if not isinstance(error, dict):
                raise ErrorManifest(f"{estado} exige error con code y message")
            if set(error) != {"code", "message"}:
                raise ErrorManifest("error debe tener exactamente code y message")
            for clave in ("code", "message"):
                if not isinstance(error[clave], str) or not error[clave].strip():
                    raise ErrorManifest(f"error.{clave} debe ser texto no vacío")
    rendimiento = datos.get("rendimiento")
    if estado == "completado" and datos["stage"] in _ETAPAS_CON_RENDIMIENTO:
        if rendimiento is None:
            raise ErrorManifest(
                f"El manifest completado de {datos['stage']} requiere rendimiento"
            )
    if rendimiento is not None:
        _validar_rendimiento(rendimiento)
    return datos


def crear_manifest(
    etapa: str,
    configuracion: dict[str, Any] | None = None,
    *,
    entradas: list[dict[str, Any]] | None = None,
    dependencias: dict[str, str] | None = None,
    run_id: str | None = None,
    estado: str = "en_progreso",
    iniciado: str | None = None,
) -> dict[str, Any]:
    if etapa not in ETAPAS:
        raise ErrorManifest(f"stage inválido: {etapa!r}")
    if estado not in ESTADOS:
        raise ErrorManifest(f"status inválido: {estado!r}")
    return {
        "schema_version": ESQUEMA_VERSION,
        "run_id": run_id or nuevo_run_id(etapa),
        "stage": etapa,
        "status": estado,
        "started_at": iniciado or ahora_iso(),
        "finished_at": None,
        "inputs": list(entradas or []),
        "outputs": [],
        "configuration": dict(configuracion or {}),
        "dependencies": dict(dependencias or dependencias_relevantes(())),
        "error": None,
    }


def marcar_completado(
    manifest: dict[str, Any],
    *,
    salidas: list[dict[str, Any]],
    rendimiento: dict[str, Any] | None = None,
    configuracion: dict[str, Any] | None = None,
    finished_at: str | None = None,
) -> dict[str, Any]:
    manifest["status"] = "completado"
    manifest["finished_at"] = finished_at or ahora_iso()
    manifest["error"] = None
    manifest["outputs"] = list(salidas)
    if configuracion is not None:
        manifest["configuration"] = dict(configuracion)
    if rendimiento is not None:
        manifest["rendimiento"] = rendimiento
    validar_manifest(manifest)
    return manifest


def marcar_fallido(
    manifest: dict[str, Any],
    *,
    codigo: str,
    mensaje: str,
    estado: str = "fallido",
    finished_at: str | None = None,
) -> dict[str, Any]:
    if estado not in ("fallido", "incompleto"):
        raise ErrorManifest("estado de cierre debe ser fallido o incompleto")
    manifest["status"] = estado
    manifest["finished_at"] = finished_at or ahora_iso()
    manifest["error"] = {"code": str(codigo), "message": str(mensaje)}
    manifest["outputs"] = []
    validar_manifest(manifest)
    return manifest


def escribir_manifest_atomico(ruta: str | Path, manifest: dict[str, Any]) -> Path:
    """Valida y escribe el manifest de forma atómica mediante archivo temporal."""

    validar_manifest(manifest)
    destino = Path(ruta)
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_name(
        f".{destino.name}.tmp-{uuid4().hex[:10]}"
    )
    try:
        temporal.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporal, destino)
    finally:
        temporal.unlink(missing_ok=True)
    return destino


def leer_manifest(ruta: str | Path) -> dict[str, Any]:
    destino = Path(ruta)
    if destino.is_dir():
        destino = destino / "manifest.json"
    if not destino.is_file():
        raise ErrorManifest(f"No existe el manifest: {destino}")
    try:
        datos = json.loads(destino.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ErrorManifest(f"Manifest ilegible {destino}: {error}") from error
    return validar_manifest(datos)


def _resolver_artefacto(path: str, base_dir: Path | None, manifest_dir: Path) -> Path:
    candidatos: list[Path] = []
    if base_dir is not None:
        candidatos.append(base_dir / path)
    candidatos.append(manifest_dir / path)
    for candidato in candidatos:
        if candidato.exists():
            return candidato
    return candidatos[0]


def verificar_artefactos(
    manifest: dict[str, Any],
    *,
    base_dir: str | Path | None = None,
    ruta_manifest: str | Path | None = None,
) -> list[str]:
    """Comprueba que las entradas/salidas existan y coincidan con su hash."""

    base = Path(base_dir).resolve() if base_dir is not None else None
    manifest_dir = (
        Path(ruta_manifest).resolve().parent
        if ruta_manifest is not None
        else Path.cwd().resolve()
    )
    errores: list[str] = []
    for campo in ("inputs", "outputs"):
        for item in manifest.get(campo, []):
            try:
                validar_ruta_relativa(item["path"])
            except ErrorManifest as error:
                errores.append(f"{campo}: {error}")
                continue
            ruta = _resolver_artefacto(item["path"], base, manifest_dir)
            if not ruta.exists():
                errores.append(f"{campo}: no existe {item['path']} ({ruta})")
                continue
            try:
                sha = hash_recurso(ruta, item["kind"])
            except ErrorManifest as error:
                errores.append(f"{campo}: {item['path']}: {error}")
                continue
            if sha != item["sha256"]:
                errores.append(
                    f"{campo}: hash incompatible en {item['path']} "
                    f"({sha} != {item['sha256']})"
                )
            if "count" in item and contar_archivos(ruta) != item["count"]:
                errores.append(
                    f"{campo}: conteo incompatible en {item['path']} "
                    f"({contar_archivos(ruta)} != {item['count']})"
                )
    return errores


def validar_manifest_etapa_anterior(
    ruta_manifest: str | Path,
    etapa_esperada: str,
    *,
    base_dir: str | Path | None = None,
    verificar: bool = True,
) -> dict[str, Any]:
    """Valida estado, etapa, versión y hashes del manifest de la etapa previa."""

    destino = Path(ruta_manifest)
    if destino.is_dir():
        destino = destino / "manifest.json"
    manifest = leer_manifest(destino)
    if manifest["stage"] != etapa_esperada:
        raise ErrorContrato(
            f"El manifest corresponde a {manifest['stage']!r} y se esperaba {etapa_esperada!r}",
            codigo="contrato_etapa",
        )
    if manifest["status"] != "completado":
        raise ErrorContrato(
            f"La etapa anterior {etapa_esperada!r} está en estado {manifest['status']!r}; "
            "solo se consume un manifest completado",
            codigo="estado_no_completado",
        )
    if verificar:
        errores = verificar_artefactos(
            manifest, base_dir=base_dir, ruta_manifest=destino
        )
        if errores:
            raise ErrorContrato(
                "Artefactos incompatibles con el manifest: " + "; ".join(errores),
                codigo="hash_incompatible",
            )
    return manifest


def _renombrar_con_reintentos(origen: Path, destino: Path, *, intentos: int = 6) -> None:
    """Renombra un directorio tolerando bloqueos transitorios de Windows tras cierre de procesos."""

    for intento in range(1, intentos + 1):
        try:
            origen.rename(destino)
            return
        except PermissionError:
            if intento >= intentos:
                raise
            time.sleep(0.05 * intento)


def reemplazar_salida(
    temporal: str | Path,
    salida: str | Path,
    *,
    salidas_permitidas: Iterable[str | Path] | None = None,
) -> Path:
    """Sustituye ``salida`` por ``temporal`` preservando la versión previa ante fallos.

    El reemplazo solo se autoriza si ``salida`` coincide con alguna ruta de
    ``salidas_permitidas`` (o es la única salida configurada por el llamador).
    Si el reemplazo falla o se interrumpe, se restaura la salida anterior.
    """

    ruta_temporal = Path(temporal).resolve()
    ruta_salida = Path(salida).resolve()
    if salidas_permitidas is None:
        permitidas = [ruta_salida]
    else:
        permitidas = [Path(item).resolve() for item in salidas_permitidas]
    if ruta_salida not in permitidas:
        raise ErrorSalidaNoAutorizada(
            f"La salida {ruta_salida} no está entre las salidas configuradas"
        )
    if ruta_temporal == ruta_salida:
        raise ErrorSalidaNoAutorizada("La ruta temporal no puede ser la salida final")
    if ruta_temporal.parent != ruta_salida.parent:
        raise ErrorSalidaNoAutorizada(
            "El directorio temporal debe ser hermano de la salida configurada"
        )
    if not ruta_temporal.exists():
        raise ErrorManifest(f"No existe el directorio temporal a publicar: {ruta_temporal}")

    respaldo: Path | None = None
    salida_existia = ruta_salida.exists()
    if salida_existia:
        respaldo = ruta_salida.with_name(
            f".{ruta_salida.name}.anterior-{uuid4().hex[:10]}"
        )
        _renombrar_con_reintentos(ruta_salida, respaldo)
    try:
        _renombrar_con_reintentos(ruta_temporal, ruta_salida)
    except BaseException:
        if salida_existia and respaldo is not None and respaldo.exists():
            if ruta_salida.exists():
                if ruta_salida.is_dir():
                    shutil.rmtree(ruta_salida, ignore_errors=True)
                else:
                    ruta_salida.unlink(missing_ok=True)
            _renombrar_con_reintentos(respaldo, ruta_salida)
        raise
    if respaldo is not None and respaldo.exists():
        if respaldo.is_dir():
            shutil.rmtree(respaldo, ignore_errors=True)
        else:
            respaldo.unlink(missing_ok=True)
    return ruta_salida
