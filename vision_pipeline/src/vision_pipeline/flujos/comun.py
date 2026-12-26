"""Núcleo común de los flujos de entrenamiento y procesamiento.

Reúne errores recuperables, hashes canónicos, validación de raíces
autorizadas/ignoradas por Git, construcción de bloques de preprocesamiento,
normalización y reintentos de detección. No importa TensorFlow, scikit-learn
ni matplotlib al cargarse.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

from ..clasificacion.datos import ErrorClasificacion, orden_puntos_estandar

ESQUEMA_FLUJO_ENTRENAMIENTO = "flujos.entrenamiento/1.0"
VERSION_ESQUEMA_FLUJO = ESQUEMA_FLUJO_ENTRENAMIENTO
VERSION_NORMALIZACION = "hombros-v1"
VERSION_METADATA_DATASET = "1.1"
VERSION_KEYPOINTS = "1.0"
MAX_REINTENTOS_MEDIAPIPE = 3

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[4]

T = TypeVar("T")


class ErrorFlujo(ErrorClasificacion):
    """Error recuperable de un flujo de entrenamiento o procesamiento."""


class ErrorConfiguracion(ErrorFlujo):
    """La configuración del flujo no cumple el contrato."""


class ErrorFalloPersistente(ErrorFlujo):
    """Un paso operativo falló tras agotar sus reintentos."""

    def __init__(self, descripcion: str, motivo: str, intentos: int) -> None:
        super().__init__(
            f"{descripcion} falló de forma persistente tras {intentos} intentos: {motivo}"
        )
        self.descripcion = descripcion
        self.motivo = motivo
        self.intentos = intentos


class ErrorProcesamiento(ErrorFlujo):
    """Error de contrato o entrada del flujo de procesamiento."""


def hash_canonico(valor: Any) -> str:
    """SHA-256 de una estructura JSON canónica (claves ordenadas, sin espacios)."""

    canonical = json.dumps(
        valor, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def raiz_repositorio() -> Path:
    return RAIZ_REPOSITORIO


def _ruta_relativa_segura(ruta: Path, raiz: Path) -> Path | None:
    try:
        return ruta.resolve().relative_to(raiz.resolve())
    except ValueError:
        return None


def ruta_ignorada_por_git(ruta: str | Path, *, repo: Path | None = None) -> bool:
    """Indica si una ruta del repositorio cae en una salida ignorada por Git."""

    raiz = (repo or RAIZ_REPOSITORIO).resolve()
    relativa = _ruta_relativa_segura(Path(ruta), raiz)
    if relativa is None:
        return False
    partes = relativa.parts
    if not partes:
        return False
    primera = partes[0]
    if primera in {"out", "dataset", "test_videos", "captures"}:
        return True
    if primera.startswith("dataset_out"):
        return True
    if primera in {"metricas"} and len(partes) > 1 and partes[1] == "salidas":
        return True
    if primera.startswith(".venv"):
        return True
    if primera == "vision_pipeline":
        if len(partes) >= 2 and partes[1] == "out":
            return True
        # Salidas de trabajo dentro del proyecto también pueden ser ignoradas
        # por los patrones out/, dataset_out*/ y .venv*.
        if len(partes) >= 2 and (
            partes[1] == "dataset_out" or partes[1].startswith("dataset_out_")
        ):
            return True
    if primera == "ejecuciones-modelo":
        if len(partes) == 1:
            return True
        if len(partes) == 2 and partes[1] in {"PLANTILLA_INFORME.md", ".gitkeep"}:
            return False
        return True
    return False


def validar_ruta_salida(
    ruta: str | Path,
    *,
    base_dir: str | Path,
    raiz_dataset: str | Path | None = None,
    descripcion: str = "salida",
) -> Path:
    """Resuelve una salida y exige que quede dentro de raíces permitidas."""

    resuelta = Path(ruta).expanduser()
    if not resuelta.is_absolute():
        resuelta = (Path(base_dir).expanduser() / resuelta).resolve()
    else:
        resuelta = resuelta.resolve()
    if raiz_dataset is not None:
        raiz_ds = Path(raiz_dataset).expanduser().resolve()
        if resuelta == raiz_ds or raiz_ds in resuelta.parents:
            raise ErrorConfiguracion(
                f"La ruta de {descripcion} no puede estar dentro de la raíz de "
                f"videos originales: {resuelta}"
            )
    repo = RAIZ_REPOSITORIO.resolve()
    relativa = _ruta_relativa_segura(resuelta, repo)
    if relativa is not None:
        if not ruta_ignorada_por_git(resuelta, repo=repo):
            raise ErrorConfiguracion(
                f"La ruta de {descripcion} debe estar en una raíz ignorada por Git "
                f"(out/, dataset_out*/, ejecuciones-modelo/<id>/, etc.): {resuelta}"
            )
        return resuelta
    base = Path(base_dir).expanduser().resolve()
    temporal = Path(tempfile.gettempdir()).expanduser().resolve()
    if (
        resuelta == base
        or base in resuelta.parents
        or resuelta == temporal
        or temporal in resuelta.parents
    ):
        return resuelta
    raise ErrorConfiguracion(
        f"La ruta de {descripcion} queda fuera de las raíces autorizadas: {resuelta}"
    )


def resolver_ruta_config(ruta: str | Path, base_dir: str | Path) -> Path:
    """Resuelve configuraciones relativas a la base y exige que existan."""

    candidato = Path(ruta).expanduser()
    if not candidato.is_absolute():
        candidato = Path(base_dir).expanduser() / candidato
    candidato = candidato.resolve()
    if not candidato.is_file():
        raise ErrorConfiguracion(f"No existe el archivo de configuración: {candidato}")
    return candidato


def reintentar(
    funcion: Callable[[], T],
    *,
    max_intentos: int = MAX_REINTENTOS_MEDIAPIPE,
    descripcion: str = "detección MediaPipe",
    es_transitorio: Callable[[Exception], bool] | None = None,
    registro: list[dict[str, Any]] | None = None,
) -> T:
    """Ejecuta ``funcion`` con reintentos; lanza ``ErrorFalloPersistente`` al agotar."""

    intentos_max = max(1, int(max_intentos))
    ultimo: Exception | None = None
    for intento in range(1, intentos_max + 1):
        try:
            return funcion()
        except Exception as error:  # noqa: BLE001 - se filtra por es_transitorio
            ultimo = error
            if es_transitorio is not None and not es_transitorio(error):
                raise ErrorFalloPersistente(descripcion, str(error), intento) from error
            if registro is not None:
                registro.append(
                    {
                        "evento": "reintento_deteccion",
                        "descripcion": descripcion,
                        "intento": intento,
                        "max_intentos": intentos_max,
                        "motivo": str(error),
                    }
                )
            if intento >= intentos_max:
                break
    motivo = str(ultimo) if ultimo is not None else "error desconocido"
    raise ErrorFalloPersistente(descripcion, motivo, intentos_max) from ultimo


def construir_preprocesamiento(dataset_config: Any) -> dict[str, Any]:
    """Extrae el subconjunto de ``dataset.json`` compartido por ambos flujos."""

    if hasattr(dataset_config, "model_dump"):
        datos = dataset_config.model_dump(mode="json")
    else:
        datos = dict(dataset_config)
    bloque = {
        "crop": datos.get("crop", {}),
        "mask": datos.get("mask", {}),
        "mirror": bool(datos.get("mirror", False)),
        "landmarks": datos.get("landmarks", {}),
        "sampling": datos.get("sampling", {}),
        "version_metadata": VERSION_METADATA_DATASET,
        "version_keypoints": VERSION_KEYPOINTS,
    }
    bloque["hash_preprocesamiento"] = hash_canonico(bloque)
    return bloque


def construir_filtros(dataset_config: Any) -> list[dict[str, Any]]:
    """Lista ordenada de filtros activos con sus parámetros efectivos."""

    if hasattr(dataset_config, "model_dump"):
        datos = dataset_config.model_dump(mode="json")
    else:
        datos = dict(dataset_config)
    filtros: list[dict[str, Any]] = []
    for item in datos.get("filters", []):
        if not isinstance(item, dict) or not item.get("enabled", True):
            continue
        parametros = {
            clave: valor
            for clave, valor in item.items()
            if clave not in {"name", "enabled"}
        }
        filtros.append({"nombre": str(item.get("name")), "parametros": parametros})
    return filtros


def construir_normalizacion(config_clasificacion: dict[str, Any]) -> dict[str, Any]:
    """Bloque canónico de normalización y orden de puntos del clasificador."""

    normalizacion = dict(config_clasificacion.get("normalizacion", {}))
    orden = orden_puntos_estandar(config_clasificacion)
    return {
        "version_normalizacion": str(
            normalizacion.get(
                "version_normalizacion",
                config_clasificacion.get("version_normalizacion", VERSION_NORMALIZACION),
            )
        ),
        "puntos_hombros": list(
            normalizacion.get("puntos_hombros", ["left_shoulder", "right_shoulder"])
        ),
        "epsilon_escala": float(normalizacion.get("epsilon_escala", 1e-6)),
        "mascara_visibilidad_minima": float(
            normalizacion.get("mascara_visibilidad_minima", 0.0)
        ),
        "orden_puntos": orden,
    }


def huella_preprocesamiento(
    dataset_config: Any, config_clasificacion: dict[str, Any]
) -> dict[str, Any]:
    """Resumen canónico usado para verificar paridad entrenamiento/procesamiento."""

    return {
        "preprocesamiento": construir_preprocesamiento(dataset_config),
        "filtros": construir_filtros(dataset_config),
        "normalizacion": construir_normalizacion(config_clasificacion),
    }


def validar_raices_incluidas(
    rutas: Iterable[str | Path], raices: Iterable[str | Path]
) -> None:
    """Comprueba que todas las rutas estén dentro de alguna raíz autorizada."""

    bases = [Path(r).expanduser().resolve() for r in raices]
    for ruta in rutas:
        resuelta = Path(ruta).expanduser().resolve()
        if not any(resuelta == base or base in resuelta.parents for base in bases):
            raise ErrorConfiguracion(
                f"Ruta fuera de raíces autorizadas: {resuelta}"
            )
