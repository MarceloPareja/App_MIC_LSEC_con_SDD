"""Flujo desde un video externo hasta keypoints e inferencia TFLite.

El comando ``probar-video`` reutiliza el pipeline del dataset para extraer
keyframes Holistic de un video etiquetado fuera de ``dataset/`` y, si existe un
paquete TFLite válido, ejecuta la inferencia local sin modificar los datos de
entrenamiento.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable

from .datos import ErrorClasificacion

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[4]
DIRECTORIO_VIDEOS_POR_DEFECTO = RAIZ_REPOSITORIO / "test_videos"
SALIDA_POR_DEFECTO = RAIZ_REPOSITORIO / "out" / "videos_externos"
PAQUETE_POR_DEFECTO = RAIZ_REPOSITORIO / "out" / "glosas" / "paquete"
CONFIG_DATASET_POR_DEFECTO = (
    Path(__file__).resolve().parents[3] / "config" / "dataset.json"
)
ESTRATEGIAS_VALIDAS = ("uniform", "motion", "quality", "histogram")
MANIFEST_RELATIVO = (
    Path("lsec_lexical_level_1.0.0")
    / "lexical_level"
    / "manifests"
    / "lexical_level_manifest.csv"
)
ETIQUETA_SIN_DECLARAR = "sin_etiqueta"


def _slugificar(valor: str) -> str:
    from ..dataset.manifests import slugify

    return slugify(valor)


def descubrir_videos(directorio: str | Path) -> list[Path]:
    """Devuelve los videos ``.mp4`` de un directorio, ordenados por nombre."""

    raiz = Path(directorio).expanduser().resolve()
    if not raiz.is_dir():
        raise ErrorClasificacion(
            f"No existe el directorio de videos de prueba: {raiz}"
        )
    videos = [
        ruta
        for ruta in raiz.iterdir()
        if ruta.is_file() and ruta.suffix.lower() == ".mp4"
    ]
    return sorted(videos, key=lambda ruta: ruta.name.casefold())


def leer_etiquetas(ruta: str | Path) -> dict[str, str]:
    """Lee un CSV ``video,etiqueta`` y normaliza las claves de búsqueda."""

    archivo = Path(ruta).expanduser()
    if not archivo.is_file():
        return {}
    etiquetas: dict[str, str] = {}
    with archivo.open("r", encoding="utf-8-sig", newline="") as manejador:
        lector = csv.DictReader(manejador)
        campos = {
            (nombre or "").strip().casefold(): nombre
            for nombre in (lector.fieldnames or [])
        }
        campo_video = campos.get("video")
        campo_etiqueta = campos.get("etiqueta")
        if not campo_video or not campo_etiqueta:
            raise ErrorClasificacion(
                f"El CSV de etiquetas {archivo} debe tener columnas video,etiqueta"
            )
        for fila in lector:
            video = (fila.get(campo_video) or "").strip()
            etiqueta = (fila.get(campo_etiqueta) or "").strip()
            if not video or not etiqueta:
                continue
            etiquetas[video.casefold()] = etiqueta
            etiquetas[Path(video).stem.casefold()] = etiqueta
    return etiquetas


def _resolver_etiqueta(
    video: Path, etiquetas: dict[str, str], explicita: str | None
) -> str | None:
    if explicita is not None and explicita.strip():
        return explicita.strip()
    for clave in (video.name, video.stem):
        if clave.casefold() in etiquetas:
            return etiquetas[clave.casefold()]
    return None


PATRON_SAMPLE_ID = re.compile(r"^vb_\d{6}$")


def _sugerir_sample_id(video: Path) -> str:
    digest = hashlib.sha1(video.name.casefold().encode("utf-8")).hexdigest()
    numero = int(digest[:8], 16) % 1_000_000
    return f"vb_{numero:06d}"


def _recortar_video(
    video: Path,
    destino: Path,
    inicio_s: float | None,
    fin_s: float | None,
) -> Path:
    """Recorta ``[inicio_s, fin_s)`` a un MP4 temporal para muestrear la seña."""

    inicio = max(0.0, float(inicio_s or 0.0))
    fin = float(fin_s) if fin_s is not None else None
    if fin is not None and (not math.isfinite(fin) or fin <= inicio):
        raise ErrorClasificacion(
            "--fin debe ser mayor que --inicio y ambos deben ser finitos"
        )

    import cv2

    captura = cv2.VideoCapture(str(video))
    if not captura.isOpened():
        raise ErrorClasificacion(f"No se pudo abrir el video: {video}")
    try:
        fps = float(captura.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if ancho <= 0 or alto <= 0:
            raise ErrorClasificacion(
                f"No se pudieron leer las dimensiones del video: {video}"
            )
        destino.parent.mkdir(parents=True, exist_ok=True)
        escritor = cv2.VideoWriter(
            str(destino),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (ancho, alto),
        )
        if not escritor.isOpened():
            raise ErrorClasificacion(
                f"No se pudo crear el video recortado: {destino}"
            )
        inicio_frame = int(round(inicio * fps))
        fin_frame = None if fin is None else int(round(fin * fps))
        indice = 0
        escritos = 0
        try:
            while True:
                ok, cuadro = captura.read()
                if not ok:
                    break
                if indice >= inicio_frame and (
                    fin_frame is None or indice < fin_frame
                ):
                    if cuadro.shape[1] != ancho or cuadro.shape[0] != alto:
                        cuadro = cv2.resize(cuadro, (ancho, alto))
                    escritor.write(cuadro)
                    escritos += 1
                indice += 1
        finally:
            escritor.release()
    finally:
        captura.release()
    if escritos == 0:
        raise ErrorClasificacion(
            f"El recorte {inicio:.2f}s–{fin if fin is not None else 'final'} "
            f"no contiene cuadros de {video}"
        )
    return destino


def recortar_video(
    video: Path,
    destino: Path,
    inicio_s: float | None,
    fin_s: float | None,
) -> Path:
    """Utilidad pública reutilizable para recortar un segmento de video."""

    return _recortar_video(video, destino, inicio_s, fin_s)


def escribir_manifiesto(
    raiz_entrada: Path,
    sample_id: str,
    video: Path,
    etiqueta: str | None,
) -> Path:
    """Utilidad pública reutilizable para el manifiesto de video externo."""

    return _escribir_manifiesto(raiz_entrada, sample_id, video, etiqueta)


def _escribir_manifiesto(
    raiz_entrada: Path,
    sample_id: str,
    video: Path,
    etiqueta: str | None,
) -> Path:
    """Crea una mini-raíz de dataset con una fila de manifiesto para el video."""

    ruta_manifiesto = raiz_entrada / MANIFEST_RELATIVO
    ruta_manifiesto.parent.mkdir(parents=True, exist_ok=True)
    paquete_raiz = ruta_manifiesto.parents[2]
    try:
        video_relativo = os.path.relpath(video, paquete_raiz)
    except ValueError:
        # Distintas unidades en Windows: el manifiesto admite ruta absoluta.
        video_relativo = str(video)
    with ruta_manifiesto.open("w", encoding="utf-8", newline="") as manejador:
        escritor = csv.writer(manejador)
        escritor.writerow(
            [
                "sample_id",
                "video_path",
                "label_clean",
                "label_raw",
                "status",
                "split",
            ]
        )
        escritor.writerow(
            [
                sample_id,
                video_relativo,
                etiqueta or ETIQUETA_SIN_DECLARAR,
                etiqueta or "",
                "ok",
                "externo",
            ]
        )
    return ruta_manifiesto


def _estado_paquete(
    paquete_dir: Path,
) -> tuple[bool, str | None, list[str] | None]:
    """Comprueba si el paquete y su ``modelo.tflite`` existen para inferir."""

    if not paquete_dir.is_dir():
        return False, f"paquete_no_encontrado: {paquete_dir}", None
    ruta_metadata = paquete_dir / "metadata.json"
    if not ruta_metadata.is_file():
        return False, f"metadata_paquete_ausente: {ruta_metadata}", None
    try:
        metadatos = json.loads(ruta_metadata.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, f"metadata_paquete_invalido: {ruta_metadata}", None
    vocabulario = None
    if isinstance(metadatos, dict) and isinstance(metadatos.get("vocabulario"), list):
        vocabulario = [str(item) for item in metadatos["vocabulario"]]
    nombre_modelo = "modelo.tflite"
    if isinstance(metadatos, dict) and isinstance(metadatos.get("modelo"), str):
        nombre_modelo = metadatos["modelo"]
    ruta_modelo = paquete_dir / nombre_modelo
    if not ruta_modelo.is_file():
        return False, f"modelo_tflite_ausente: {ruta_modelo}", vocabulario
    return True, None, vocabulario


def _inferencia_omitida(motivo: str) -> dict[str, Any]:
    return {
        "estado": "omitida",
        "glosa": None,
        "confianza": None,
        "cobertura": None,
        "cobertura_por_grupo": {},
        "motivo": motivo,
        "version_modelo": None,
    }


def _resultado_fallido(
    *,
    video: Path,
    sample_id: str,
    directorio_salida: Path,
    etiqueta: str | None,
    motivo: str,
) -> dict[str, Any]:
    return {
        "video": str(video),
        "sample_id": sample_id,
        "directorio_salida": str(directorio_salida),
        "etiqueta_esperada": etiqueta,
        "etiqueta_en_vocabulario": None,
        "preparacion": {
            "estado": "fallido",
            "keypoints_path": None,
            "metadata_path": None,
            "frames": None,
            "motivo": motivo,
        },
        "inferencia": _inferencia_omitida(f"preparacion_fallida: {motivo}"),
        "acierto": None,
    }


def procesar_video_externo(
    video: str | Path,
    *,
    etiqueta: str | None = None,
    paquete: str | Path | None = None,
    salida: str | Path | None = None,
    sample_id: str | None = None,
    estrategia: str = "uniform",
    inicio: float | None = None,
    fin: float | None = None,
    config_dataset: str | Path | None = None,
    config_clasificacion: str | Path | None = None,
    constructor_dataset: Callable[[Any], Any] | None = None,
    creador_clasificador: Callable[[Path, dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Prepara un video externo y, si hay paquete TFLite, infiere su glosa."""

    if estrategia not in ESTRATEGIAS_VALIDAS:
        raise ErrorClasificacion(
            f"Estrategia inválida: {estrategia!r}; usa una de {', '.join(ESTRATEGIAS_VALIDAS)}"
        )
    ruta_video = Path(video).expanduser().resolve()
    if not ruta_video.is_file():
        raise FileNotFoundError(f"No existe el video: {ruta_video}")
    etiqueta_limpia = etiqueta.strip() if isinstance(etiqueta, str) and etiqueta.strip() else None
    identificador = (sample_id or "").strip() or _sugerir_sample_id(ruta_video)
    if not PATRON_SAMPLE_ID.fullmatch(identificador):
        raise ErrorClasificacion(
            f"sample_id inválido: {identificador!r}; el manifiesto léxico exige "
            "el formato vb_NNNNNN (por ejemplo vb_900001)"
        )

    raiz_salida = (
        Path(salida).expanduser().resolve()
        if salida is not None
        else SALIDA_POR_DEFECTO
    )
    directorio_trabajo = raiz_salida / _slugificar(ruta_video.stem)
    directorio_entrada = directorio_trabajo / "entrada"
    directorio_procesado = directorio_trabajo / "procesado"
    for directorio in (directorio_entrada, directorio_procesado):
        if directorio.exists():
            shutil.rmtree(directorio)
    directorio_entrada.mkdir(parents=True, exist_ok=True)

    try:
        video_a_procesar = ruta_video
        if inicio is not None or fin is not None:
            video_a_procesar = _recortar_video(
                ruta_video,
                directorio_entrada / "segmento.mp4",
                inicio,
                fin,
            )
        _escribir_manifiesto(
            directorio_entrada,
            identificador,
            video_a_procesar.resolve(),
            etiqueta_limpia,
        )
    except ErrorClasificacion as error:
        return _resultado_fallido(
            video=ruta_video,
            sample_id=identificador,
            directorio_salida=directorio_trabajo,
            etiqueta=etiqueta_limpia,
            motivo=str(error),
        )

    from ..dataset.builder import DatasetBuilder
    from ..dataset.config import load_dataset_config

    ruta_config_dataset = (
        Path(config_dataset).expanduser()
        if config_dataset is not None
        else CONFIG_DATASET_POR_DEFECTO
    )
    try:
        configuracion_dataset = load_dataset_config(ruta_config_dataset)
        constructor = constructor_dataset or DatasetBuilder
        constructor_instance = constructor(configuracion_dataset)
        resultado_build = constructor_instance.build(
            dataset_root=directorio_entrada,
            output_root=directorio_procesado,
            subsets=["lexical_level"],
            sample_ids=[identificador],
            strategies=[estrategia],
            force=True,
            ignore_audio=True,
        )
    except Exception as error:  # noqa: BLE001 - se reporta como preparación fallida
        return _resultado_fallido(
            video=ruta_video,
            sample_id=identificador,
            directorio_salida=directorio_trabajo,
            etiqueta=etiqueta_limpia,
            motivo=f"{type(error).__name__}: {error}",
        )

    entradas = list(getattr(resultado_build, "entries", []) or [])
    entrada = next(
        (
            item
            for item in entradas
            if getattr(item, "sample_id", None) == identificador
            and getattr(item, "variant", None) == estrategia
        ),
        None,
    )
    if entrada is None:
        return _resultado_fallido(
            video=ruta_video,
            sample_id=identificador,
            directorio_salida=directorio_trabajo,
            etiqueta=etiqueta_limpia,
            motivo=(
                "No se generó una entrada de dataset para el video externo "
                f"(sample_id={identificador}, estrategia={estrategia})"
            ),
        )
    if getattr(entrada, "status", None) == "failed" or not getattr(
        entrada, "keypoints_path", None
    ):
        motivo = getattr(entrada, "error", None) or (
            f"Preparación {getattr(entrada, 'status', 'desconocida')}: "
            "no se generaron keypoints"
        )
        return _resultado_fallido(
            video=ruta_video,
            sample_id=identificador,
            directorio_salida=directorio_trabajo,
            etiqueta=etiqueta_limpia,
            motivo=str(motivo),
        )

    ruta_keypoints = (
        directorio_procesado / str(entrada.keypoints_path)
    ).resolve()
    ruta_metadata = (
        (directorio_procesado / str(entrada.metadata_path)).resolve()
        if getattr(entrada, "metadata_path", None)
        else None
    )
    if not ruta_keypoints.is_file():
        return _resultado_fallido(
            video=ruta_video,
            sample_id=identificador,
            directorio_salida=directorio_trabajo,
            etiqueta=etiqueta_limpia,
            motivo=f"No existe el keypoints.json generado: {ruta_keypoints}",
        )

    salida_resultado: dict[str, Any] = {
        "video": str(ruta_video),
        "sample_id": identificador,
        "directorio_salida": str(directorio_trabajo),
        "etiqueta_esperada": etiqueta_limpia,
        "etiqueta_en_vocabulario": None,
        "preparacion": {
            "estado": "preparado",
            "keypoints_path": str(ruta_keypoints),
            "metadata_path": str(ruta_metadata) if ruta_metadata else None,
            "frames": getattr(entrada, "frames_count", None),
            "motivo": None,
        },
        "inferencia": _inferencia_omitida("sin_paquete"),
        "acierto": None,
    }

    ruta_paquete = (
        Path(paquete).expanduser().resolve()
        if paquete is not None
        else PAQUETE_POR_DEFECTO
    )
    disponible, motivo_paquete, vocabulario = _estado_paquete(ruta_paquete)
    if etiqueta_limpia is not None and vocabulario is not None:
        salida_resultado["etiqueta_en_vocabulario"] = (
            etiqueta_limpia in vocabulario
        )
    if not disponible:
        salida_resultado["inferencia"] = _inferencia_omitida(
            motivo_paquete or f"paquete_no_disponible: {ruta_paquete}"
        )
        return salida_resultado

    try:
        from .datos import cargar_configuracion
        from .importacion import cargar_secuencia_suelta

        configuracion_clasificacion = (
            cargar_configuracion(config_clasificacion)
            if config_clasificacion is not None
            else cargar_configuracion()
        )
        secuencia = cargar_secuencia_suelta(
            ruta_keypoints,
            directorio_procesado,
            configuracion_clasificacion,
        )
        if creador_clasificador is None:
            from .inferencia import ClasificadorLocal

            clasificador = ClasificadorLocal(
                ruta_paquete, config=configuracion_clasificacion
            )
        else:
            clasificador = creador_clasificador(
                ruta_paquete, configuracion_clasificacion
            )
        paquete_validado = getattr(clasificador, "paquete", None)
        vocabulario_paquete = getattr(paquete_validado, "vocabulario", None)
        if (
            etiqueta_limpia is not None
            and vocabulario_paquete is not None
            and hasattr(vocabulario_paquete, "__contains__")
        ):
            salida_resultado["etiqueta_en_vocabulario"] = (
                etiqueta_limpia in list(vocabulario_paquete)
            )
        resultado = clasificador.clasificar(secuencia)
        datos_resultado = (
            resultado.model_dump()
            if hasattr(resultado, "model_dump")
            else dict(resultado)
        )
        salida_resultado["inferencia"] = {
            "estado": datos_resultado.get("estado"),
            "glosa": datos_resultado.get("glosa"),
            "confianza": datos_resultado.get("confianza"),
            "cobertura": datos_resultado.get("cobertura"),
            "cobertura_por_grupo": datos_resultado.get("cobertura_por_grupo")
            or {},
            "motivo": datos_resultado.get("motivo"),
            "version_modelo": datos_resultado.get("version_modelo"),
        }
        if (
            etiqueta_limpia is not None
            and salida_resultado["etiqueta_en_vocabulario"] is not False
        ):
            salida_resultado["acierto"] = bool(
                salida_resultado["inferencia"]["estado"] == "reconocido"
                and salida_resultado["inferencia"]["glosa"] == etiqueta_limpia
            )
    except (ErrorClasificacion, FileNotFoundError, ValueError) as error:
        salida_resultado["inferencia"] = {
            **_inferencia_omitida(str(error)),
            "estado": "error",
        }
    return salida_resultado


def procesar_videos_externos(
    *,
    video: str | Path | None = None,
    directorio_videos: str | Path | None = None,
    etiqueta: str | None = None,
    etiquetas_csv: str | Path | None = None,
    paquete: str | Path | None = None,
    salida: str | Path | None = None,
    sample_id: str | None = None,
    estrategia: str = "uniform",
    inicio: float | None = None,
    fin: float | None = None,
    config_dataset: str | Path | None = None,
    config_clasificacion: str | Path | None = None,
    constructor_dataset: Callable[[Any], Any] | None = None,
    creador_clasificador: Callable[[Path, dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Procesa uno o todos los videos de ``test_videos`` y devuelve un resumen."""

    directorio = (
        Path(directorio_videos).expanduser().resolve()
        if directorio_videos is not None
        else DIRECTORIO_VIDEOS_POR_DEFECTO
    )
    if video is not None and str(video).strip():
        candidato = Path(video).expanduser()
        if not candidato.is_absolute():
            if candidato.is_file():
                candidato = candidato.resolve()
            elif (directorio / candidato).is_file():
                candidato = (directorio / candidato).resolve()
            else:
                raise FileNotFoundError(
                    f"No existe el video {video!s} ni en el directorio actual "
                    f"ni en {directorio}"
                )
        elif not candidato.is_file():
            raise FileNotFoundError(f"No existe el video: {candidato}")
        videos = [candidato]
    else:
        videos = descubrir_videos(directorio)
        if not videos:
            raise ErrorClasificacion(
                f"No hay videos .mp4 en {directorio}. Coloca el video de prueba "
                "en esa carpeta o indica --video."
            )
    if etiqueta is not None and len(videos) > 1:
        raise ErrorClasificacion(
            "--etiqueta solo puede usarse con un video; para un lote usa "
            "test_videos/etiquetas.csv (columnas video,etiqueta)."
        )
    ruta_etiquetas = (
        Path(etiquetas_csv).expanduser()
        if etiquetas_csv is not None
        else directorio / "etiquetas.csv"
    )
    mapa_etiquetas = leer_etiquetas(ruta_etiquetas)

    resultados: list[dict[str, Any]] = []
    for ruta_video in videos:
        etiqueta_video = (
            etiqueta
            if etiqueta is not None
            else _resolver_etiqueta(ruta_video, mapa_etiquetas, None)
        )
        resultados.append(
            procesar_video_externo(
                ruta_video,
                etiqueta=etiqueta_video,
                paquete=paquete,
                salida=salida,
                sample_id=sample_id if len(videos) == 1 else None,
                estrategia=estrategia,
                inicio=inicio,
                fin=fin,
                config_dataset=config_dataset,
                config_clasificacion=config_clasificacion,
                constructor_dataset=constructor_dataset,
                creador_clasificador=creador_clasificador,
            )
        )

    return {
        "total": len(resultados),
        "preparados": sum(
            1
            for item in resultados
            if item["preparacion"]["estado"] == "preparado"
        ),
        "fallidos": sum(
            1
            for item in resultados
            if item["preparacion"]["estado"] == "fallido"
        ),
        "reconocidos": sum(
            1 for item in resultados if item["inferencia"]["estado"] == "reconocido"
        ),
        "indeterminados": sum(
            1
            for item in resultados
            if item["inferencia"]["estado"] == "indeterminado"
        ),
        "inferencias_omitidas": sum(
            1 for item in resultados if item["inferencia"]["estado"] == "omitida"
        ),
        "errores_inferencia": sum(
            1 for item in resultados if item["inferencia"]["estado"] == "error"
        ),
        "resultados": resultados,
    }
