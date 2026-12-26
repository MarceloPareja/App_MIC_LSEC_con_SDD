"""Adaptadores de entrada para el clasificador de glosas.

Convierte los artefactos del pipeline (index.csv, keypoints 1.0, metadatos 1.0
y 1.1 y FrameRecord 1.0) a los modelos internos, validando raíces autorizadas.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from .datos import (
    Cuadro,
    ErrorEsquema,
    ErrorRutaNoAutorizada,
    Punto,
    Secuencia,
    cargar_configuracion,
)

GRUPOS_REQUERIDOS = ("pose", "face", "left_hand", "right_hand")
VERSIONES_METADATOS = ("1.0", "1.1")
VERSION_KEYPOINTS = "1.0"
VERSION_FRAME_RECORD = "1.0"


def _resolver(ruta: str | Path) -> Path:
    return Path(ruta).expanduser().resolve(strict=False)


def resolver_ruta_segura(
    ruta: str | Path,
    raiz: str | Path,
    *,
    debe_existir: bool = False,
    descripcion: str = "ruta",
) -> Path:
    """Resuelve ``ruta`` dentro de ``raiz`` rechazando escapes y enlaces externos."""

    raiz_resuelta = _resolver(raiz)
    candidata = Path(ruta)
    if not candidata.is_absolute():
        candidata = raiz_resuelta / candidata
    resuelta = _resolver(candidata)
    if not resuelta.is_relative_to(raiz_resuelta):
        raise ErrorRutaNoAutorizada(
            f"{descripcion} fuera de la raíz autorizada: {ruta!s}"
        )
    if debe_existir and not resuelta.exists():
        raise FileNotFoundError(f"No existe {descripcion}: {resuelta}")
    return resuelta


def resolver_ruta_en_raices(
    ruta: str | Path,
    base: str | Path,
    raices_autorizadas: Iterable[str | Path],
    *,
    debe_existir: bool = True,
    descripcion: str = "ruta",
) -> Path:
    """Resuelve una ruta relativa a ``base`` y comprueba que caiga en alguna raíz."""

    raices = [_resolver(raiz) for raiz in raices_autorizadas]
    if not raices:
        raise ErrorRutaNoAutorizada(
            f"No hay raíces autorizadas configuradas para {descripcion}"
        )
    candidata = Path(ruta)
    if candidata.is_absolute():
        resuelta = _resolver(candidata)
    else:
        resuelta = _resolver(_resolver(base) / candidata)
    if not any(resuelta.is_relative_to(raiz) for raiz in raices):
        raise ErrorRutaNoAutorizada(
            f"{descripcion} fuera de las raíces autorizadas: {ruta!s}"
        )
    if debe_existir and not resuelta.is_file():
        raise FileNotFoundError(f"No existe {descripcion}: {resuelta}")
    return resuelta


def sha256_archivo(ruta: str | Path, bloque: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(ruta).open("rb") as manejador:
        while True:
            datos = manejador.read(bloque)
            if not datos:
                break
            digest.update(datos)
    return digest.hexdigest()


def _validar_numero(valor: Any, campo: str) -> float:
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise ErrorEsquema(f"{campo} debe ser numérico")
    numero = float(valor)
    if not math.isfinite(numero):
        raise ErrorEsquema(f"{campo} debe ser finito")
    return numero


def _punto_desde_dict(datos: dict[str, Any], *, nombre_por_defecto: str | None = None) -> Punto:
    if not isinstance(datos, dict):
        raise ErrorEsquema("Cada punto debe ser un objeto JSON")
    nombre = datos.get("name") or datos.get("nombre") or nombre_por_defecto
    if not nombre:
        raise ErrorEsquema("Cada punto debe declarar name")
    ausente = bool(datos.get("ausente", False))
    fuera = bool(datos.get("out_of_frame", datos.get("fuera_de_cuadro", False)))
    presencia_valor = datos.get("presence", datos.get("presencia"))
    presencia = (
        _validar_numero(presencia_valor, f"presence de {nombre}")
        if presencia_valor is not None
        else None
    )
    # Un punto con presencia cero se considera ausente, pero conserva el dato.
    if not ausente and presencia is not None and presencia <= 0.0:
        ausente = True
    x = _validar_numero(datos.get("x", 0.0), f"x de {nombre}")
    y = _validar_numero(datos.get("y", 0.0), f"y de {nombre}")
    z = _validar_numero(datos.get("z", 0.0), f"z de {nombre}")
    visibilidad = _validar_numero(
        datos.get("visibility", datos.get("visibilidad", 1.0)),
        f"visibility de {nombre}",
    )
    extra = {
        clave: valor
        for clave, valor in datos.items()
        if clave
        not in {
            "name",
            "nombre",
            "x",
            "y",
            "z",
            "visibility",
            "visibilidad",
            "presence",
            "presencia",
            "ausente",
            "out_of_frame",
            "fuera_de_cuadro",
        }
    }
    return Punto(
        nombre=str(nombre),
        x=x,
        y=y,
        z=z,
        visibilidad=visibilidad,
        presencia=presencia,
        ausente=ausente,
        fuera_de_cuadro=fuera or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0),
        extra=extra,
    )


def _validar_grupos(grupos: dict[str, Any], contexto: str) -> dict[str, list[Punto]]:
    if not isinstance(grupos, dict):
        raise ErrorEsquema(f"{contexto}: groups/landmarks debe ser un objeto")
    faltantes = [g for g in GRUPOS_REQUERIDOS if g not in grupos]
    if faltantes:
        raise ErrorEsquema(
            f"{contexto}: falta la configuración Holistic, grupos ausentes: {', '.join(faltantes)}"
        )
    resultado: dict[str, list[Punto]] = {}
    for grupo in GRUPOS_REQUERIDOS:
        lista = grupos[grupo]
        if not isinstance(lista, list):
            raise ErrorEsquema(f"{contexto}: el grupo {grupo} debe ser una lista")
        puntos: list[Punto] = []
        vistos: set[str] = set()
        for indice, elemento in enumerate(lista):
            punto = _punto_desde_dict(elemento, nombre_por_defecto=f"{grupo}_{indice}")
            if punto.nombre in vistos:
                raise ErrorEsquema(
                    f"{contexto}: el grupo {grupo} contiene el nombre duplicado {punto.nombre}"
                )
            vistos.add(punto.nombre)
            puntos.append(punto)
        resultado[grupo] = puntos
    return resultado


def _parsear_keypoints(
    documento: dict[str, Any],
    raiz_salidas: str | Path,
    *,
    ruta_origen: Path | None = None,
) -> Secuencia:
    if not isinstance(documento, dict):
        raise ErrorEsquema("keypoints.json debe contener un objeto")
    version = str(documento.get("schema_version", ""))
    if version != VERSION_KEYPOINTS:
        raise ErrorEsquema(
            f"Versión de keypoints desconocida: {version!r}; se espera {VERSION_KEYPOINTS}"
        )
    sample_id = documento.get("sample_id")
    if not sample_id:
        raise ErrorEsquema("keypoints.json requiere sample_id")
    frames = documento.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ErrorEsquema("keypoints.json requiere una lista frames no vacía")
    if len(frames) > 1000:
        raise ErrorEsquema("keypoints.json contiene demasiados cuadros")
    cuadros: list[Cuadro] = []
    for posicion, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ErrorEsquema(f"Cuadro {posicion} inválido")
        grupos = _validar_grupos(
            frame.get("groups", {}), f"cuadro {posicion} de {sample_id}"
        )
        indice = frame.get("frame_index")
        if isinstance(indice, bool) or not isinstance(indice, int):
            raise ErrorEsquema(f"Cuadro {posicion}: frame_index debe ser entero")
        tiempo = _validar_numero(
            frame.get("timestamp_ms"), f"timestamp_ms del cuadro {posicion}"
        )
        if tiempo < 0:
            raise ErrorEsquema(f"Cuadro {posicion}: timestamp_ms negativo")
        imagen = frame.get("image")
        imagen_resuelta: str | None = None
        if imagen:
            imagen_resuelta = str(
                resolver_ruta_segura(
                    imagen,
                    raiz_salidas,
                    debe_existir=False,
                    descripcion="imagen de keypoints",
                )
            )
        # Las dimensiones procesadas pueden venir en el cuadro o en metadatos;
        # se guardan como 0 hasta completarlas con cargar_secuencia_desde_indice.
        ancho = int(frame.get("width", frame.get("ancho", 0)) or 0)
        alto = int(frame.get("height", frame.get("alto", 0)) or 0)
        renderizada = bool(
            frame.get("renderizada", frame.get("rendered", False))
            or (isinstance(frame.get("skeleton"), dict) and frame["skeleton"].get("points_drawn"))
        )
        sobres = {
            clave: valor
            for clave, valor in frame.items()
            if clave
            not in {
                "frame_index",
                "timestamp_ms",
                "groups",
                "image",
                "width",
                "height",
                "ancho",
                "alto",
                "renderizada",
                "rendered",
            }
        }
        cuadros.append(
            Cuadro(
                indice=indice,
                tiempo_ms=tiempo,
                ancho=ancho,
                alto=alto,
                grupos=grupos,
                imagen=imagen_resuelta,
                renderizada=renderizada,
                extra=sobres,
            )
        )
    return Secuencia(
        secuencia_id=str(sample_id),
        sample_id=str(sample_id),
        subset=documento.get("subset"),
        class_label=documento.get("class_label"),
        variante=documento.get("variant"),
        cuadros=cuadros,
        keypoints_version=version,
        origen_id=documento.get("origin_id"),
        procedencia=str(ruta_origen) if ruta_origen else None,
        raiz_salidas=str(_resolver(raiz_salidas)),
        metadata_origen={
            k: v
            for k, v in documento.items()
            if k not in {"frames", "schema_version", "sample_id", "subset", "class_label", "variant"}
        },
    )


def cargar_keypoints(
    ruta: str | Path,
    raiz_salidas: str | Path,
    *,
    subset: str | None = None,
    sample_id: str | None = None,
    variante: str | None = None,
) -> Secuencia:
    """Carga y valida un documento de keypoints 1.0 dentro de ``raiz_salidas``."""

    ruta_resuelta = resolver_ruta_segura(
        ruta, raiz_salidas, debe_existir=True, descripcion="keypoints"
    )
    try:
        documento = json.loads(ruta_resuelta.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ErrorEsquema(f"keypoints.json inválido: {error}") from error
    secuencia = _parsear_keypoints(documento, raiz_salidas, ruta_origen=ruta_resuelta)
    _validar_identidad(secuencia, sample_id=sample_id, subset=subset, variante=variante)
    return secuencia


def cargar_secuencia_suelta(
    ruta: str | Path,
    raiz: str | Path,
    config: dict[str, Any] | None = None,
) -> Secuencia:
    """Carga un ``keypoints.json`` suelto y completa dimensiones con metadata."""

    ruta_keypoints = Path(ruta).expanduser().resolve()
    secuencia = cargar_keypoints(ruta_keypoints, raiz)
    metadata_vecina = ruta_keypoints.parent / "metadata.json"
    if metadata_vecina.is_file():
        try:
            metadata = cargar_metadatos(metadata_vecina, raiz)
            if metadata["ancho"] > 0 and metadata["alto"] > 0:
                for cuadro in secuencia.cuadros:
                    cuadro.ancho = metadata["ancho"]
                    cuadro.alto = metadata["alto"]
            secuencia.metadata_version = metadata["version"]
            secuencia.metadata_origen["metadata_path"] = str(metadata_vecina)
        except ErrorEsquema:
            pass
    if secuencia.cuadros and (
        secuencia.cuadros[0].ancho <= 0 or secuencia.cuadros[0].alto <= 0
    ):
        raise ErrorEsquema(
            "No se pudieron determinar dimensiones procesadas desde metadata.json"
        )
    return secuencia


def _validar_identidad(
    secuencia: Secuencia,
    *,
    sample_id: str | None = None,
    subset: str | None = None,
    variante: str | None = None,
    class_label: str | None = None,
) -> None:
    if sample_id is not None and secuencia.sample_id != sample_id:
        raise ErrorEsquema(
            f"sample_id inconsistente: {secuencia.sample_id!r} != {sample_id!r}"
        )
    if subset is not None and secuencia.subset != subset:
        raise ErrorEsquema(f"subset inconsistente: {secuencia.subset!r} != {subset!r}")
    if variante is not None and secuencia.variante != variante:
        raise ErrorEsquema(
            f"variant inconsistente: {secuencia.variante!r} != {variante!r}"
        )
    if class_label is not None and secuencia.class_label != class_label:
        raise ErrorEsquema(
            f"class_label inconsistente: {secuencia.class_label!r} != {class_label!r}"
        )


def _parsear_metadatos(documento: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(documento, dict):
        raise ErrorEsquema("metadata.json debe contener un objeto")
    version = str(documento.get("schema_version", ""))
    if version not in VERSIONES_METADATOS:
        raise ErrorEsquema(
            f"Versión de metadatos desconocida: {version!r}; se espera 1.0 o 1.1"
        )
    if version == "1.1" and "framing" in documento and documento["framing"] is not None:
        if not isinstance(documento["framing"], dict):
            raise ErrorEsquema("metadata 1.1: framing debe ser un objeto")
    sample_id = documento.get("sample_id")
    subset = documento.get("subset")
    if not sample_id or not subset:
        raise ErrorEsquema("metadata.json requiere sample_id y subset")
    preprocess = documento.get("preprocess")
    if preprocess is not None and not isinstance(preprocess, dict):
        raise ErrorEsquema("metadata.json: preprocess debe ser un objeto")
    salida = (preprocess or {}).get("output_size")
    ancho = alto = 0
    if salida is not None:
        if (
            not isinstance(salida, (list, tuple))
            or len(salida) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in salida)
        ):
            raise ErrorEsquema("metadata.json: preprocess.output_size debe ser [ancho, alto]")
        ancho, alto = int(salida[0]), int(salida[1])
        if ancho <= 0 or alto <= 0:
            raise ErrorEsquema("metadata.json: output_size debe ser positivo")
    elif version == "1.1":
        # 1.1 declara encuadre, pero algunos documentos históricos pueden no traerlo.
        ancho = alto = 0
    video = documento.get("video") if isinstance(documento.get("video"), dict) else {}
    return {
        "version": version,
        "sample_id": str(sample_id),
        "subset": str(subset),
        "class_label": documento.get("class_label"),
        "variant": documento.get("variant"),
        "ancho": ancho,
        "alto": alto,
        "video_path": video.get("path"),
        "video_sha256": video.get("sha256"),
        "raw": documento,
    }


def cargar_metadatos(
    ruta: str | Path, raiz_salidas: str | Path
) -> dict[str, Any]:
    """Carga metadatos 1.0 o 1.1 y devuelve un resumen normalizado."""

    ruta_resuelta = resolver_ruta_segura(
        ruta, raiz_salidas, debe_existir=True, descripcion="metadatos"
    )
    try:
        documento = json.loads(ruta_resuelta.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ErrorEsquema(f"metadata.json inválido: {error}") from error
    return _parsear_metadatos(documento)


def cargar_indice(
    raiz_salidas: str | Path,
    *,
    ruta_indice: str | Path | None = None,
    validar_existencia: bool = False,
) -> list[dict[str, Any]]:
    """Lee ``index.csv`` y resuelve sus rutas relativas a ``raiz_salidas``."""

    raiz = _resolver(raiz_salidas)
    archivo = (
        resolver_ruta_segura(ruta_indice, raiz, debe_existir=True, descripcion="index.csv")
        if ruta_indice is not None
        else raiz / "index.csv"
    )
    if not archivo.is_file():
        raise FileNotFoundError(f"No existe index.csv en {raiz}")
    filas: list[dict[str, Any]] = []
    with archivo.open("r", encoding="utf-8-sig", newline="") as manejador:
        lector = csv.DictReader(manejador)
        columnas = set(lector.fieldnames or [])
        requeridas = {"sample_id", "subset", "class_label", "variant", "keypoints_path", "metadata_path"}
        faltantes = requeridas - columnas
        if faltantes:
            raise ErrorEsquema(
                f"index.csv no contiene las columnas: {', '.join(sorted(faltantes))}"
            )
        for numero, fila in enumerate(lector, start=2):
            if not fila or not fila.get("sample_id"):
                raise ErrorEsquema(f"index.csv línea {numero}: fila vacía o sin sample_id")
            resuelta: dict[str, Any] = dict(fila)
            resuelta["_linea"] = numero
            for campo in ("keypoints_path", "metadata_path", "processed_video_path"):
                valor = fila.get(campo)
                if valor:
                    try:
                        resuelta[f"_{campo}_resuelto"] = str(
                            resolver_ruta_segura(
                                valor,
                                raiz,
                                debe_existir=validar_existencia,
                                descripcion=campo,
                            )
                        )
                    except (ErrorRutaNoAutorizada, FileNotFoundError) as error:
                        resuelta[f"_{campo}_error"] = str(error)
                        resuelta[f"_{campo}_resuelto"] = None
                else:
                    resuelta[f"_{campo}_resuelto"] = None
            filas.append(resuelta)
    return filas


def cargar_secuencia_desde_indice(
    fila: dict[str, Any] | str,
    raiz_salidas: str | Path,
    *,
    raices_autorizadas: Iterable[str | Path] | None = None,
    validar_original: bool = False,
    config: dict[str, Any] | None = None,
) -> Secuencia:
    """Carga keypoints + metadatos de una fila de índice y verifica identidad."""

    raiz = _resolver(raiz_salidas)
    if isinstance(fila, dict):
        datos = dict(fila)
    else:
        raise TypeError("fila debe ser un diccionario proveniente de cargar_indice")
    sample_id = datos.get("sample_id")
    subset = datos.get("subset")
    variante = datos.get("variant")
    class_label = datos.get("class_label")
    keypoints_rel = datos.get("keypoints_path")
    metadata_rel = datos.get("metadata_path")
    if not keypoints_rel or not metadata_rel:
        raise ErrorEsquema("La fila requiere keypoints_path y metadata_path")
    ruta_keypoints = resolver_ruta_segura(
        keypoints_rel, raiz, debe_existir=True, descripcion="keypoints_path"
    )
    ruta_metadata = resolver_ruta_segura(
        metadata_rel, raiz, debe_existir=True, descripcion="metadata_path"
    )
    documento_keypoints = json.loads(ruta_keypoints.read_text(encoding="utf-8"))
    secuencia = _parsear_keypoints(documento_keypoints, raiz, ruta_origen=ruta_keypoints)
    _validar_identidad(
        secuencia,
        sample_id=sample_id,
        subset=subset,
        variante=variante,
        class_label=class_label,
    )
    metadatos = _parsear_metadatos(
        json.loads(ruta_metadata.read_text(encoding="utf-8"))
    )
    _validar_identidad(
        secuencia,
        sample_id=metadatos["sample_id"],
        subset=metadatos["subset"],
        variante=metadatos["variant"],
        class_label=metadatos.get("class_label"),
    )
    _validar_identidad(
        Secuencia(
            secuencia_id=str(sample_id),
            sample_id=str(sample_id),
            subset=subset,
            class_label=class_label,
            variante=variante,
        ),
        sample_id=metadatos["sample_id"],
        subset=metadatos["subset"],
        variante=metadatos["variant"],
        class_label=metadatos.get("class_label"),
    )
    ancho, alto = metadatos["ancho"], metadatos["alto"]
    if ancho <= 0 or alto <= 0:
        # Metadatos 1.0 sin output_size: usar dimensiones si el frame las trae.
        for cuadro in secuencia.cuadros:
            if cuadro.ancho <= 0 or cuadro.alto <= 0:
                raise ErrorEsquema(
                    "No se pudieron determinar las dimensiones de la imagen procesada"
                )
    else:
        for cuadro in secuencia.cuadros:
            cuadro.ancho = ancho
            cuadro.alto = alto
    if validar_original:
        raices = list(raices_autorizadas or [])
        video_path = metadatos.get("video_path")
        if not video_path:
            raise ErrorEsquema("metadata.json no declara video.path")
        ruta_video = resolver_ruta_en_raices(
            video_path,
            raiz,
            raices,
            debe_existir=True,
            descripcion="video original",
        )
        if not ruta_video.is_file():
            raise FileNotFoundError(f"Video original ausente: {ruta_video}")
    secuencia.metadata_version = metadatos["version"]
    secuencia.metadata_origen = {
        **secuencia.metadata_origen,
        "metadata_path": str(ruta_metadata),
        "video_path": metadatos.get("video_path"),
        "video_sha256": metadatos.get("video_sha256"),
        "output_size": [ancho, alto] if ancho and alto else None,
    }
    if secuencia.origen_id is None:
        secuencia.origen_id = metadatos["raw"].get("origin_id")
    return secuencia


def adaptar_landmarks_a_grupos(landmarks: dict[str, Any]) -> dict[str, list[Punto]]:
    """Adapta el diccionario de landmarks de FrameRecord a los grupos internos."""

    return _validar_grupos(landmarks, "FrameRecord")


def adaptar_frame_record(
    registro: dict[str, Any] | Any,
    *,
    secuencia_id: str | None = None,
    raiz_salidas: str | Path | None = None,
) -> Cuadro:
    """Convierte un FrameRecord 1.0 en un ``Cuadro`` con imagen verificada.

    Si el registro declara una imagen, se exige ``raiz_salidas`` para resolverla
    dentro de la raíz autorizada del dataset y rechazar rutas ajenas.
    """

    if hasattr(registro, "model_dump"):
        datos = registro.model_dump()
    elif isinstance(registro, dict):
        datos = dict(registro)
    else:
        raise ErrorEsquema("FrameRecord debe ser un objeto o diccionario")
    version = str(datos.get("schema_version", VERSION_FRAME_RECORD))
    if version != VERSION_FRAME_RECORD:
        raise ErrorEsquema(
            f"Versión de FrameRecord desconocida: {version!r}; se espera 1.0"
        )
    for campo in ("frame_index", "timestamp_ms", "source", "transform", "image", "landmarks", "skeleton"):
        if campo not in datos:
            raise ErrorEsquema(f"FrameRecord incompleto: falta {campo}")
    landmarks = datos["landmarks"]
    if not isinstance(landmarks, dict):
        raise ErrorEsquema("FrameRecord.landmarks debe ser un objeto")
    grupos = adaptar_landmarks_a_grupos(landmarks)
    transform = datos.get("transform") or {}
    salida_transform = transform.get("output")
    ancho = alto = 0
    if isinstance(salida_transform, (list, tuple)) and len(salida_transform) == 2:
        ancho, alto = int(salida_transform[0]), int(salida_transform[1])
    if ancho <= 0 or alto <= 0:
        imagen = datos.get("image") or {}
        ancho = int(imagen.get("width", 0) or 0)
        alto = int(imagen.get("height", 0) or 0)
    if ancho <= 0 or alto <= 0:
        fuente = datos.get("source") or {}
        ancho = int(fuente.get("width", 0) or 0)
        alto = int(fuente.get("height", 0) or 0)
    if ancho <= 0 or alto <= 0:
        raise ErrorEsquema("FrameRecord sin dimensiones de imagen procesada")
    indice = datos["frame_index"]
    if isinstance(indice, bool) or not isinstance(indice, int):
        raise ErrorEsquema("FrameRecord.frame_index debe ser entero")
    tiempo = _validar_numero(datos["timestamp_ms"], "FrameRecord.timestamp_ms")
    skeleton = datos.get("skeleton") or {}
    puntos_dibujados = skeleton.get("points_drawn") if isinstance(skeleton, dict) else None
    renderizada = bool(
        datos.get("renderizada", datos.get("rendered", False))
        or (puntos_dibujados and len(puntos_dibujados) > 0)
    )
    imagen_dato = datos.get("image") or {}
    imagen_path = imagen_dato.get("path") if isinstance(imagen_dato, dict) else None
    imagen_resuelta: str | None = None
    if imagen_path:
        if raiz_salidas is None:
            raise ErrorRutaNoAutorizada(
                "FrameRecord con imagen requiere una raíz de salidas autorizada"
            )
        imagen_resuelta = str(
            resolver_ruta_segura(
                imagen_path,
                raiz_salidas,
                debe_existir=False,
                descripcion="imagen de FrameRecord",
            )
        )
    return Cuadro(
        indice=indice,
        tiempo_ms=tiempo,
        ancho=ancho,
        alto=alto,
        grupos=grupos,
        imagen=imagen_resuelta,
        renderizada=renderizada,
        extra={
            "frame_id": datos.get("frame_id"),
            "session_id": datos.get("session_id"),
            "transform": transform,
            "skeleton": skeleton,
        },
    )


def secuencia_desde_frame_records(
    registros: Iterable[dict[str, Any] | Any],
    *,
    secuencia_id: str,
    sample_id: str | None = None,
    subset: str | None = None,
    class_label: str | None = None,
    variante: str | None = None,
    origen_id: str | None = None,
    raiz_salidas: str | Path | None = None,
) -> Secuencia:
    """Construye una secuencia local desde una lista de FrameRecord 1.0."""

    cuadros = [
        adaptar_frame_record(
            registro,
            secuencia_id=secuencia_id,
            raiz_salidas=raiz_salidas,
        )
        for registro in registros
    ]
    if not cuadros:
        raise ErrorEsquema("La secuencia FrameRecord está vacía")
    return Secuencia(
        secuencia_id=secuencia_id,
        sample_id=sample_id or secuencia_id,
        subset=subset,
        class_label=class_label,
        variante=variante,
        cuadros=cuadros,
        keypoints_version=VERSION_FRAME_RECORD,
        origen_id=origen_id,
        raiz_salidas=str(_resolver(raiz_salidas)) if raiz_salidas is not None else None,
        imagen_renderizada=any(c.renderizada for c in cuadros),
    )


def cargar_secuencia_local(
    registros: Iterable[dict[str, Any] | Any],
    *,
    secuencia_id: str,
    raiz_salidas: str | Path | None = None,
) -> Secuencia:
    """Interfaz local para secuencias del pipeline MediaPipe."""

    return secuencia_desde_frame_records(
        registros,
        secuencia_id=secuencia_id,
        raiz_salidas=raiz_salidas,
    )


def equivalencias_config(config: dict[str, Any] | None = None) -> dict[str, str]:
    datos = config if config is not None else cargar_configuracion()
    equivalencias = datos.get("equivalencias_revisadas", {})
    if not isinstance(equivalencias, dict):
        raise ErrorEsquema("equivalencias_revisadas debe ser un objeto JSON")
    return {str(k): str(v) for k, v in equivalencias.items()}
