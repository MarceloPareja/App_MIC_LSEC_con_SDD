"""Preprocesamiento bi-stream: frames RGB 224x224 y vectores compactados de keypoints."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .dataset import FrameRecord, Keypoint3D

GROUP_CHANNELS = ("pose", "left_hand", "right_hand")

PUNTOS_POSE_ORDENADOS: tuple[str, ...] = (
    "left_elbow",
    "left_eye",
    "left_eye_inner",
    "left_eye_outer",
    "left_hip",
    "left_shoulder",
    "left_wrist",
    "nose",
    "right_elbow",
    "right_eye",
    "right_eye_inner",
    "right_eye_outer",
    "right_hip",
    "right_shoulder",
    "right_wrist",
)
PUNTOS_LEFT_HAND_ORDENADOS: tuple[str, ...] = tuple(f"left_hand_{i}" for i in range(21))
PUNTOS_RIGHT_HAND_ORDENADOS: tuple[str, ...] = tuple(f"right_hand_{i}" for i in range(21))

ORDEN_KEYPOINTS_POR_GRUPO: dict[str, tuple[str, ...]] = {
    "pose": PUNTOS_POSE_ORDENADOS,
    "left_hand": PUNTOS_LEFT_HAND_ORDENADOS,
    "right_hand": PUNTOS_RIGHT_HAND_ORDENADOS,
}
VALORES_POR_KEYPOINT = 5  # [x_norm, y_norm, z_norm, visibilidad, mascara]
NUM_KEYPOINTS_BI_STREAM = sum(len(nombres) for nombres in ORDEN_KEYPOINTS_POR_GRUPO.values())
DIM_VECTOR_KEYPOINTS = NUM_KEYPOINTS_BI_STREAM * VALORES_POR_KEYPOINT
CLIP_COORDENADA_NORM = 5.0
EPSILON_ESCALA_HOMBROS = 1e-4


def _nombre_canonico(grupo: str, punto: Keypoint3D) -> str:
    nombre = str(punto.name or "").strip()
    if grupo == "left_hand" and nombre == "wrist":
        return "left_hand_0"
    if grupo == "right_hand" and nombre == "wrist":
        return "right_hand_0"
    return nombre


def confianza_efectiva(punto: Keypoint3D) -> float:
    """Devuelve la confianza efectiva del keypoint acotada en [0, 1]."""

    vis = float(np.clip(punto.visibility, 0.0, 1.0))
    if punto.presence is not None:
        pres = float(np.clip(punto.presence, 0.0, 1.0))
        return min(vis, pres)
    return vis


def es_keypoint_valido(punto: Keypoint3D, umbral_confianza: float = 0.20) -> bool:
    """Indica si un keypoint es utilizable según encuadre y confianza mínima."""

    if punto.out_of_frame:
        return False
    return confianza_efectiva(punto) >= float(umbral_confianza)


def aplicar_forward_fill_secuencia(
    grupos_frames: list[dict[str, list[Keypoint3D]]],
    *,
    umbral_confianza: float = 0.20,
) -> list[dict[str, list[Keypoint3D]]]:
    """Aplica relleno temporal hacia adelante sobre los grupos LSEC de la secuencia.

    Reglas:
    - Si un punto falta o no alcanza ``umbral_confianza`` (o está fuera de cuadro) y existe
      una detección válida previa del mismo punto en la muestra, hereda sus coordenadas y
      su visibilidad/presencia con ``out_of_frame=False``.
    - Si no existe historial previo (p. ej. en el primer frame), no rellena desde el futuro.
    """

    ultimo_valido: dict[str, dict[str, Keypoint3D]] = {
        grupo: {} for grupo in GROUP_CHANNELS
    }
    salida: list[dict[str, list[Keypoint3D]]] = []

    for frame_groups in grupos_frames:
        nuevo_frame: dict[str, list[Keypoint3D]] = {}
        for grupo in GROUP_CHANNELS:
            mapa_actual: dict[str, Keypoint3D] = {}
            for punto in frame_groups.get(grupo, []):
                clave = _nombre_canonico(grupo, punto)
                if clave:
                    mapa_actual[clave] = punto

            historial = ultimo_valido[grupo]
            puntos_resueltos: list[Keypoint3D] = []
            for nombre in ORDEN_KEYPOINTS_POR_GRUPO[grupo]:
                actual = mapa_actual.get(nombre)
                if actual is not None and es_keypoint_valido(actual, umbral_confianza):
                    copia = actual.model_copy(deep=True, update={"name": nombre})
                    historial[nombre] = copia
                    puntos_resueltos.append(copia)
                else:
                    previo = historial.get(nombre)
                    if previo is not None:
                        puntos_resueltos.append(
                            previo.model_copy(deep=True, update={"name": nombre, "out_of_frame": False})
                        )
                    elif actual is not None:
                        puntos_resueltos.append(actual.model_copy(deep=True, update={"name": nombre}))
            nuevo_frame[grupo] = puntos_resueltos
        salida.append(nuevo_frame)
    return salida


def _referencia_anatomica(
    mapa_pose: dict[str, Keypoint3D],
    umbral_confianza: float,
) -> tuple[float, float, float, float]:
    """Calcula centro (hombros + nariz de pose) y escala entre hombros con respaldo."""

    refs = []
    for nombre in ("left_shoulder", "right_shoulder", "nose"):
        punto = mapa_pose.get(nombre)
        if punto is not None and es_keypoint_valido(punto, umbral_confianza):
            refs.append(punto)

    if refs:
        cx = float(sum(float(p.x) for p in refs) / len(refs))
        cy = float(sum(float(p.y) for p in refs) / len(refs))
        cz = float(sum(float(p.z) for p in refs) / len(refs))
    else:
        cx, cy, cz = 0.5, 0.5, 0.0

    ls = mapa_pose.get("left_shoulder")
    rs = mapa_pose.get("right_shoulder")
    escala = 1.0
    if (
        ls is not None
        and rs is not None
        and es_keypoint_valido(ls, umbral_confianza)
        and es_keypoint_valido(rs, umbral_confianza)
    ):
        dist = math.hypot(float(ls.x) - float(rs.x), float(ls.y) - float(rs.y))
        if math.isfinite(dist) and dist > EPSILON_ESCALA_HOMBROS:
            escala = float(dist)

    return cx, cy, cz, escala


def compactar_keypoints_frame(
    groups: dict[str, list[Keypoint3D]],
    *,
    umbral_confianza: float = 0.20,
) -> np.ndarray:
    """Compacta los 57 keypoints LSEC en un vector float32 de dimensión fija (285,)."""

    mapas: dict[str, dict[str, Keypoint3D]] = {}
    for grupo in GROUP_CHANNELS:
        mapa: dict[str, Keypoint3D] = {}
        for punto in groups.get(grupo, []):
            clave = _nombre_canonico(grupo, punto)
            if clave:
                mapa[clave] = punto
        mapas[grupo] = mapa

    cx, cy, cz, escala = _referencia_anatomica(mapas["pose"], umbral_confianza)
    vector = np.zeros((DIM_VECTOR_KEYPOINTS,), dtype=np.float32)

    offset = 0
    for grupo in GROUP_CHANNELS:
        mapa = mapas[grupo]
        for nombre in ORDEN_KEYPOINTS_POR_GRUPO[grupo]:
            punto = mapa.get(nombre)
            if punto is not None and es_keypoint_valido(punto, umbral_confianza):
                xn = float(np.clip((float(punto.x) - cx) / escala, -CLIP_COORDENADA_NORM, CLIP_COORDENADA_NORM))
                yn = float(np.clip((float(punto.y) - cy) / escala, -CLIP_COORDENADA_NORM, CLIP_COORDENADA_NORM))
                zn = float(np.clip((float(punto.z) - cz) / escala, -CLIP_COORDENADA_NORM, CLIP_COORDENADA_NORM))
                vis = confianza_efectiva(punto)
                vector[offset : offset + VALORES_POR_KEYPOINT] = (xn, yn, zn, vis, 1.0)
            offset += VALORES_POR_KEYPOINT
    return vector


def load_image(path: Path, image_size: tuple[int, int]) -> np.ndarray:
    """Lee un keyframe en escala de grises, lo redimensiona y replica a 3 canales RGB en [0, 1]."""

    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {path}")
    width, height = int(image_size[0]), int(image_size[1])
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return preparar_frame_rgb(resized)


def preparar_frame_rgb(
    imagen_gris: np.ndarray,
    image_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Convierte una imagen en memoria (uint8 o float32) a tensor RGB float32 (H, W, 3) en [0, 1]."""

    arr = np.asarray(imagen_gris)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[:, :, 0]
    if image_size is not None:
        width, height = int(image_size[0]), int(image_size[1])
        if arr.shape[0] != height or arr.shape[1] != width:
            arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_AREA)
    if arr.dtype == np.uint8:
        canal = arr.astype(np.float32) / 255.0
    else:
        canal = np.clip(arr.astype(np.float32), 0.0, 1.0)
    if canal.ndim == 3 and canal.shape[-1] == 3:
        return canal.astype(np.float32)
    return np.repeat(canal[:, :, None], 3, axis=-1).astype(np.float32)


def preprocess_frame(
    frame: FrameRecord,
    image_size: tuple[int, int],
    *,
    umbral_confianza: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Preprocesa un frame individual devolviendo ``(frame_rgb, vector_keypoints)``."""

    imagen = load_image(frame.image_path, image_size)
    vector = compactar_keypoints_frame(frame.groups, umbral_confianza=umbral_confianza)
    return imagen, vector
