"""Preprocesamiento de imagen y landmarks a tensores."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .dataset import FrameRecord, Keypoint3D

GROUP_CHANNELS = ("pose", "left_hand", "right_hand")


def load_image(path: Path, image_size: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {path}")
    width, height = image_size
    image = cv2.resize(image, (int(width), int(height)), interpolation=cv2.INTER_AREA)
    return (image.astype(np.float32) / 255.0)[:, :, None]


def landmark_heatmaps(
    groups: dict[str, list[Keypoint3D]],
    image_size: tuple[int, int],
    sigma: float = 2.0,
) -> np.ndarray:
    width, height = int(image_size[0]), int(image_size[1])
    heatmaps = np.zeros((height, width, len(GROUP_CHANNELS)), dtype=np.float32)
    for channel, group in enumerate(GROUP_CHANNELS):
        plane = np.zeros((height, width), dtype=np.float32)
        for point in groups.get(group, []):
            if point.out_of_frame:
                continue
            x = int(round(float(point.x) * (width - 1)))
            y = int(round(float(point.y) * (height - 1)))
            if not (0 <= x < width and 0 <= y < height):
                continue
            amplitude = float(np.clip(point.visibility, 0.0, 1.0))
            if amplitude <= 0.0:
                continue
            cv2.circle(plane, (x, y), 2, amplitude, thickness=-1)
        heatmaps[:, :, channel] = cv2.GaussianBlur(
            plane, (0, 0), sigmaX=sigma, sigmaY=sigma
        )
    return np.clip(heatmaps, 0.0, 1.0)


def construir_tensor_desde_datos(
    imagen_gris: np.ndarray,
    groups: dict[str, list[Keypoint3D]],
    image_size: tuple[int, int],
) -> np.ndarray:
    """Construye el tensor de 4 canales ``(H, W, 4)`` desde imagen en memoria y keypoints."""

    if imagen_gris.dtype == np.uint8:
        canal_gris = (imagen_gris.astype(np.float32) / 255.0)[:, :, None]
    else:
        canal_gris = np.clip(imagen_gris.astype(np.float32), 0.0, 1.0)[:, :, None]
    heatmaps = landmark_heatmaps(groups, image_size)
    return np.concatenate([canal_gris, heatmaps], axis=-1).astype(np.float32)


def preprocess_frame(frame: FrameRecord, image_size: tuple[int, int]) -> np.ndarray:
    image = load_image(frame.image_path, image_size)
    heatmaps = landmark_heatmaps(frame.groups, image_size)
    return np.concatenate([image, heatmaps], axis=-1).astype(np.float32)
