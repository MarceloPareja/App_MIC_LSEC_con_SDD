"""Secuencias temporales bi-stream con padding/truncado determinista."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dataset import Keypoint3D, SampleRecord
from .preprocessing import (
    aplicar_forward_fill_secuencia,
    compactar_keypoints_frame,
    load_image,
    preparar_frame_rgb,
)


@dataclass
class SecuenciaBiStream:
    """Par sincronizado de entradas para el modelo bi-stream."""

    frames: np.ndarray  # (T, H, W, 3) float32 en [0, 1]
    keypoints: np.ndarray  # (T, 285) float32
    mask: np.ndarray  # (T,) float32
    num_real_frames: int

    def como_entrada_lote(self) -> dict[str, np.ndarray]:
        """Devuelve un lote de tamaño 1 con las dos entradas nombradas."""

        return {
            "frames": self.frames[None, ...].astype(np.float32),
            "keypoints": self.keypoints[None, ...].astype(np.float32),
        }


# Alias de compatibilidad para código o pruebas que importen el nombre anterior
SequenceTensor = SecuenciaBiStream


def select_indices(count: int, max_frames: int) -> list[int]:
    if count <= 0:
        raise ValueError("La muestra no tiene frames")
    if count <= max_frames:
        return list(range(count))
    return [int(index) for index in (np.arange(max_frames) * count // max_frames)]


def construir_secuencia_desde_arreglos(
    imagenes_gris: np.ndarray,
    grupos_frames: list[dict[str, list[Keypoint3D]]],
    max_frames: int = 15,
    image_size: tuple[int, int] = (224, 224),
    *,
    forward_fill: bool = True,
    umbral_confianza: float = 0.20,
) -> SecuenciaBiStream:
    """Construye ``SecuenciaBiStream`` con padding/truncado determinista desde datos en RAM."""

    indices = select_indices(len(grupos_frames), max_frames)
    grupos_sel = [grupos_frames[index] for index in indices]
    if forward_fill:
        grupos_sel = aplicar_forward_fill_secuencia(
            grupos_sel, umbral_confianza=umbral_confianza
        )

    frames_rgb = [
        preparar_frame_rgb(imagenes_gris[index], image_size=image_size)
        for index in indices
    ]
    vectores_kp = [
        compactar_keypoints_frame(grupo, umbral_confianza=umbral_confianza)
        for grupo in grupos_sel
    ]
    num_real = len(frames_rgb)

    if num_real < max_frames:
        frames_rgb.extend([frames_rgb[-1].copy() for _ in range(max_frames - num_real)])
        vectores_kp.extend([vectores_kp[-1].copy() for _ in range(max_frames - num_real)])

    tensor_frames = np.stack(frames_rgb[:max_frames], axis=0).astype(np.float32)
    tensor_kp = np.stack(vectores_kp[:max_frames], axis=0).astype(np.float32)
    mask = np.zeros((max_frames,), dtype=np.float32)
    mask[:num_real] = 1.0
    return SecuenciaBiStream(
        frames=tensor_frames,
        keypoints=tensor_kp,
        mask=mask,
        num_real_frames=num_real,
    )


def build_sequence(
    sample: SampleRecord,
    max_frames: int = 15,
    image_size: tuple[int, int] = (224, 224),
    *,
    forward_fill: bool = True,
    umbral_confianza: float = 0.20,
) -> SecuenciaBiStream:
    """Construye ``SecuenciaBiStream`` leyendo los keyframes desde disco."""

    indices = select_indices(len(sample.frames), max_frames)
    grupos_sel = [sample.frames[index].groups for index in indices]
    if forward_fill:
        grupos_sel = aplicar_forward_fill_secuencia(
            grupos_sel, umbral_confianza=umbral_confianza
        )

    frames_rgb = [load_image(sample.frames[index].image_path, image_size) for index in indices]
    vectores_kp = [
        compactar_keypoints_frame(grupo, umbral_confianza=umbral_confianza)
        for grupo in grupos_sel
    ]
    num_real = len(frames_rgb)

    if num_real < max_frames:
        frames_rgb.extend([frames_rgb[-1].copy() for _ in range(max_frames - num_real)])
        vectores_kp.extend([vectores_kp[-1].copy() for _ in range(max_frames - num_real)])

    tensor_frames = np.stack(frames_rgb[:max_frames], axis=0).astype(np.float32)
    tensor_kp = np.stack(vectores_kp[:max_frames], axis=0).astype(np.float32)
    mask = np.zeros((max_frames,), dtype=np.float32)
    mask[:num_real] = 1.0
    return SecuenciaBiStream(
        frames=tensor_frames,
        keypoints=tensor_kp,
        mask=mask,
        num_real_frames=num_real,
    )
