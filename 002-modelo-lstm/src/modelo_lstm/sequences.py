"""Secuencias temporales con padding/truncado determinista."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dataset import Keypoint3D, SampleRecord
from .preprocessing import construir_tensor_desde_datos, preprocess_frame


@dataclass
class SequenceTensor:
    tensor: np.ndarray  # (T, H, W, 4)
    mask: np.ndarray  # (T,)
    num_real_frames: int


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
    image_size: tuple[int, int] = (128, 128),
) -> SequenceTensor:
    """Construye ``SequenceTensor`` con padding/truncado determinista desde datos en RAM."""

    indices = select_indices(len(grupos_frames), max_frames)
    frames = [
        construir_tensor_desde_datos(imagenes_gris[index], grupos_frames[index], image_size)
        for index in indices
    ]
    num_real = len(frames)

    if num_real < max_frames:
        frames.extend([frames[-1].copy() for _ in range(max_frames - num_real)])

    tensor = np.stack(frames[:max_frames], axis=0).astype(np.float32)
    mask = np.zeros((max_frames,), dtype=np.float32)
    mask[:num_real] = 1.0
    return SequenceTensor(tensor=tensor, mask=mask, num_real_frames=num_real)


def build_sequence(
    sample: SampleRecord,
    max_frames: int = 15,
    image_size: tuple[int, int] = (128, 128),
) -> SequenceTensor:
    indices = select_indices(len(sample.frames), max_frames)
    frames = [preprocess_frame(sample.frames[index], image_size) for index in indices]
    num_real = len(frames)

    if num_real < max_frames:
        frames.extend([frames[-1].copy() for _ in range(max_frames - num_real)])

    tensor = np.stack(frames[:max_frames], axis=0).astype(np.float32)
    mask = np.zeros((max_frames,), dtype=np.float32)
    mask[:num_real] = 1.0
    return SequenceTensor(tensor=tensor, mask=mask, num_real_frames=num_real)
