"""Secuencias temporales bi-stream con padding/truncado determinista."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dataset import Keypoint3D, SampleRecord
from .preprocessing import (
    aplicar_forward_fill_tensor,
    compactar_keypoints_secuencia,
    grupos_a_tensor_crudo,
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
    grupos_frames: np.ndarray | list[dict[str, list[Keypoint3D]]],
    max_frames: int = 15,
    image_size: tuple[int, int] = (224, 224),
    *,
    forward_fill: bool = True,
    umbral_confianza: float = 0.20,
) -> SecuenciaBiStream:
    """Construye ``SecuenciaBiStream`` con padding/truncado determinista desde datos en RAM."""

    n_disponibles = int(grupos_frames.shape[0]) if isinstance(grupos_frames, np.ndarray) else len(grupos_frames)
    indices = select_indices(n_disponibles, max_frames)
    if isinstance(grupos_frames, np.ndarray):
        kp_sel = grupos_frames[indices]
    else:
        kp_sel = grupos_a_tensor_crudo([grupos_frames[index] for index in indices])

    if forward_fill:
        kp_sel = aplicar_forward_fill_tensor(kp_sel, umbral_confianza=umbral_confianza)

    frames_rgb = [
        preparar_frame_rgb(imagenes_gris[index], image_size=image_size)
        for index in indices
    ]
    tensor_kp_real = compactar_keypoints_secuencia(kp_sel, umbral_confianza=umbral_confianza)
    num_real = len(frames_rgb)

    if num_real < max_frames:
        faltantes = max_frames - num_real
        frames_rgb.extend([frames_rgb[-1].copy() for _ in range(faltantes)])
        pad_kp = np.repeat(tensor_kp_real[-1:], faltantes, axis=0)
        tensor_kp = np.concatenate([tensor_kp_real, pad_kp], axis=0).astype(np.float32)
    else:
        tensor_kp = tensor_kp_real[:max_frames].astype(np.float32)

    tensor_frames = np.stack(frames_rgb[:max_frames], axis=0).astype(np.float32)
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
    kp_sel = grupos_a_tensor_crudo([sample.frames[index].groups for index in indices])
    if forward_fill:
        kp_sel = aplicar_forward_fill_tensor(kp_sel, umbral_confianza=umbral_confianza)

    frames_rgb = [load_image(sample.frames[index].image_path, image_size) for index in indices]
    tensor_kp_real = compactar_keypoints_secuencia(kp_sel, umbral_confianza=umbral_confianza)
    num_real = len(frames_rgb)

    if num_real < max_frames:
        faltantes = max_frames - num_real
        frames_rgb.extend([frames_rgb[-1].copy() for _ in range(faltantes)])
        pad_kp = np.repeat(tensor_kp_real[-1:], faltantes, axis=0)
        tensor_kp = np.concatenate([tensor_kp_real, pad_kp], axis=0).astype(np.float32)
    else:
        tensor_kp = tensor_kp_real[:max_frames].astype(np.float32)

    tensor_frames = np.stack(frames_rgb[:max_frames], axis=0).astype(np.float32)
    mask = np.zeros((max_frames,), dtype=np.float32)
    mask[:num_real] = 1.0
    return SecuenciaBiStream(
        frames=tensor_frames,
        keypoints=tensor_kp,
        mask=mask,
        num_real_frames=num_real,
    )
