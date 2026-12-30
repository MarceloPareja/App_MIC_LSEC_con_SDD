"""Pruebas de padding, submuestreo y secuencias bi-stream alineadas."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from modelo_lstm.dataset import Keypoint3D, load_sample
from modelo_lstm.preprocessing import DIM_VECTOR_KEYPOINTS
from modelo_lstm.sequences import (
    SecuenciaBiStream,
    build_sequence,
    construir_secuencia_desde_arreglos,
    select_indices,
)


def test_select_indices_truncates_deterministically() -> None:
    indices = select_indices(20, 10)
    assert indices == select_indices(20, 10)
    assert len(indices) == 10
    assert indices[0] == 0
    assert all(0 <= index < 20 for index in indices)


def test_select_indices_keeps_short_sequence() -> None:
    assert select_indices(10, 15) == list(range(10))


def test_build_sequence_bistream_pads_with_last_frame(synthetic_dataset: Path) -> None:
    sample = load_sample(
        next((synthetic_dataset / "lexical_level").rglob("vb_*")), dataset_root=synthetic_dataset
    )
    sequence = build_sequence(sample, max_frames=15, image_size=(224, 224))
    assert isinstance(sequence, SecuenciaBiStream)
    assert sequence.frames.shape == (15, 224, 224, 3)
    assert sequence.keypoints.shape == (15, DIM_VECTOR_KEYPOINTS)
    assert sequence.frames.dtype == np.float32
    assert sequence.keypoints.dtype == np.float32
    assert sequence.num_real_frames == 10
    assert sequence.mask.sum() == 10
    assert np.allclose(sequence.frames[9], sequence.frames[14])
    assert np.allclose(sequence.keypoints[9], sequence.keypoints[14])


def test_build_sequence_bistream_truncates(synthetic_dataset: Path) -> None:
    sample = load_sample(
        next((synthetic_dataset / "lexical_level").rglob("vb_*")), dataset_root=synthetic_dataset
    )
    sequence = build_sequence(sample, max_frames=10, image_size=(64, 64))
    assert sequence.frames.shape == (10, 64, 64, 3)
    assert sequence.keypoints.shape == (10, 285)
    assert sequence.num_real_frames == 10
    assert sequence.mask.sum() == 10


def test_secuencia_desde_arreglos_grupo_ausente_y_forward_fill() -> None:
    imgs = np.full((6, 64, 64), 120, dtype=np.uint8)
    grupos = []
    for i in range(6):
        lh = (
            [Keypoint3D(id=0, name="left_hand_0", x=0.5, y=0.5, visibility=0.9)]
            if i == 1
            else []
        )
        grupos.append(
            {
                "pose": [
                    Keypoint3D(id=0, name="nose", x=0.5, y=0.3, visibility=0.9),
                    Keypoint3D(id=11, name="left_shoulder", x=0.3, y=0.6, visibility=0.9),
                    Keypoint3D(id=12, name="right_shoulder", x=0.7, y=0.6, visibility=0.9),
                ],
                "left_hand": lh,
                "right_hand": [],  # ausente en todos los frames
            }
        )
    seq_ff = construir_secuencia_desde_arreglos(
        imgs, grupos, max_frames=10, image_size=(64, 64), forward_fill=True, umbral_confianza=0.20
    )
    assert seq_ff.frames.shape == (10, 64, 64, 3)
    assert seq_ff.keypoints.shape == (10, 285)
    # Frame 0 sin historial -> omitido; Frame 2 hereda Frame 1 por forward_fill
    assert np.allclose(seq_ff.keypoints[0, 75:80], 0.0)
    assert np.allclose(seq_ff.keypoints[2, 75:80], seq_ff.keypoints[1, 75:80])
    # right_hand siempre en cero (offset 36*5 = 180)
    assert np.allclose(seq_ff.keypoints[:, 180:], 0.0)

    seq_sin_ff = construir_secuencia_desde_arreglos(
        imgs, grupos, max_frames=10, image_size=(64, 64), forward_fill=False, umbral_confianza=0.20
    )
    assert np.allclose(seq_sin_ff.keypoints[2, 75:80], 0.0)
