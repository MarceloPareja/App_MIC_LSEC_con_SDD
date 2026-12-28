"""Pruebas de padding y truncado de secuencias."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from modelo_lstm.dataset import load_sample
from modelo_lstm.sequences import build_sequence, select_indices


def test_select_indices_truncates_deterministically() -> None:
    indices = select_indices(20, 10)
    assert indices == select_indices(20, 10)
    assert len(indices) == 10
    assert indices[0] == 0
    assert all(0 <= index < 20 for index in indices)


def test_select_indices_keeps_short_sequence() -> None:
    assert select_indices(10, 15) == list(range(10))


def test_build_sequence_pads_with_last_frame(synthetic_dataset: Path) -> None:
    sample = load_sample(
        next((synthetic_dataset / "lexical_level").rglob("vb_*")), dataset_root=synthetic_dataset
    )
    sequence = build_sequence(sample, max_frames=15, image_size=(64, 64))
    assert sequence.tensor.shape == (15, 64, 64, 4)
    assert sequence.num_real_frames == 10
    assert sequence.mask.sum() == 10
    assert np.allclose(sequence.tensor[9], sequence.tensor[14])


def test_build_sequence_truncates(synthetic_dataset: Path) -> None:
    sample = load_sample(
        next((synthetic_dataset / "lexical_level").rglob("vb_*")), dataset_root=synthetic_dataset
    )
    sequence = build_sequence(sample, max_frames=10, image_size=(64, 64))
    assert sequence.tensor.shape[0] == 10
    assert sequence.num_real_frames == 10
    assert sequence.mask.sum() == 10
