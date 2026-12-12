"""Pruebas de preprocesamiento de imagen y landmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from modelo_lstm.dataset import FrameRecord, Keypoint3D, load_sample
from modelo_lstm.preprocessing import GROUP_CHANNELS, landmark_heatmaps, load_image, preprocess_frame


def test_load_image_shape(synthetic_dataset: Path) -> None:
    image_path = next((synthetic_dataset / "lexical_level").rglob("*.jpg"))
    image = load_image(image_path, (64, 64))
    assert image.shape == (64, 64, 1)
    assert image.dtype == np.float32
    assert 0.0 <= float(image.min()) and float(image.max()) <= 1.0


def test_landmark_heatmaps_channels() -> None:
    groups = {
        "pose": [Keypoint3D(id=0, name="nose", x=0.5, y=0.5, visibility=1.0)],
        "left_hand": [Keypoint3D(id=0, name="wrist", x=0.25, y=0.25, visibility=0.5)],
        "right_hand": [
            Keypoint3D(id=0, name="wrist", x=0.75, y=0.75, visibility=0.0),
        ],
    }
    heatmaps = landmark_heatmaps(groups, (64, 64))
    assert heatmaps.shape == (64, 64, len(GROUP_CHANNELS))
    assert heatmaps[:, :, 0].max() > 0
    assert heatmaps[:, :, 1].max() > 0
    # visibility 0 no dibuja nada
    assert heatmaps[:, :, 2].max() == 0


def test_out_of_frame_is_ignored() -> None:
    groups = {
        "pose": [Keypoint3D(id=0, name="nose", x=0.5, y=0.5, visibility=1.0, out_of_frame=True)]
    }
    heatmaps = landmark_heatmaps(groups, (64, 64))
    assert heatmaps[:, :, 0].max() == 0


def test_preprocess_frame_shape(synthetic_dataset: Path) -> None:
    sample = load_sample(
        next((synthetic_dataset / "lexical_level").rglob("vb_*")), dataset_root=synthetic_dataset
    )
    frame: FrameRecord = sample.frames[0]
    tensor = preprocess_frame(frame, (64, 64))
    assert tensor.shape == (64, 64, 4)
    assert tensor.dtype == np.float32
