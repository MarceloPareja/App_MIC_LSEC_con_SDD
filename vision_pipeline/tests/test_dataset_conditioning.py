from __future__ import annotations

import cv2
import numpy as np

from vision_pipeline.dataset.conditioning import (
    VideoConditioner,
    normalize_orientation,
)
from vision_pipeline.dataset.config import DatasetConfig
from vision_pipeline.landmarks.schema import Landmark


def _checkerboard(size: int = 32) -> np.ndarray:
    tile = np.indices((size, size)).sum(axis=0) % 2
    return np.repeat((tile * 255).astype(np.uint8)[..., None], 3, axis=2)


def _config() -> DatasetConfig:
    return DatasetConfig.model_validate(
        {
            "crop": {"output_size": [32, 32]},
            "mask": {
                "provider": "pose_bbox",
                "every_n": 1,
                "feather": 0,
                "expand": 0.05,
                "smoothing": 0.0,
            },
            "filters": [
                {"name": "gaussian", "backend": "opencv", "sigma": 2.0, "radius": 2}
            ],
        }
    )


def test_normalize_orientation_mirrors_frame() -> None:
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    frame[:, 0] = 255
    mirrored = normalize_orientation(frame, 0, mirror=True)
    assert mirrored[0, 0].tolist() == [0, 0, 0]
    assert mirrored[0, 1].tolist() == [255, 255, 255]


def test_conditioner_pose_bbox_mask_is_adaptive() -> None:
    frame = _checkerboard()
    config = _config()

    fallback = VideoConditioner(config, (32, 32))
    fallback.setup()
    fallback_output = fallback.apply(frame.copy(), 0, 0.0)

    adaptive = VideoConditioner(config, (32, 32))
    adaptive.set_landmarks(
        {
            "pose": [
                Landmark(name="left", x=0.80, y=0.20, z=0.0, visibility=1.0),
                Landmark(name="right", x=0.95, y=0.80, z=0.0, visibility=1.0),
            ]
        }
    )
    adaptive.setup()
    adaptive_output = adaptive.apply(frame.copy(), 0, 0.0)

    assert not np.array_equal(fallback_output, adaptive_output)
    left_variance = float(np.var(adaptive_output[:, :8].astype(np.float32)))
    fallback_left_variance = float(np.var(fallback_output[:, :8].astype(np.float32)))
    assert left_variance < fallback_left_variance


def test_conditioner_mirror_matches_flipped_output() -> None:
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame[:, :16] = (10, 20, 30)
    frame[:, 16:] = (200, 210, 220)

    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [32, 32]}, "filters": [], "mirror": True}
    )
    normal = VideoConditioner(
        DatasetConfig.model_validate(
            {"crop": {"output_size": [32, 32]}, "filters": [], "mirror": False}
        ),
        (32, 32),
    )
    mirrored = VideoConditioner(config, (32, 32))
    normal.setup()
    mirrored.setup()

    normal_output = normal.apply(frame.copy(), 0, 0.0)
    mirrored_output = mirrored.apply(frame.copy(), 0, 0.0)
    assert np.array_equal(mirrored_output, cv2.flip(normal_output, 1))
