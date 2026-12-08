from __future__ import annotations

import cv2
import numpy as np

from vision_pipeline.config import FilterConfig
from vision_pipeline.dataset.config import DatasetConfig
from vision_pipeline.filters import build_filter_chain
from vision_pipeline.filters.base import FilterContext
from vision_pipeline.filters.focus import FocusFilter
from vision_pipeline.filters.grayscale import GrayscaleFilter
from vision_pipeline.filters.saturation import SaturationFilter


def _context() -> FilterContext:
    return FilterContext(frame_index=0, timestamp_ms=0.0, output_size=(32, 32))


def test_saturation_changes_s_channel_before_gray() -> None:
    frame = np.full((16, 16, 3), (40, 80, 120), dtype=np.uint8)
    filtered = SaturationFilter(FilterConfig(name="saturation", factor=1.5)).apply(
        frame, _context()
    )
    before = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1].mean()
    after = cv2.cvtColor(filtered, cv2.COLOR_BGR2HSV)[..., 1].mean()
    assert after > before


def test_grayscale_returns_three_channels_with_clahe() -> None:
    frame = np.random.default_rng(1).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    filtered = GrayscaleFilter(FilterConfig(name="grayscale", clip_limit=2.0)).apply(
        frame, _context()
    )
    assert filtered.shape == frame.shape
    assert np.array_equal(filtered[..., 0], filtered[..., 1])
    assert np.array_equal(filtered[..., 1], filtered[..., 2])


def test_focus_increases_local_variance_without_changing_size() -> None:
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame[:, 16:] = 255
    filtered = FocusFilter(FilterConfig(name="focus", amount=0.8, radius=2)).apply(
        frame, _context()
    )
    assert filtered.shape == frame.shape
    assert float(np.var(cv2.Laplacian(filtered, cv2.CV_64F))) >= float(
        np.var(cv2.Laplacian(frame, cv2.CV_64F))
    )


def test_chain_preserves_configured_order() -> None:
    config = DatasetConfig.model_validate(
        {
            "filters": [
                {"name": "gaussian", "backend": "opencv"},
                {"name": "saturation", "factor": 1.2},
                {"name": "grayscale"},
                {"name": "focus"},
            ]
        }
    )
    chain = build_filter_chain(config.filters)
    assert [item.name for item in chain] == [
        "gaussian",
        "saturation",
        "grayscale",
        "focus",
    ]
