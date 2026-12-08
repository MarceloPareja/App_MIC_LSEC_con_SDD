from __future__ import annotations

import pytest

from vision_pipeline.dataset.config import SamplingConfig
from vision_pipeline.dataset.sampling import (
    FrameScore,
    InsufficientFramesError,
    select_frames,
    select_histogram,
    select_motion,
    select_uniform,
)


def _scores(count: int) -> list[FrameScore]:
    return [
        FrameScore(
            frame_index=index,
            motion=(index * 7 % count) / count,
            quality=(index * 3 % count) / count,
            histogram=(index * 5 % count) / count,
            histogram_vector=[index / count, 1.0 - index / count],
        )
        for index in range(count)
    ]


def test_uniform_returns_sorted_unique_within_range() -> None:
    indices = select_uniform(_scores(40), 15)
    assert len(indices) == 15
    assert indices == sorted(set(indices))
    assert indices[0] == 0 and indices[-1] == 39


def test_motion_returns_between_10_and_15_frames() -> None:
    indices = select_motion(_scores(40), 15, min_gap=2)
    assert 10 <= len(indices) <= 15
    assert indices == sorted(set(indices))


def test_histogram_is_deterministic_and_unique() -> None:
    first = select_histogram(_scores(30), 12, min_gap=2)
    second = select_histogram(_scores(30), 12, min_gap=2)
    assert first == second
    assert len(first) == len(set(first))
    assert first == sorted(first)


def test_insufficient_frames_below_ten() -> None:
    with pytest.raises(InsufficientFramesError):
        select_frames("uniform", _scores(9), SamplingConfig())


def test_overlap_between_variants_is_allowed() -> None:
    scores = _scores(30)
    config = SamplingConfig(target_frames=15, min_gap_frames=0)
    uniform = set(select_frames("uniform", scores, config))
    quality = set(select_frames("quality", scores, config))
    # El solapamiento no invalida ninguna variante.
    assert uniform
    assert quality
