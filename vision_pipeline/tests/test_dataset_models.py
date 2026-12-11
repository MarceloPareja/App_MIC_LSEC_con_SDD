from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from vision_pipeline.dataset.config import DatasetConfig
from vision_pipeline.dataset.models import (
    FrameKeypoints,
    Keypoint3D,
    SampleRef,
    VariantOutput,
)


def test_dataset_config_rejects_target_frames_out_of_range() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate({"sampling": {"target_frames": 9}})
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate({"sampling": {"target_frames": 16}})


def test_dataset_config_rejects_duplicate_strategies() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(
            {"sampling": {"strategies": ["uniform", "uniform"]}}
        )


def test_dataset_config_requires_holistic() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate({"landmarks": {"model": "pose"}})


def test_sample_ref_validates_slug_and_subset() -> None:
    with pytest.raises(ValidationError):
        SampleRef(
            sample_id="vb_000001",
            subset="lexical_level",
            class_label="A",
            class_slug="A Mayúscula",
            video_path=Path("v.mp4"),
            label_source="manifest",
            duration_ms=1000,
        )

    sample = SampleRef(
        sample_id="vb_000001",
        subset="lexical_level",
        class_label="A",
        class_slug="a",
        video_path=Path("v.mp4"),
        label_source="manifest",
        duration_ms=1000,
    )
    assert sample.origin == "full_video"


def _frame(index: int) -> FrameKeypoints:
    return FrameKeypoints(
        frame_index=index,
        timestamp_ms=index * 33.0,
        groups={
            "pose": [Keypoint3D(id=0, name="nose", x=0.5, y=0.5, z=-0.1)],
            "face": [],
            "left_hand": [],
            "right_hand": [],
        },
    )


def test_frame_keypoints_fills_all_groups() -> None:
    frame = FrameKeypoints(frame_index=0, timestamp_ms=0.0)
    assert set(frame.groups) == {"pose", "face", "left_hand", "right_hand"}


def test_variant_output_frame_count_rules() -> None:
    with pytest.raises(ValidationError):
        VariantOutput(
            variant="uniform",
            target_frames=15,
            frames=[_frame(index) for index in range(9)],
            status="ok",
        )
    ok = VariantOutput(
        variant="uniform",
        target_frames=15,
        frames=[_frame(index) for index in range(10)],
        status="ok",
    )
    assert len(ok.frames) == 10
    with pytest.raises(ValidationError):
        VariantOutput(variant="motion", target_frames=15, frames=[], status="failed")
