from __future__ import annotations

from types import SimpleNamespace

from vision_pipeline.dataset.analyzer import VideoAnalyzer
from vision_pipeline.landmarks.mediapipe_source import MediaPipeLandmarker
from vision_pipeline.landmarks.schema import Landmark
from vision_pipeline.models import FACE_LANDMARK_COUNT, FACE_LANDMARK_NAMES


def test_face_landmark_count_is_468() -> None:
    assert FACE_LANDMARK_COUNT == 468
    assert len(FACE_LANDMARK_NAMES) == 468
    assert FACE_LANDMARK_NAMES[-1] == "face_467"


def test_convert_copies_presence_and_world() -> None:
    normalized = [
        SimpleNamespace(x=0.1, y=0.2, z=-0.3, visibility=0.8, presence=0.9),
    ]
    world = [SimpleNamespace(x=1.0, y=2.0, z=3.0)]
    converted = MediaPipeLandmarker._convert(
        normalized, ("nose",), "pose", world
    )
    assert len(converted) == 1
    point = converted[0]
    assert point.presence == 0.9
    assert point.z == -0.3
    assert point.world == {"x": 1.0, "y": 2.0, "z": 3.0}


def test_convert_without_world_keeps_none() -> None:
    normalized = [SimpleNamespace(x=0.5, y=0.5, z=0.0)]
    converted = MediaPipeLandmarker._convert(normalized, ("left_hand_0",), "left_hand")
    assert converted[0].world is None
    assert converted[0].presence is None


def test_dataset_keypoints_preserve_world_and_presence() -> None:
    landmarks = {
        "pose": [
            Landmark(
                name="nose",
                x=0.1,
                y=0.2,
                z=-0.3,
                visibility=0.8,
                presence=0.7,
                world={"x": 0.0, "y": 0.0, "z": -1.0},
            )
        ]
    }
    groups = VideoAnalyzer._to_keypoints(landmarks)
    record = groups["pose"][0]
    assert record.z == -0.3
    assert record.presence == 0.7
    assert record.world is not None
    assert record.world.z == -1.0
