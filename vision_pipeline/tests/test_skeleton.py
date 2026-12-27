from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_pipeline.landmarks.schema import Landmark
from vision_pipeline.render.skeleton import (
    SkeletonConfig,
    SkeletonRenderer,
    load_skeleton_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HOLISTIC_LSEC = REPO_ROOT / "config" / "skeleton" / "holistic_lsec.json"

# Topología canónica de labios de MediaPipe FaceMesh (índices 0..467).
CANONICAL_LIP_INDICES = frozenset(
    {
        0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95,
        146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314,
        317, 318, 321, 324, 375, 402, 405, 409, 415,
    }
)


def _config() -> SkeletonConfig:
    return SkeletonConfig.model_validate(
        {
            "version": 1,
            "source": "pose",
            "points": {
                "base": ["left_shoulder", "right_shoulder"],
                "highlight": ["nose"],
            },
            "connections": [["left_shoulder", "right_shoulder"]],
            "styles": {
                "point": {"radius": 4, "color": [0, 255, 0]},
                "line": {"thickness": 2, "color": [255, 255, 255]},
                "highlight": {"radius": 7, "color": [0, 200, 255], "glow": True},
            },
            "min_visibility": 0.5,
        }
    )


def test_draws_only_configured_points() -> None:
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    landmarks = {
        "pose": [
            Landmark("nose", 0.5, 0.3, visibility=0.9),
            Landmark("left_shoulder", 0.35, 0.5, visibility=0.9),
            Landmark("right_shoulder", 0.65, 0.5, visibility=0.9),
            Landmark("left_elbow", 0.3, 0.7, visibility=0.9),
        ]
    }
    result = SkeletonRenderer(_config()).draw(frame, landmarks)

    assert result.points_drawn == ["left_shoulder", "right_shoulder", "nose"]
    assert result.connections_drawn == [["left_shoulder", "right_shoulder"]]
    assert frame[192, 320].any()  # nose dibujado (y=0.3*640=192, x=320)
    # La línea de hombros se dibuja en y=320.
    assert frame[320, 320].any()


def test_low_visibility_is_skipped() -> None:
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    landmarks = {"pose": [Landmark("nose", 0.5, 0.3, visibility=0.1)]}
    result = SkeletonRenderer(_config()).draw(frame, landmarks)
    assert result.points_drawn == []
    assert not frame.any()


def test_unknown_landmark_rejected() -> None:
    with pytest.raises(ValueError):
        SkeletonConfig.model_validate(
            {
                "version": 1,
                "source": "pose",
                "points": {"base": ["invented_point"]},
            }
        )


def test_holistic_lsec_has_connected_mouth_group() -> None:
    """El punto aislado en la boca debe ser un grupo de labios conectado."""

    config = load_skeleton_config(HOLISTIC_LSEC)

    mouth = config.points.get("mouth")
    assert mouth is not None, "falta el grupo 'mouth' en holistic_lsec.json"
    assert len(mouth) >= 8

    mouth_set = set(mouth)
    canonical = {f"face_{index}" for index in CANONICAL_LIP_INDICES}
    assert mouth_set <= canonical, "el grupo 'mouth' usa landmarks que no son de labios"

    connected = {name for connection in config.connections for name in connection}
    assert mouth_set <= connected, "hay puntos de boca sin conexión (punto aislado)"

    # Las esquinas de la boca no deben quedar sueltas en el grupo 'face'.
    face = set(config.points.get("face", []))
    assert "face_61" not in face
    assert "face_291" not in face


def test_holistic_lsec_mouth_ring_renders_connected() -> None:
    """El anillo de la boca se dibuja como puntos y líneas, no como un punto suelto."""

    config = load_skeleton_config(HOLISTIC_LSEC)
    mouth = config.points["mouth"]

    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    landmarks = {
        "face": [
            Landmark(name, 0.4 + 0.02 * index, 0.6, visibility=0.9)
            for index, name in enumerate(mouth)
        ]
    }

    result = SkeletonRenderer(config).draw(frame, landmarks)

    assert set(mouth) <= set(result.points_drawn)
    mouth_connections = [
        connection for connection in result.connections_drawn if connection[0] in set(mouth)
    ]
    assert len(mouth_connections) >= 8
