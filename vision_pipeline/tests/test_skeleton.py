from __future__ import annotations

import json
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
CLASIFICACION = REPO_ROOT / "config" / "clasificacion.json"

# Topología canónica de manos de MediaPipe (HAND_CONNECTIONS).
CANONICAL_HAND_CONNECTIONS = frozenset(
    {
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    }
)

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


def test_holistic_lsec_points_match_clasificacion() -> None:
    """El esqueleto debe dibujar exactamente los puntos usados por el clasificador."""

    config = load_skeleton_config(HOLISTIC_LSEC)
    clasificacion = json.loads(CLASIFICACION.read_text(encoding="utf-8"))
    orden = clasificacion["orden_puntos"]
    esperados = set(orden["manos_brazos"]) | set(orden["cara_torso"])

    dibujados = {name for grupo in config.points.values() for name in grupo}
    assert dibujados == esperados


def test_holistic_lsec_manos_siguen_topologia_mediapipe() -> None:
    """Cada mano debe incluir las 21 conexiones canónicas de MediaPipe."""

    config = load_skeleton_config(HOLISTIC_LSEC)
    conexiones = {frozenset(par) for par in config.connections}

    for lado in ("left_hand", "right_hand"):
        configuradas = set(config.points[lado])
        assert len(configuradas) == 21
        esperadas = {
            frozenset((f"{lado}_{a}", f"{lado}_{b}"))
            for a, b in CANONICAL_HAND_CONNECTIONS
        }
        assert esperadas <= conexiones

        # No debe haber conexiones de mano fuera de la topología canónica.
        de_mano = {
            par
            for par in conexiones
            if par <= {f"{lado}_{i}" for i in range(21)}
        }
        assert de_mano == esperadas


def test_holistic_lsec_rostro_cejas_y_pose_sin_orejas_mandibula_ni_puente() -> None:
    """El esqueleto excluye orejas, mandíbula y puente nasal y usa pose para nariz y ojos."""

    config = load_skeleton_config(HOLISTIC_LSEC)
    dibujados = {name for grupo in config.points.values() for name in grupo}

    excluidos = {
        "face_1", "face_4", "face_6", "face_168",
        "face_33", "face_133", "face_159", "face_263", "face_362", "face_467",
        "face_152", "face_397", "face_234", "face_454",
    }
    assert dibujados.isdisjoint(excluidos)

    cejas = ["face_46", "face_105", "face_55", "face_276", "face_334", "face_285"]
    assert config.points["face"] == cejas

    pose_rostro = {
        "nose",
        "left_eye_inner", "left_eye", "left_eye_outer",
        "right_eye_inner", "right_eye", "right_eye_outer",
    }
    assert pose_rostro <= set(config.points["base"])

    conexiones = {frozenset(par) for par in config.connections}
    for par in (
        ("face_46", "face_105"),
        ("face_105", "face_55"),
        ("face_276", "face_334"),
        ("face_334", "face_285"),
        ("left_eye_inner", "left_eye"),
        ("left_eye", "left_eye_outer"),
        ("right_eye_inner", "right_eye"),
        ("right_eye", "right_eye_outer"),
    ):
        assert frozenset(par) in conexiones

