"""Pruebas unitarias TDD para relleno temporal (forward_fill) sobre keyframes."""

from __future__ import annotations

import pytest

from vision_pipeline.dataset.forward_fill import ResumenForwardFill, aplicar_forward_fill
from vision_pipeline.dataset.models import DetectionFlags, FrameKeypoints, Keypoint3D
from vision_pipeline.records import WorldPoint


def _kp(
    idx: int,
    nombre: str,
    x: float,
    y: float,
    z: float = 0.0,
    *,
    visibility: float = 1.0,
    presence: float | None = None,
    out_of_frame: bool = False,
    world: tuple[float, float, float] | None = None,
) -> Keypoint3D:
    return Keypoint3D(
        id=idx,
        name=nombre,
        x=x,
        y=y,
        z=z,
        visibility=visibility,
        presence=presence,
        out_of_frame=out_of_frame,
        world=WorldPoint(x=world[0], y=world[1], z=world[2]) if world else None,
    )


def _frame(
    indice: int,
    *,
    pose: list[Keypoint3D] | None = None,
    face: list[Keypoint3D] | None = None,
    left_hand: list[Keypoint3D] | None = None,
    right_hand: list[Keypoint3D] | None = None,
    detection: DetectionFlags | None = None,
) -> FrameKeypoints:
    grupos = {
        "pose": pose if pose is not None else [],
        "face": face if face is not None else [],
        "left_hand": left_hand if left_hand is not None else [],
        "right_hand": right_hand if right_hand is not None else [],
    }
    det = detection or DetectionFlags(
        pose=bool(grupos["pose"]),
        face=bool(grupos["face"]),
        left_hand=bool(grupos["left_hand"]),
        right_hand=bool(grupos["right_hand"]),
    )
    return FrameKeypoints(
        frame_index=indice,
        timestamp_ms=float(indice * 100),
        groups=grupos,
        detection=det,
    )


def test_forward_fill_sin_huecos_conserva_frames_y_cero_completados() -> None:
    frames = [
        _frame(0, pose=[_kp(0, "nose", 0.5, 0.4, visibility=0.95, presence=0.9)]),
        _frame(1, pose=[_kp(0, "nose", 0.52, 0.41, visibility=0.92, presence=0.88)]),
    ]
    resultado, resumen = aplicar_forward_fill(frames, umbral_confianza=0.5)
    assert len(resultado) == 2
    assert resultado[1].groups["pose"][0].x == pytest.approx(0.52)
    assert resumen == ResumenForwardFill(
        frames_evaluados=2,
        frames_completados=0,
        puntos_completados=0,
        grupos_completados=0,
        por_grupo={"pose": 0, "face": 0, "left_hand": 0, "right_hand": 0},
    )


def test_forward_fill_grupo_ausente_reconstruye_y_activa_detection() -> None:
    mano_valida = [
        _kp(0, "wrist", 0.2, 0.7, -0.05, visibility=0.9, presence=0.85, world=(0.1, 0.2, 0.3)),
        _kp(8, "index_tip", 0.25, 0.65, -0.04, visibility=0.88, presence=0.82),
    ]
    frames = [
        _frame(0, pose=[_kp(0, "nose", 0.5, 0.3)], left_hand=mano_valida),
        _frame(1, pose=[_kp(0, "nose", 0.51, 0.31)], left_hand=[]),
    ]
    resultado, resumen = aplicar_forward_fill(frames, umbral_confianza=0.5)

    mano_f1 = resultado[1].groups["left_hand"]
    assert len(mano_f1) == 2
    assert resultado[1].detection.left_hand is True
    assert mano_f1[0].name == "wrist"
    assert mano_f1[0].x == pytest.approx(0.2)
    assert mano_f1[0].y == pytest.approx(0.7)
    assert mano_f1[0].visibility == pytest.approx(0.9)
    assert mano_f1[0].presence == pytest.approx(0.85)
    assert mano_f1[0].out_of_frame is False
    assert mano_f1[0].world == WorldPoint(x=0.1, y=0.2, z=0.3)

    # El punto válido de pose no fue sobrescrito
    assert resultado[1].groups["pose"][0].x == pytest.approx(0.51)

    assert resumen.frames_completados == 1
    assert resumen.grupos_completados == 1
    assert resumen.puntos_completados == 2
    assert resumen.por_grupo["left_hand"] == 2
    # Sigue cumpliendo validación estricta de esquema 1.1
    FrameKeypoints.model_validate(resultado[1].model_dump())


def test_forward_fill_keypoint_individual_bajo_umbral_y_out_of_frame() -> None:
    frames = [
        _frame(
            0,
            pose=[
                _kp(0, "nose", 0.5, 0.3, visibility=0.95, presence=0.9),
                _kp(11, "left_shoulder", 0.4, 0.5, visibility=0.9, presence=0.85),
                _kp(12, "right_shoulder", 0.6, 0.5, visibility=0.92, presence=None),
            ],
        ),
        _frame(
            1,
            pose=[
                # Válido: debe conservarse
                _kp(0, "nose", 0.53, 0.32, visibility=0.8, presence=0.75),
                # Baja confianza por presence (< 0.5) aunque visibility sea alta
                _kp(11, "left_shoulder", 0.1, 0.1, visibility=0.9, presence=0.2),
                # out_of_frame=True aunque visibility=1.0
                _kp(12, "right_shoulder", 0.99, 0.99, visibility=1.0, out_of_frame=True),
            ],
        ),
    ]
    resultado, resumen = aplicar_forward_fill(frames, umbral_confianza=0.5)

    pose_f1 = {p.name: p for p in resultado[1].groups["pose"]}
    assert pose_f1["nose"].x == pytest.approx(0.53)
    assert pose_f1["left_shoulder"].x == pytest.approx(0.4)
    assert pose_f1["left_shoulder"].presence == pytest.approx(0.85)
    assert pose_f1["left_shoulder"].out_of_frame is False
    assert pose_f1["right_shoulder"].x == pytest.approx(0.6)
    assert pose_f1["right_shoulder"].visibility == pytest.approx(0.92)
    assert pose_f1["right_shoulder"].out_of_frame is False
    assert resumen.frames_completados == 1
    assert resumen.puntos_completados == 2
    assert resumen.grupos_completados == 0
    assert resumen.por_grupo["pose"] == 2


def test_forward_fill_fuentes_historicas_distintas_por_keypoint() -> None:
    frames = [
        _frame(
            0,
            pose=[
                _kp(0, "punto_a", 0.1, 0.1, visibility=0.9),
                _kp(1, "punto_b", 0.2, 0.2, visibility=0.9),
            ],
        ),
        _frame(
            1,
            pose=[
                _kp(0, "punto_a", 0.15, 0.15, visibility=0.9),
                _kp(1, "punto_b", 0.0, 0.0, visibility=0.1),  # baja confianza
            ],
        ),
        _frame(
            2,
            pose=[
                _kp(0, "punto_a", 0.25, 0.25, visibility=0.9),
                _kp(1, "punto_b", 0.0, 0.0, visibility=0.1),  # baja confianza
            ],
        ),
        _frame(
            3,
            pose=[
                _kp(0, "punto_a", 0.0, 0.0, visibility=0.1),  # debe tomar de t=2 (0.25)
                _kp(1, "punto_b", 0.0, 0.0, visibility=0.1),  # debe tomar de t=0 (0.2)
            ],
        ),
    ]
    resultado, resumen = aplicar_forward_fill(frames, umbral_confianza=0.5)
    f3 = {p.name: p for p in resultado[3].groups["pose"]}
    assert f3["punto_a"].x == pytest.approx(0.25)
    assert f3["punto_b"].x == pytest.approx(0.2)
    assert resumen.frames_completados == 3
    assert resumen.puntos_completados == 4


def test_forward_fill_sin_historial_previo_no_rellena_desde_futuro() -> None:
    frames = [
        _frame(0, pose=[_kp(0, "nose", 0.0, 0.0, visibility=0.1)], left_hand=[]),
        _frame(1, pose=[_kp(0, "nose", 0.0, 0.0, visibility=0.2)], left_hand=[]),
        _frame(
            2,
            pose=[_kp(0, "nose", 0.5, 0.5, visibility=0.95)],
            left_hand=[_kp(0, "wrist", 0.3, 0.6, visibility=0.9)],
        ),
    ]
    resultado, resumen = aplicar_forward_fill(frames, umbral_confianza=0.5)
    # Frames 0 y 1 no tienen historial previo: permanecen sin rellenar
    assert resultado[0].groups["pose"][0].visibility == pytest.approx(0.1)
    assert resultado[0].groups["left_hand"] == []
    assert resultado[0].detection.left_hand is False
    assert resultado[1].groups["pose"][0].visibility == pytest.approx(0.2)
    assert resultado[1].groups["left_hand"] == []
    assert resumen.frames_completados == 0
    assert resumen.puntos_completados == 0


def test_forward_fill_secuencia_vacia() -> None:
    resultado, resumen = aplicar_forward_fill([], umbral_confianza=0.5)
    assert resultado == []
    assert resumen.frames_evaluados == 0
    assert resumen.puntos_completados == 0
