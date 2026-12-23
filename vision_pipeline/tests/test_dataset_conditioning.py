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


def test_conditioner_normaliza_rotacion_y_usa_dimensiones_visibles() -> None:
    import pytest

    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [32, 32]}, "filters": []}
    )
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    frame[0:10, 0:10] = (255, 0, 0)
    conditioner = VideoConditioner(config, (320, 180), rotation=90)
    conditioner.setup()
    output = conditioner.apply(frame, 0, 0.0)
    assert output.shape == (32, 32, 3)
    assert conditioner.transform.source_size == (180, 320)
    assert conditioner.transform.crop == (0, 0, 180, 320)
    assert conditioner.mode == "full_frame_fallback"
    record = conditioner.to_record(0, 0.0)
    assert record["mode"] == "full_frame_fallback"
    assert record["crop_rect"] == [0, 0, 180, 320]

    # 0°, 180° y 270° no aplican una segunda rotación sobre el cuadro.
    for rotation, visible in (
        (0, (320, 180)),
        (180, (320, 180)),
        (270, (180, 320)),
    ):
        other = VideoConditioner(config, (320, 180), rotation=rotation)
        other.setup()
        result = other.apply(frame, 0, 0.0)
        assert result.shape == (32, 32, 3)
        assert other.transform.source_size == visible
        assert other.visible_size == visible
    with pytest.raises(ValueError):
        VideoConditioner(config, (320, 180), rotation=45)


def test_conditioner_16x9_y_9x16_usan_cuadro_completo_sin_deformar() -> None:
    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [32, 32]}, "filters": []}
    )
    horizontal = VideoConditioner(config, (320, 180))
    vertical = VideoConditioner(config, (180, 320))
    horizontal.setup()
    vertical.setup()
    assert horizontal.transform.crop == (0, 0, 320, 180)
    assert horizontal.transform.resized_size == (32, 18)
    assert horizontal.transform.pad == (0, 7)
    assert vertical.transform.crop == (0, 0, 180, 320)
    assert vertical.transform.resized_size == (18, 32)
    assert vertical.transform.pad == (7, 0)
    assert horizontal.apply(np.zeros((180, 320, 3), dtype=np.uint8), 0, 0.0).shape == (
        32,
        32,
        3,
    )
    assert vertical.apply(np.zeros((320, 180, 3), dtype=np.uint8), 0, 0.0).shape == (
        32,
        32,
        3,
    )


def test_conditioner_manos_cerca_del_borde_activa_cuadro_completo_o_amplia() -> None:
    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [64, 64]}, "filters": []}
    )
    conditioner = VideoConditioner(config, (320, 180))
    conditioner.setup()
    inicial = conditioner.apply(np.zeros((180, 320, 3), dtype=np.uint8), 0, 0.0)
    assert inicial.shape == (64, 64, 3)
    # Landmarks con una mano junto al borde derecho del cuadro de salida.
    conditioner.set_landmarks(
        {
            "pose": [
                Landmark(name="nariz", x=0.5, y=0.3, z=0.0, visibility=1.0),
                Landmark(name="hombro", x=0.4, y=0.5, z=0.0, visibility=1.0),
            ],
            "left_hand": [Landmark(name="mano_i", x=0.1, y=0.5, z=0.0, visibility=1.0)],
            "right_hand": [Landmark(name="mano_d", x=0.98, y=0.5, z=0.0, visibility=1.0)],
        },
        frame_index=0,
    )
    conditioner.apply(np.zeros((180, 320, 3), dtype=np.uint8), 1, 66.0)
    # Al tocar el borde, el encuadre no puede recortar la mano: vuelve al cuadro completo.
    assert conditioner.transform.crop == (0, 0, 320, 180)
    assert conditioner.mode == "full_frame_fallback"
    assert conditioner.to_record(1, 66.0)["source_landmarks_frame"] is None


def test_conditioner_transiciones_suaves_y_limites_validos() -> None:
    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [64, 64]}, "filters": []}
    )
    conditioner = VideoConditioner(config, (640, 360))
    conditioner.setup()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    conditioner.apply(frame, 0, 0.0)
    centros = []
    for index in range(1, 8):
        dx = 0.005 * index
        conditioner.set_landmarks(
            {
                "pose": [
                    Landmark(name="nariz", x=0.5 + dx, y=0.3, z=0.0, visibility=1.0),
                    Landmark(name="hombro", x=0.45 + dx, y=0.5, z=0.0, visibility=1.0),
                ],
                "left_hand": [
                    Landmark(name="mano_i", x=0.35 + dx, y=0.5, z=0.0, visibility=1.0)
                ],
                "right_hand": [
                    Landmark(name="mano_d", x=0.65 + dx, y=0.5, z=0.0, visibility=1.0)
                ],
            },
            frame_index=index - 1,
        )
        conditioner.apply(frame, index, index * 66.0)
        x, y, width, height = conditioner.transform.crop
        assert width > 0 and height > 0
        assert x >= 0 and y >= 0 and x + width <= 640 and y + height <= 360
        assert width == height
        record = conditioner.to_record(index, index * 66.0)
        assert record["mode"] == "adaptive_signer"
        assert record["source_landmarks_frame"] == index - 1
        assert record["crop_rect"] == [x, y, width, height]
        centros.append(x + width / 2)
    desplazamientos = [abs(b - a) for a, b in zip(centros, centros[1:])]
    assert max(desplazamientos) < 80


def test_conditioner_landmarks_ausentes_conserva_cuadro_completo() -> None:
    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [64, 64]}, "filters": []}
    )
    conditioner = VideoConditioner(config, (640, 360))
    conditioner.setup()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    conditioner.apply(frame, 0, 0.0)
    conditioner.set_landmarks({}, frame_index=0)
    conditioner.apply(frame, 1, 66.0)
    assert conditioner.transform.crop == (0, 0, 640, 360)
