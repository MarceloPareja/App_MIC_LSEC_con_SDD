from __future__ import annotations

import numpy as np
import pytest

from vision_pipeline.config import CropConfig
from vision_pipeline.geometry import (
    build_transform,
    center_crop_rect,
    clasificar_proporcion,
    dimensiones_visibles,
    full_frame_transform,
    orientacion_visible,
    parse_aspect,
)


def test_parse_aspect() -> None:
    assert parse_aspect("16:9") == pytest.approx(16 / 9)
    assert parse_aspect("1x1") == pytest.approx(1.0)
    assert parse_aspect(None) is None
    with pytest.raises(ValueError):
        parse_aspect("abc")


def test_center_crop_square() -> None:
    assert center_crop_rect(1920, 1080, 1.0) == (420, 0, 1080, 1080)


def test_center_crop_wide_source() -> None:
    x, y, width, height = center_crop_rect(3840, 1080, 1.0)
    assert width == height == 1080
    assert x == (3840 - 1080) // 2
    assert y == 0


def test_transform_letterbox() -> None:
    config = CropConfig(
        mode="rect",
        rect=(0, 0, 1000, 500),
        output_size=(640, 640),
        letterbox=True,
    )
    transform = build_transform((1000, 500), config)
    assert transform.crop == (0, 0, 1000, 500)
    assert transform.resized_size == (640, 320)
    assert transform.pad == (0, 160)

    frame = np.full((500, 1000, 3), 255, dtype=np.uint8)
    output = transform.apply(frame)
    assert output.shape == (640, 640, 3)
    assert int(output[0].sum()) == 0
    assert int(output[159].sum()) == 0
    assert int(output[160].mean()) == 255
    assert int(output[-1].sum()) == 0


def test_transform_center_square_output() -> None:
    config = CropConfig(mode="center", aspect="1:1", output_size=(640, 640))
    transform = build_transform((1920, 1080), config)
    assert transform.crop == (420, 0, 1080, 1080)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert transform.apply(frame).shape == (640, 640, 3)


def test_normalized_to_source_center() -> None:
    config = CropConfig(
        mode="rect",
        rect=(0, 0, 1000, 500),
        output_size=(640, 640),
        letterbox=True,
    )
    transform = build_transform((1000, 500), config)
    x, y = transform.normalized_to_source(0.5, 0.5)
    assert x == pytest.approx(0.5, abs=1e-5)
    assert y == pytest.approx(0.5, abs=1e-5)


def test_clasificar_proporcion_objetivo_y_tolerancia() -> None:
    assert clasificar_proporcion(1280, 720) == "16:9"
    assert clasificar_proporcion(720, 1280) == "9:16"
    assert clasificar_proporcion(1255, 720) == "16:9"
    assert clasificar_proporcion(1304, 720) == "16:9"
    assert clasificar_proporcion(720, 1306) == "9:16"
    assert clasificar_proporcion(720, 1255) == "9:16"
    assert clasificar_proporcion(1000, 1000) == "otra"
    assert clasificar_proporcion(1400, 720) == "otra"
    assert orientacion_visible(1280, 720) == "landscape"
    assert orientacion_visible(720, 1280) == "portrait"
    assert orientacion_visible(1000, 1000) == "other"


def test_dimensiones_visibles_intercambian_rotacion() -> None:
    assert dimensiones_visibles(1280, 720, 0) == (1280, 720)
    assert dimensiones_visibles(1280, 720, 180) == (1280, 720)
    assert dimensiones_visibles(1280, 720, 90) == (720, 1280)
    assert dimensiones_visibles(1280, 720, 270) == (720, 1280)


def test_transform_cuadro_completo_sin_deformar() -> None:
    config = CropConfig(mode="center", aspect="1:1", output_size=(640, 640), letterbox=True)
    transform = full_frame_transform((1280, 720), config)
    assert transform.crop == (0, 0, 1280, 720)
    assert transform.resized_size == (640, 360)
    assert transform.pad == (0, 140)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert transform.apply(frame).shape == (640, 640, 3)


def test_ventana_adaptable_contiene_pose_brazos_y_manos() -> None:
    from vision_pipeline.geometry import calcular_ventana_adaptable

    config = CropConfig(mode="center", output_size=(640, 640), letterbox=True)
    transform = full_frame_transform((1280, 720), config)
    landmarks = {
        "pose": [
            {"name": "nariz", "x": 0.5, "y": 0.3, "visibility": 1.0},
            {"name": "hombro", "x": 0.4, "y": 0.5, "visibility": 1.0},
        ],
        "left_hand": [{"name": "mano_i", "x": 0.32, "y": 0.6, "visibility": 1.0}],
        "right_hand": [{"name": "mano_d", "x": 0.68, "y": 0.6, "visibility": 1.0}],
    }
    rect = calcular_ventana_adaptable(
        (1280, 720), landmarks, transform, tamano_salida=(640, 640), margen=0.15
    )
    assert rect is not None
    x, y, width, height = rect
    assert width == height > 0
    assert x >= 0 and y >= 0
    assert x + width <= 1280 and y + height <= 720
    from vision_pipeline.geometry import ventana_contiene_landmarks

    assert ventana_contiene_landmarks((1280, 720), landmarks, transform, rect)


def test_ventana_adaptable_fallback_sin_manos_o_fuera_de_cuadro() -> None:
    from vision_pipeline.geometry import calcular_ventana_adaptable

    config = CropConfig(mode="center", output_size=(640, 640), letterbox=True)
    transform = full_frame_transform((1280, 720), config)
    incompleto = {
        "pose": [{"name": "nariz", "x": 0.5, "y": 0.3, "visibility": 1.0}],
        "left_hand": [{"name": "mano_i", "x": 0.2, "y": 0.6, "visibility": 1.0}],
        "right_hand": [],
    }
    assert calcular_ventana_adaptable((1280, 720), incompleto, transform) is None
    fuera = {
        "pose": [{"name": "nariz", "x": 1.2, "y": 0.3, "visibility": 1.0}],
        "left_hand": [{"name": "mano_i", "x": 0.2, "y": 0.6, "visibility": 1.0}],
        "right_hand": [{"name": "mano_d", "x": 0.8, "y": 0.6, "visibility": 1.0}],
    }
    assert calcular_ventana_adaptable((1280, 720), fuera, transform) is None
