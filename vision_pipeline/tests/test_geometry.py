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


def test_ventana_adaptable_16x9_medio_cuerpo_y_unimanual() -> None:
    from vision_pipeline.geometry import (
        calcular_ventana_adaptable,
        transform_from_crop,
        ventana_contiene_landmarks,
    )

    config = CropConfig(mode="center", output_size=(640, 640), letterbox=True)
    # 1920x1080 en full_frame_transform: scale=1/3, resized=(640, 360), pad=(0, 140)
    # y_norm en [140/640=0.21875, 500/640=0.78125]
    transform = full_frame_transform((1920, 1080), config)
    landmarks = {
        "pose": [
            {"name": "nose", "x": 0.50, "y": 0.36, "visibility": 0.95},
            {"name": "left_shoulder", "x": 0.41, "y": 0.48, "visibility": 0.95},
            {"name": "right_shoulder", "x": 0.59, "y": 0.48, "visibility": 0.95},
            {"name": "right_elbow", "x": 0.65, "y": 0.58, "visibility": 0.90},
            {"name": "right_wrist", "x": 0.68, "y": 0.52, "visibility": 0.90},
            # Piernas fuera de cuadro / baja visibilidad (plano de medio cuerpo)
            {"name": "left_ankle", "x": 0.42, "y": 1.25, "visibility": 0.05, "out_of_frame": True},
        ],
        "left_hand": [],  # Seña unimanual (solo mano derecha visible)
        "right_hand": [{"name": "right_hand_0", "x": 0.69, "y": 0.51, "visibility": 0.9}],
    }
    rect = calcular_ventana_adaptable(
        (1920, 1080), landmarks, transform, tamano_salida=(640, 640), margen=0.15
    )
    assert rect is not None
    x, y, width, height = rect
    assert x >= 0 and y >= 0
    assert x + width <= 1920 and y + height <= 1080
    assert width < 1920  # No cae en cuadro completo
    nuevo_t = transform_from_crop((1920, 1080), rect, config)
    # Relleno simétrico en a lo sumo un eje y área de relleno <= 25 %
    assert nuevo_t.pad[0] == 0 or nuevo_t.pad[1] == 0
    area_relleno = 1.0 - (nuevo_t.resized_size[0] * nuevo_t.resized_size[1]) / (640 * 640)
    assert area_relleno <= 0.25
    assert ventana_contiene_landmarks((1920, 1080), landmarks, transform, rect)


def test_ventana_adaptable_16x9_descentrado_y_letterbox_vertical_sin_tope_30px() -> None:
    from vision_pipeline.geometry import calcular_ventana_adaptable, transform_from_crop

    config = CropConfig(mode="center", output_size=(640, 640), letterbox=True)
    transform = full_frame_transform((1920, 1080), config)
    # Signante cercano a cámara y ligeramente descentrado a la derecha (lado > 1080, requiere > 30px de letterbox vertical)
    landmarks = {
        "pose": [
            {"name": "nose", "x": 0.62, "y": 0.31, "visibility": 0.95},
            {"name": "left_shoulder", "x": 0.51, "y": 0.45, "visibility": 0.95},
            {"name": "right_shoulder", "x": 0.73, "y": 0.45, "visibility": 0.95},
        ],
        "left_hand": [],
        "right_hand": [],
    }
    rect = calcular_ventana_adaptable(
        (1920, 1080), landmarks, transform, tamano_salida=(640, 640), margen=0.15
    )
    assert rect is not None
    x, y, width, height = rect
    # Desplaza dentro del alto completo (y=0, height=1080) y recorta horizontalmente (width > 1080 + 30)
    assert y == 0 and height == 1080
    assert 1120 < width <= 1920
    assert x > 0  # Centrado hacia la derecha alrededor del signante
    nuevo_t = transform_from_crop((1920, 1080), rect, config)
    assert nuevo_t.pad[0] == 0 and nuevo_t.pad[1] > 0


def test_ventana_adaptable_retorna_none_sin_ambos_hombros() -> None:
    from vision_pipeline.geometry import calcular_ventana_adaptable

    config = CropConfig(mode="center", output_size=(640, 640), letterbox=True)
    transform = full_frame_transform((1280, 720), config)
    solo_un_hombro = {
        "pose": [
            {"name": "nose", "x": 0.5, "y": 0.35, "visibility": 1.0},
            {"name": "left_shoulder", "x": 0.4, "y": 0.5, "visibility": 1.0},
        ],
        "left_hand": [{"name": "left_hand_0", "x": 0.3, "y": 0.6, "visibility": 1.0}],
        "right_hand": [{"name": "right_hand_0", "x": 0.7, "y": 0.6, "visibility": 1.0}],
    }
    assert calcular_ventana_adaptable((1280, 720), solo_un_hombro, transform) is None
    hombro_fuera = {
        "pose": [
            {"name": "left_shoulder", "x": 1.2, "y": 0.5, "visibility": 1.0},
            {"name": "right_shoulder", "x": 0.6, "y": 0.5, "visibility": 1.0},
        ],
    }
    assert calcular_ventana_adaptable((1280, 720), hombro_fuera, transform) is None


def test_ventana_adaptable_9x16_recorta_exceso_vertical_y_desplaza() -> None:
    from vision_pipeline.geometry import calcular_ventana_adaptable, transform_from_crop

    config = CropConfig(mode="center", output_size=(640, 640), letterbox=True)
    # 720x1280 en full_frame_transform: scale=0.5, resized=(360, 640), pad=(140, 0)
    # x_norm en [140/640=0.21875, 500/640=0.78125]
    transform = full_frame_transform((720, 1280), config)
    # Signante en plano medio-abierto cerca de la parte superior (sobra espacio abajo)
    landmarks = {
        "pose": [
            {"name": "nose", "x": 0.50, "y": 0.14, "visibility": 0.95},
            {"name": "left_shoulder", "x": 0.39, "y": 0.25, "visibility": 0.95},
            {"name": "right_shoulder", "x": 0.61, "y": 0.25, "visibility": 0.95},
        ],
        "left_hand": [],
        "right_hand": [],
    }
    rect = calcular_ventana_adaptable((720, 1280), landmarks, transform)
    assert rect is not None
    x, y, width, height = rect
    # Desplaza al borde superior (y=0), recorta exceso inferior (height < 1280) y usa ancho disponible (720)
    assert x == 0 and width == 720
    assert y == 0
    assert 720 < height < 1280
    nuevo_t = transform_from_crop((720, 1280), rect, config)
    assert nuevo_t.pad[1] == 0 and nuevo_t.pad[0] > 0  # Solo relleno horizontal
    area_relleno = 1.0 - (nuevo_t.resized_size[0] * nuevo_t.resized_size[1]) / (640 * 640)
    assert area_relleno < 0.438


def test_ventana_adaptable_9x16_plano_cerrado_ocupa_altura_solo_horizontal() -> None:
    from vision_pipeline.geometry import calcular_ventana_adaptable, transform_from_crop

    config = CropConfig(mode="center", output_size=(640, 640), letterbox=True)
    transform = full_frame_transform((720, 1280), config)
    # Plano cerrado móvil: hombros muy anchos -> lado > 1280 > 720 (requiere ampliación vertical + horizontal)
    landmarks = {
        "pose": [
            {"name": "nose", "x": 0.50, "y": 0.22, "visibility": 0.95},
            {"name": "left_shoulder", "x": 0.30, "y": 0.42, "visibility": 0.95},
            {"name": "right_shoulder", "x": 0.70, "y": 0.42, "visibility": 0.95},
        ],
        "left_hand": [],
        "right_hand": [],
    }
    rect = calcular_ventana_adaptable(
        (720, 1280), landmarks, transform, max_relleno_vertical_px=30
    )
    assert rect == (0, 0, 720, 1280)
    nuevo_t = transform_from_crop((720, 1280), rect, config)
    # Ocupa toda la altura disponible para generar el cuadrado; relleno solo horizontal <= 43.8 %
    assert nuevo_t.pad == (140, 0)
    area_relleno = 1.0 - (nuevo_t.resized_size[0] * nuevo_t.resized_size[1]) / (640 * 640)
    assert area_relleno <= 0.438


@pytest.mark.parametrize("centro_y", [0.15, 0.85])
def test_ventana_vertical_desborde_mayor_30_px_desplaza_sin_relleno_vertical(
    centro_y: float,
) -> None:
    from vision_pipeline.geometry import (
        calcular_ventana_adaptable,
        extraer_referencias_tren_superior,
        transform_from_crop,
    )

    config = CropConfig()
    completa = full_frame_transform((720, 1280), config)
    hombros = []
    for nombre, x in (("left_shoulder", 0.30), ("right_shoulder", 0.70)):
        nx, ny = completa.source_to_normalized(x, centro_y)
        hombros.append({"name": nombre, "x": nx, "y": ny, "visibility": 1.0})
    referencias = {"pose": hombros}
    anatomia = extraer_referencias_tren_superior((720, 1280), referencias, completa)
    assert anatomia is not None
    desborde = max(-anatomia.y_cabeza_superior, anatomia.y_cadera_inferior - 1280)
    assert desborde > 30
    rect = calcular_ventana_adaptable(
        (720, 1280), referencias, completa, max_relleno_vertical_px=30
    )
    assert rect is not None
    ajuste = transform_from_crop((720, 1280), rect, config)
    assert ajuste.pad[1] == 0
    assert rect[1] >= 0 and rect[1] + rect[3] <= 1280
