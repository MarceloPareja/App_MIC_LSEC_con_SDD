from __future__ import annotations

import cv2
import numpy as np
import pytest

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


def test_conditioner_manos_cerca_del_borde_amplia_sin_cortar_y_un_solo_eje() -> None:
    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [64, 64]}, "filters": []}
    )
    conditioner = VideoConditioner(config, (320, 180))
    conditioner.setup()
    # Landmarks con ambos hombros y una mano junto al borde derecho del cuadro.
    conditioner.set_landmarks(
        {
            "pose": [
                Landmark(name="nose", x=0.50, y=0.36, z=0.0, visibility=1.0),
                Landmark(name="left_shoulder", x=0.42, y=0.48, z=0.0, visibility=1.0),
                Landmark(name="right_shoulder", x=0.58, y=0.48, z=0.0, visibility=1.0),
            ],
            "left_hand": [],
            "right_hand": [Landmark(name="right_hand_0", x=0.96, y=0.50, z=0.0, visibility=1.0)],
        },
        frame_index=0,
    )
    conditioner.apply(np.zeros((180, 320, 3), dtype=np.uint8), 0, 0.0)
    assert conditioner.mode == "adaptive_signer"
    x, y, w, h = conditioner.transform.crop
    # Incluye el borde derecho donde está la mano y aplica relleno en a lo sumo un eje.
    assert x + w >= int(0.96 * 320)
    assert conditioner.transform.pad[0] == 0 or conditioner.transform.pad[1] == 0


def test_conditioner_transiciones_suaves_y_limites_validos() -> None:
    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [64, 64]}, "filters": []}
    )
    conditioner = VideoConditioner(config, (640, 360))
    conditioner.setup()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    centros = []
    for index in range(0, 8):
        dx = 0.005 * index
        conditioner.set_landmarks(
            {
                "pose": [
                    Landmark(name="nose", x=0.50 + dx, y=0.36, z=0.0, visibility=1.0),
                    Landmark(name="left_shoulder", x=0.42 + dx, y=0.48, z=0.0, visibility=1.0),
                    Landmark(name="right_shoulder", x=0.58 + dx, y=0.48, z=0.0, visibility=1.0),
                ],
                "left_hand": [
                    Landmark(name="left_hand_0", x=0.38 + dx, y=0.52, z=0.0, visibility=1.0)
                ],
                "right_hand": [
                    Landmark(name="right_hand_0", x=0.62 + dx, y=0.52, z=0.0, visibility=1.0)
                ],
            },
            frame_index=index,
        )
        conditioner.apply(frame, index, index * 66.0)
        x, y, width, height = conditioner.transform.crop
        assert width > 0 and height > 0
        assert x >= 0 and y >= 0 and x + width <= 640 and y + height <= 360
        record = conditioner.to_record(index, index * 66.0)
        assert record["mode"] == "adaptive_signer"
        assert record["pad"][0] == 0 or record["pad"][1] == 0
        assert record["crop_rect"] == [x, y, width, height]
        centros.append(x + width / 2)
    desplazamientos = [abs(b - a) for a, b in zip(centros, centros[1:])]
    assert max(desplazamientos) < 40


def test_conditioner_inicializa_ema_directo_en_cuadro_0_y_sostiene_en_fallo_intermedio() -> None:
    from vision_pipeline.geometry import full_frame_transform

    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [64, 64]}, "filters": []}
    )
    conditioner = VideoConditioner(config, (640, 360))
    conditioner.setup()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    assert conditioner.ema_inicializado is False

    ref_full = full_frame_transform((640, 360), config.crop)
    conditioner.set_landmarks(
        {
            "pose": [
                Landmark(name="nose", x=0.50, y=0.36, z=0.0, visibility=1.0),
                Landmark(name="left_shoulder", x=0.43, y=0.48, z=0.0, visibility=1.0),
                Landmark(name="right_shoulder", x=0.57, y=0.48, z=0.0, visibility=1.0),
            ],
        },
        frame_index=0,
        referencia_transform=ref_full,
    )
    conditioner.apply(frame, 0, 0.0)
    assert conditioner.ema_inicializado is True
    assert conditioner.mode == "adaptive_signer"
    crop_cuadro_0 = conditioner.transform.crop
    # Inicializado directamente sin arrastrar el ancho completo 640
    assert crop_cuadro_0[2] < 450

    # Fallo puntual en cuadro intermedio 1: debe sostener el último encuadre válido (FR-008)
    conditioner.set_landmarks({}, frame_index=1)
    conditioner.apply(frame, 1, 66.0)
    assert conditioner.mode == "adaptive_signer"
    assert conditioner.transform.crop == crop_cuadro_0
    assert conditioner.to_record(1, 66.0)["source_landmarks_frame"] == 0


def test_conditioner_sin_deteccion_cuadro_0_inicia_directo_en_cuadro_k() -> None:
    from vision_pipeline.geometry import full_frame_transform

    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [64, 64], "adaptive_smoothing": 0.25}, "filters": []}
    )
    conditioner = VideoConditioner(config, (640, 360))
    conditioner.setup()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    # Cuadros 0 y 1 sin referencias confiables -> full_frame_fallback
    conditioner.apply(frame, 0, 0.0)
    assert conditioner.mode == "full_frame_fallback"
    assert conditioner.ema_inicializado is False
    conditioner.set_landmarks({}, frame_index=0)
    conditioner.apply(frame, 1, 66.0)
    assert conditioner.mode == "full_frame_fallback"
    assert conditioner.transform.crop == (0, 0, 640, 360)

    # Cuadro k=2 detecta hombros por primera vez -> inicializa EMA directo (sin interpolar desde 640x360)
    ref_full = full_frame_transform((640, 360), config.crop)
    conditioner.set_landmarks(
        {
            "pose": [
                Landmark(name="nose", x=0.50, y=0.36, z=0.0, visibility=1.0),
                Landmark(name="left_shoulder", x=0.44, y=0.48, z=0.0, visibility=1.0),
                Landmark(name="right_shoulder", x=0.56, y=0.48, z=0.0, visibility=1.0),
            ],
        },
        frame_index=2,
        referencia_transform=ref_full,
    )
    conditioner.apply(frame, 2, 132.0)
    assert conditioner.ema_inicializado is True
    assert conditioner.mode == "adaptive_signer"
    assert conditioner.transform.crop[2] < 400


def test_movimiento_externo_activa_nueva_deteccion() -> None:
    from vision_pipeline.geometry import transform_from_crop

    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [64, 64]}, "filters": []}
    )
    conditioner = VideoConditioner(config, (1280, 720))
    conditioner.transform = transform_from_crop(
        (1280, 720), (340, 20, 600, 600), config.crop
    )
    conditioner._ema_inicializado = True
    inicial = np.zeros((720, 1280, 3), dtype=np.uint8)
    movido = inicial.copy()
    movido[280:380, 1080:1180] = 255
    assert conditioner.detectar_movimiento_externo(inicial) is False
    assert conditioner.detectar_movimiento_externo(movido) is True
    assert conditioner.detectar_movimiento_externo(movido) is False


def test_mascara_reproyecta_referencias_al_recorte_actual() -> None:
    from vision_pipeline.geometry import full_frame_transform

    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [64, 64]}, "filters": []}
    )
    conditioner = VideoConditioner(config, (1280, 720))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    completa = full_frame_transform((1280, 720), config.crop)

    def referencias(transformacion, centro):
        puntos = []
        for nombre, x, y in (
            ("left_shoulder", centro - 0.07, 0.48),
            ("right_shoulder", centro + 0.07, 0.48),
            ("nose", centro, 0.36),
        ):
            nx, ny = transformacion.source_to_normalized(x, y)
            puntos.append(Landmark(nombre, nx, ny))
        return {"pose": puntos}

    conditioner.set_landmarks(referencias(completa, 0.5), referencia_transform=completa)
    conditioner.encuadrar(frame)
    anterior = conditioner.transform
    puntos = referencias(anterior, 0.56)
    origen = anterior.normalized_to_source(puntos["pose"][0].x, puntos["pose"][0].y)
    conditioner.set_landmarks(puntos)
    conditioner.encuadrar(frame)
    assert conditioner.transform != anterior
    esperado = conditioner.transform.source_to_normalized(*origen)
    punto = conditioner._landmarks["pose"][0]
    assert (punto.x, punto.y) == pytest.approx(esperado)


def test_semilla_incompleta_reproyecta_referencias_al_encuadre_retenido() -> None:
    from vision_pipeline.geometry import full_frame_transform

    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [64, 64]}, "filters": []}
    )
    conditioner = VideoConditioner(config, (1280, 720))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    completa = full_frame_transform((1280, 720), config.crop)

    def punto(nombre, x, y):
        nx, ny = completa.source_to_normalized(x, y)
        return Landmark(nombre, nx, ny)

    conditioner.set_landmarks(
        {"pose": [punto("left_shoulder", 0.43, 0.48), punto("right_shoulder", 0.57, 0.48)]},
        referencia_transform=completa,
    )
    conditioner.encuadrar(frame)
    anterior = conditioner.transform
    conditioner.set_landmarks({"pose": [punto("nose", 0.5, 0.36)]}, referencia_transform=completa)
    conditioner.encuadrar(frame)
    assert conditioner.transform == anterior
    esperado = anterior.source_to_normalized(0.5, 0.36)
    nariz = conditioner._landmarks["pose"][0]
    assert (nariz.x, nariz.y) == pytest.approx(esperado)


def test_mascara_en_cache_se_actualiza_si_cambia_el_recorte(monkeypatch) -> None:
    config = DatasetConfig.model_validate({
        "crop": {"output_size": [64, 64]},
        "mask": {"every_n": 2},
        "filters": [],
    })
    conditioner = VideoConditioner(config, (320, 180))
    llamadas = []

    def obtener(*args):
        llamadas.append(args)
        return np.ones((64, 64), dtype=np.float32)

    monkeypatch.setattr(conditioner.mask_provider, "get", obtener)
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    conditioner.set_recorded_transform((20, 0, 160, 160), "adaptive_signer", 0)
    conditioner.apply(frame, 0, 0)
    conditioner.set_recorded_transform((40, 0, 160, 160), "adaptive_signer", 1)
    conditioner.apply(frame, 1, 66)
    assert len(llamadas) == 2


def test_encuadre_adaptativo_preserva_aspecto_con_letterbox_falso() -> None:
    config = DatasetConfig.model_validate(
        {"crop": {"output_size": [64, 64], "letterbox": False}, "filters": []}
    )
    # 16:9 adaptativo: en respaldo y en ventana ancha no debe deformar la imagen (FR-003, FR-004)
    cond_16x9 = VideoConditioner(config, (320, 180))
    frame_16x9 = np.zeros((180, 320, 3), dtype=np.uint8)
    cond_16x9.encuadrar(frame_16x9)
    assert cond_16x9.mode == "full_frame_fallback"
    assert cond_16x9.transform.resized_size == (64, 36)
    assert cond_16x9.transform.pad == (0, 14)

    ref = cond_16x9.semilla_transform()
    cond_16x9.set_landmarks(
        {
            "pose": [
                Landmark(name="nose", x=0.50, y=0.31, z=0.0, visibility=0.95),
                Landmark(name="left_shoulder", x=0.39, y=0.45, z=0.0, visibility=0.95),
                Landmark(name="right_shoulder", x=0.61, y=0.45, z=0.0, visibility=0.95),
            ]
        },
        frame_index=0,
        referencia_transform=ref,
    )
    cond_16x9.encuadrar(frame_16x9)
    assert cond_16x9.mode == "adaptive_signer"
    _, _, cw, ch = cond_16x9.transform.crop
    rw, rh = cond_16x9.transform.resized_size
    assert cw > ch  # Recorte rectangular que exige relleno vertical simétrico
    assert (rw / cw) == pytest.approx(rh / ch, rel=0.03)
    assert cond_16x9.transform.pad[0] == 0 and cond_16x9.transform.pad[1] > 0

    # Modos ajenos al encuadre adaptativo (rect / proporción "otra") conservan letterbox=False
    cfg_rect = DatasetConfig.model_validate(
        {
            "crop": {
                "mode": "rect",
                "rect": [0, 0, 200, 100],
                "output_size": [64, 64],
                "letterbox": False,
            },
            "filters": [],
        }
    )
    cond_rect = VideoConditioner(cfg_rect, (320, 180))
    assert cond_rect.adaptativo is False
    assert cond_rect.mode == "legacy_center"
    assert cond_rect.transform.resized_size == (64, 64)
    assert cond_rect.transform.pad == (0, 0)
