"""Pruebas de preprocesamiento bi-stream: frames 224x224x3 y vector de keypoints 285."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from modelo_lstm.dataset import Keypoint3D, load_sample
from modelo_lstm.preprocessing import (
    DIM_VECTOR_KEYPOINTS,
    NUM_KEYPOINTS_BI_STREAM,
    aplicar_forward_fill_secuencia,
    aplicar_forward_fill_tensor,
    compactar_keypoints_frame,
    compactar_keypoints_secuencia,
    grupos_a_tensor_crudo,
    load_image,
    preparar_frame_rgb,
)


def _pose_referencia() -> list[Keypoint3D]:
    return [
        Keypoint3D(id=0, name="nose", x=0.5, y=0.3, z=0.0, visibility=0.95),
        Keypoint3D(id=11, name="left_shoulder", x=0.3, y=0.6, z=0.0, visibility=0.95),
        Keypoint3D(id=12, name="right_shoulder", x=0.7, y=0.6, z=0.0, visibility=0.95),
    ]


def test_load_image_rgb_224_shape_y_rango(synthetic_dataset: Path) -> None:
    image_path = next((synthetic_dataset / "lexical_level").rglob("*.jpg"))
    image = load_image(image_path, (224, 224))
    assert image.shape == (224, 224, 3)
    assert image.dtype == np.float32
    assert 0.0 <= float(image.min()) and float(image.max()) <= 1.0
    assert np.allclose(image[:, :, 0], image[:, :, 1])
    assert np.allclose(image[:, :, 0], image[:, :, 2])


def test_preparar_frame_rgb_desde_uint8_y_float() -> None:
    gris_u8 = np.full((64, 64), 128, dtype=np.uint8)
    rgb = preparar_frame_rgb(gris_u8)
    assert rgb.shape == (64, 64, 3)
    assert rgb.dtype == np.float32
    assert float(rgb[0, 0, 0]) == pytest.approx(128.0 / 255.0, abs=1e-4)

    gris_f32 = np.full((64, 64), 0.5, dtype=np.float32)
    rgb2 = preparar_frame_rgb(gris_f32)
    assert rgb2.shape == (64, 64, 3)
    assert float(rgb2[0, 0, 2]) == pytest.approx(0.5)


def test_compactar_keypoints_dimension_285_y_referencia_hombros_nariz() -> None:
    assert NUM_KEYPOINTS_BI_STREAM == 57
    assert DIM_VECTOR_KEYPOINTS == 285

    groups = {
        "pose": _pose_referencia(),
        "left_hand": [
            Keypoint3D(id=0, name="left_hand_0", x=0.5, y=0.5, z=0.0, visibility=0.8),
        ],
        "right_hand": [],
    }
    vec = compactar_keypoints_frame(groups, umbral_confianza=0.20)
    assert vec.shape == (285,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))

    # Centro esperado: promedio de nose(0.5,0.3), ls(0.3,0.6), rs(0.7,0.6) -> (0.5, 0.5, 0.0)
    # Escala esperada: distancia entre ls y rs = 0.4
    # left_hand_0 está en posición 15 (tras 15 puntos de pose) -> offset 15*5 = 75
    lh0 = vec[75:80]
    assert lh0[0] == pytest.approx(0.0, abs=1e-5)  # (0.5 - 0.5) / 0.4
    assert lh0[1] == pytest.approx(0.0, abs=1e-5)  # (0.5 - 0.5) / 0.4
    assert lh0[2] == pytest.approx(0.0, abs=1e-5)
    assert lh0[3] == pytest.approx(0.8, abs=1e-5)
    assert lh0[4] == pytest.approx(1.0)


def test_omision_baja_confianza_y_out_of_frame_sin_historial() -> None:
    groups = {
        "pose": _pose_referencia(),
        "left_hand": [
            Keypoint3D(id=0, name="left_hand_0", x=0.2, y=0.2, visibility=0.19),
            Keypoint3D(id=1, name="left_hand_1", x=0.2, y=0.2, visibility=0.9, out_of_frame=True),
            Keypoint3D(id=2, name="left_hand_2", x=0.5, y=0.5, visibility=0.20),
        ],
        "right_hand": [],
    }
    vec = compactar_keypoints_frame(groups, umbral_confianza=0.20)
    # left_hand_0 (<0.20) y left_hand_1 (out_of_frame) -> omitidos [0, 0, 0, 0, 0]
    assert np.allclose(vec[75:80], 0.0)
    assert np.allclose(vec[80:85], 0.0)
    # left_hand_2 (>=0.20) -> válido con máscara 1.0
    assert vec[85 + 3] == pytest.approx(0.20)
    assert vec[85 + 4] == pytest.approx(1.0)


def test_forward_fill_hereda_ultimo_valido_y_omite_primer_frame() -> None:
    f0 = {
        "pose": _pose_referencia(),
        # Primer frame: left_hand_0 con confianza < 0.20 -> no hay historial previo, debe omitirse
        "left_hand": [Keypoint3D(id=0, name="left_hand_0", x=0.1, y=0.1, visibility=0.10)],
        "right_hand": [],
    }
    f1 = {
        "pose": _pose_referencia(),
        "left_hand": [Keypoint3D(id=0, name="left_hand_0", x=0.5, y=0.5, visibility=0.85)],
        "right_hand": [],
    }
    f2 = {
        "pose": _pose_referencia(),
        # Grupo vacío en frame 2 -> debe heredar f1 con visibilidad 0.85 y máscara 1.0
        "left_hand": [],
        "right_hand": [],
    }

    rellenados = aplicar_forward_fill_secuencia([f0, f1, f2], umbral_confianza=0.20)
    v0 = compactar_keypoints_frame(rellenados[0], umbral_confianza=0.20)
    v1 = compactar_keypoints_frame(rellenados[1], umbral_confianza=0.20)
    v2 = compactar_keypoints_frame(rellenados[2], umbral_confianza=0.20)

    # Frame 0 omitido (sin historial previo)
    assert np.allclose(v0[75:80], 0.0)
    # Frame 2 hereda exactamente f1 (incluyendo visibilidad=0.85 y máscara=1.0)
    assert np.allclose(v2[75:80], v1[75:80])
    assert v2[75 + 3] == pytest.approx(0.85)
    assert v2[75 + 4] == pytest.approx(1.0)


def test_respaldo_si_faltan_hombros_y_nariz() -> None:
    groups = {
        "pose": [],
        "left_hand": [Keypoint3D(id=0, name="left_hand_0", x=0.8, y=0.7, z=0.1, visibility=0.9)],
        "right_hand": [],
    }
    vec = compactar_keypoints_frame(groups, umbral_confianza=0.20)
    # Respaldo centro=(0.5, 0.5, 0.0), escala=1.0 -> (0.3, 0.2, 0.1, 0.9, 1.0)
    assert vec[75:80] == pytest.approx([0.3, 0.2, 0.1, 0.9, 1.0], abs=1e-5)


def test_compactar_desde_muestra_sintetica(synthetic_dataset: Path) -> None:
    sample = load_sample(
        next((synthetic_dataset / "lexical_level").rglob("vb_*")), dataset_root=synthetic_dataset
    )
    vec = compactar_keypoints_frame(sample.frames[0].groups, umbral_confianza=0.20)
    assert vec.shape == (285,)
    assert np.all(np.isfinite(vec))


def test_equivalencia_tensor_numpy_con_pydantic_forward_fill_y_compactacion() -> None:
    f0 = {
        "pose": _pose_referencia(),
        "left_hand": [Keypoint3D(id=0, name="wrist", x=0.1, y=0.1, visibility=0.10)],
        "right_hand": [Keypoint3D(id=0, name="wrist", x=0.8, y=0.4, visibility=0.9, presence=0.6)],
    }
    f1 = {
        "pose": _pose_referencia(),
        "left_hand": [Keypoint3D(id=0, name="left_hand_0", x=0.5, y=0.5, z=-0.1, visibility=0.85)],
        "right_hand": [Keypoint3D(id=0, name="right_hand_0", x=0.85, y=0.45, visibility=0.9, out_of_frame=True)],
    }
    f2 = {
        "pose": [],
        "left_hand": [],
        "right_hand": [],
    }
    secuencia = [f0, f1, f2]

    # Ruta Pydantic de referencia
    rellenados = aplicar_forward_fill_secuencia(secuencia, umbral_confianza=0.20)
    ref = np.stack(
        [compactar_keypoints_frame(frame, umbral_confianza=0.20) for frame in rellenados],
        axis=0,
    )

    # Ruta NumPy vectorizada (T, 57, 5)
    tensor = grupos_a_tensor_crudo(secuencia)
    assert tensor.shape == (3, 57, 5)
    assert tensor.dtype == np.float32
    tensor_ff = aplicar_forward_fill_tensor(tensor, umbral_confianza=0.20)
    vec = compactar_keypoints_secuencia(tensor_ff, umbral_confianza=0.20)

    assert vec.shape == ref.shape
    assert vec.dtype == np.float32
    assert np.allclose(vec, ref, atol=1e-5)
