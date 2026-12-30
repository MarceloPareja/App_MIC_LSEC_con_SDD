"""Pruebas de exportación dual (.keras -> .tflite FP16) y validación numérica/latencia."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from modelo_lstm.config import ConfiguracionModelo, TrainConfig  # noqa: E402
from modelo_lstm.export import (  # noqa: E402
    describir_equipo,
    exportar_tflite,
    inferir_tflite,
    resumir_latencias,
)
from modelo_lstm.model import build_model  # noqa: E402
from modelo_lstm.preprocessing import DIM_VECTOR_KEYPOINTS  # noqa: E402


def test_resumir_latencias_y_equipo() -> None:
    res = resumir_latencias([10.0, 20.0, 30.0, 40.0])
    assert res["n"] == 4
    assert res["p50_ms"] == pytest.approx(25.0)
    assert res["tasa_menor_1s"] == pytest.approx(1.0)
    equipo = describir_equipo()
    assert "python" in equipo and "numpy" in equipo


def test_exportar_tflite_fp16_valida_paridad_y_entradas(tmp_path: Path) -> None:
    model = build_model(
        n_classes=3,
        max_frames=10,
        image_size=(64, 64),
        modelo_config=ConfiguracionModelo(backbone_weights=None),
    )
    # Fija sesgos diferenciados para validar coincidencia top-1 sin empate numérico
    softmax = model.get_layer("softmax")
    pesos = softmax.get_weights()
    pesos[1] = np.asarray([0.6, -0.3, -0.3], dtype=np.float32)
    softmax.set_weights(pesos)
    keras_path = tmp_path / "best_model.keras"
    tflite_path = tmp_path / "best_model_fp16.tflite"
    model.save(keras_path)

    rng = np.random.default_rng(7)
    muestra = {
        "frames": rng.random((1, 10, 64, 64, 3), dtype=np.float32),
        "keypoints": rng.uniform(-1.0, 1.0, size=(1, 10, DIM_VECTOR_KEYPOINTS)).astype(np.float32),
    }

    resumen = exportar_tflite(
        keras_path,
        tflite_path,
        cuantizacion="fp16",
        tolerancia_probabilidad=0.02,
        muestras_validacion=[muestra],
        repeticiones_latencia=2,
        config=TrainConfig(image_size=(64, 64), max_frames=10),
    )

    assert tflite_path.is_file()
    assert (tmp_path / "exportacion_tflite.json").is_file()
    assert resumen["cuantizacion"] == "fp16"
    assert resumen["n_clases"] == 3
    assert resumen["validacion"]["coincidencia_top1"] is True
    assert resumen["validacion"]["discrepancia_maxima"] <= 0.02
    assert resumen["latencia_tflite_ms"]["p50_ms"] >= 0.0
    assert resumen["latencia_keras_ms"]["p50_ms"] >= 0.0

    probs = inferir_tflite(tflite_path, muestra["frames"], muestra["keypoints"])
    assert probs.shape == (1, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)

    meta_disk = json.loads((tmp_path / "exportacion_tflite.json").read_text(encoding="utf-8"))
    assert meta_disk["modelo_tflite"] == "best_model_fp16.tflite"


def test_exportar_tflite_error_si_modelo_no_existe(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No existe el modelo"):
        exportar_tflite(tmp_path / "inexistente.keras", tmp_path / "out.tflite")
