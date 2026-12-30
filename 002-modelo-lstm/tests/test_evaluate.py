"""Pruebas de evaluación extendida estilo vision_pipeline y 6 gráficos PNG."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from modelo_lstm.config import ConfiguracionEvaluacion, TrainConfig
from modelo_lstm.evaluate import _classification_metrics, evaluate
from modelo_lstm.glossary import build_glossary, save_glossary
from modelo_lstm.graficos import NOMBRES_GRAFICOS


def test_classification_metrics_incluye_estadisticas_vision_pipeline() -> None:
    labels = ["hola", "gracias", "adios"]
    y_true = np.asarray([0, 0, 1, 2], dtype=np.int64)
    probs = np.asarray(
        [
            [0.85, 0.10, 0.05],  # correcto (hola)
            [0.10, 0.30, 0.60],  # error (adios)
            [0.10, 0.70, 0.20],  # correcto (gracias)
            [0.34, 0.33, 0.33],  # baja confianza (< 0.50 -> indeterminado)
        ],
        dtype=np.float32,
    )

    res = _classification_metrics(y_true, probs, labels, umbral_indeterminado=0.50)
    assert res["total"] == 4
    assert res["exactitud"] == pytest.approx(res["accuracy"])
    assert res["indeterminados"] == 1
    assert res["cobertura_predicciones"] == pytest.approx(0.75)
    assert res["clases_predichas_unicas"] == 3
    assert set(res["macro"].keys()) == {"precision", "recall", "f1"}
    assert set(res["ponderado"].keys()) == {"precision", "recall", "f1"}
    assert set(res["confianza"].keys()) == {"min", "mediana", "media", "p95", "max"}
    assert res["per_class"]["hola"]["tp"] == 1
    assert res["per_class"]["hola"]["fn"] == 1
    assert res["per_class"]["adios"]["fp"] == 1


def test_evaluate_oof_genera_metricas_extendidas_y_6_graficos_png(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_eval"
    run_dir.mkdir(parents=True)
    modelo_dummy = run_dir / "best_model.keras"
    modelo_dummy.write_bytes(b"dummy")

    labels = ["hola", "gracias", "adios"]
    save_glossary(run_dir / "glosario.json", build_glossary(labels))

    fold_dir = run_dir / "pliegue_0"
    fold_dir.mkdir()
    (fold_dir / "history.csv").write_text(
        "epoch,loss,accuracy,val_loss,val_accuracy,val_macro_f1,duracion_seg\n"
        "1,1.10,0.40,1.05,0.50,0.48,1.2\n"
        "2,0.80,0.70,0.75,0.75,0.72,1.0\n",
        encoding="utf-8",
    )

    oof = {
        "schema_version": "1.0",
        "predicciones": [
            {
                "sample_id": "s1",
                "source_sample_id": "s1",
                "subset": "lexical_level",
                "class_label": "hola",
                "pliegue": 0,
                "indice_real": 0,
                "indice_predicho": 0,
                "etiqueta_predicha": "hola",
                "probabilidades": [0.8, 0.1, 0.1],
            },
            {
                "sample_id": "s2",
                "source_sample_id": "s2",
                "subset": "lexical_level",
                "class_label": "gracias",
                "pliegue": 0,
                "indice_real": 1,
                "indice_predicho": 1,
                "etiqueta_predicha": "gracias",
                "probabilidades": [0.1, 0.7, 0.2],
            },
            {
                "sample_id": "s3",
                "source_sample_id": "s3",
                "subset": "fruits_subset",
                "class_label": "adios",
                "pliegue": 0,
                "indice_real": 2,
                "indice_predicho": 2,
                "etiqueta_predicha": "adios",
                "probabilidades": [0.05, 0.15, 0.8],
            },
        ],
    }
    (run_dir / "predicciones_oof.json").write_text(
        json.dumps(oof, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cfg = TrainConfig(
        dataset_root=tmp_path,
        evaluacion=ConfiguracionEvaluacion(generar_graficos=True, umbral_indeterminado=0.0),
    )
    metrics = evaluate(modelo_dummy, run_dir, cfg, split="oof")

    assert metrics["classification"]["accuracy"] == pytest.approx(1.0)
    assert metrics["classification"]["clases_predichas_unicas"] == 3
    assert "rendimiento" in metrics and "equipo" in metrics["rendimiento"]
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "confusion_matrix.png").is_file()

    for nombre in NOMBRES_GRAFICOS:
        archivo = run_dir / "graficos" / nombre
        assert archivo.is_file() and archivo.stat().st_size > 0, nombre
