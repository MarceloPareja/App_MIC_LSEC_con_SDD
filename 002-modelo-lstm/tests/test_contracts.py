"""Validación de los JSON de salida contra los contratos versionados."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from modelo_lstm.glossary import build_glossary

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = REPO_ROOT / "specs" / "005-modelo-lstm" / "contracts"
CONTRACTS_012 = REPO_ROOT / "specs" / "012-optimizacion-lstm-kfold" / "contracts"
CONTRACTS_014 = REPO_ROOT / "specs" / "014-augmentation-tester" / "contracts"


def _load_schema(name: str, folder: Path = CONTRACTS) -> dict:
    return json.loads((folder / name).read_text(encoding="utf-8"))


def test_glossary_document_matches_schema() -> None:
    payload = build_glossary(["comprar_comida", "pedir_ayuda"]).model_dump(mode="json")
    jsonschema.validate(payload, _load_schema("glossary.schema.json"))


def test_prediction_matches_schema() -> None:
    payload = {
        "schema_version": "1.0",
        "sample_id": "vb_000001",
        "predicted": {"index": 0, "name": "comprar_comida", "value": -0.04},
        "probability": 0.87,
        "top3": [
            {"index": 0, "name": "comprar_comida", "probability": 0.87},
            {"index": 1, "name": "pedir_ayuda", "probability": 0.09},
        ],
        "model": "best_model.keras",
        "glossary": "glosario.json",
    }
    jsonschema.validate(payload, _load_schema("prediction.schema.json"))


def test_run_config_matches_schema() -> None:
    payload = {
        "schema_version": "1.0",
        "run_id": "20260101-000000_lstm_cnn",
        "commit": None,
        "seed": 42,
        "dataset_root": "dataset_out",
        "variant": "uniform",
        "subsets": ["lexical_level", "fruits_subset"],
        "max_frames": 15,
        "image_size": [128, 128],
        "batch_size": 8,
        "epochs": 30,
        "learning_rate": 0.001,
        "class_weight": True,
        "glossary_snapshots": False,
        "tensorflow_version": "2.16.0",
        "numpy_version": "1.26.0",
    }
    for variant in ("uniform", "all", "motion", "espejado_horizontal"):
        payload["variant"] = variant
        jsonschema.validate(payload, _load_schema("run-config.schema.json"))


def test_metrics_document_matches_schema() -> None:
    payload = {
        "schema_version": "1.0",
        "run_id": "run",
        "classification": {
            "accuracy": 0.8,
            "precision_macro": 0.8,
            "recall_macro": 0.8,
            "f1_macro": 0.8,
            "f1_weighted": 0.8,
            "top3_accuracy": 1.0,
            "per_class": {
                "comprar_comida": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1}
            },
        },
        "bleu": {
            "smoothing": "method4",
            "tokenizer": "class_label_lowercase_underscore_to_space",
            "per_sample": [
                {
                    "sample_id": "s1",
                    "reference": "comprar comida",
                    "hypothesis": "comprar comida",
                    "bleu_1": 1.0,
                    "bleu_2": 1.0,
                    "bleu_3": 1.0,
                    "bleu_4": 1.0,
                }
            ],
            "per_context": [
                {
                    "context_id": "lexical_level",
                    "context_source": "subset",
                    "samples": 1,
                    "bleu_1": 1.0,
                    "bleu_2": 1.0,
                    "bleu_3": 1.0,
                    "bleu_4": 1.0,
                }
            ],
            "corpus": {"bleu_1": 1.0, "bleu_2": 1.0, "bleu_3": 1.0, "bleu_4": 1.0},
        },
        "per_class_bleu": {"comprar_comida": 1.0},
        "confusion_matrix": {
            "labels": ["comprar_comida"],
            "matrix": [[1]],
            "image_path": "confusion_matrix.png",
        },
        "run": {
            "commit": None,
            "seed": 42,
            "dataset_root": "dataset_out",
            "created_at": "2026-01-01T00:00:00Z",
        },
    }
    jsonschema.validate(payload, _load_schema("metrics.schema.json"))


def test_invalid_metrics_rejected() -> None:
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({}, _load_schema("metrics.schema.json"))


def test_pliegues_document_matches_schema(tmp_path: Path) -> None:
    from conftest import create_dataset_out_fixture
    from modelo_lstm.config import DatasetConfig
    from modelo_lstm.dataset import construir_pliegues, discover_samples

    root = create_dataset_out_fixture(tmp_path / "dataset_out")
    config = DatasetConfig(dataset_root=root, image_size=(64, 64), max_frames=10, k_folds=3)
    discovery = discover_samples(config)
    documento = construir_pliegues(discovery.samples, config)
    jsonschema.validate(
        documento.model_dump(mode="json"),
        _load_schema("pliegues.schema.json", CONTRACTS_012),
    )


def test_run_config_kfold_real_matches_schema(tmp_path: Path) -> None:
    pytest.importorskip("tensorflow")
    from modelo_lstm.config import TrainConfig
    from modelo_lstm.train import _write_run_config

    config = TrainConfig(
        dataset_root=tmp_path / "dataset_out",
        image_size=(64, 64),
        max_frames=10,
        k_folds=3,
    )
    destino = tmp_path / "run_config.json"
    _write_run_config(destino, config, "20261229-000000_lstm_cnn")
    payload = json.loads(destino.read_text(encoding="utf-8"))
    jsonschema.validate(payload, _load_schema("run-config-kfold.schema.json", CONTRACTS_012))


def test_reporte_kfold_matches_schema() -> None:
    payload = {
        "schema_version": "1.0",
        "run_id": "20261229-000000_lstm_cnn",
        "k_folds": 3,
        "seed": 42,
        "clases_activas": 3,
        "clases_excluidas": [
            {
                "class_label": "clase_unica",
                "videos_originales": 1,
                "motivo": "menos_de_2_videos_originales",
            }
        ],
        "pliegue_modelo_final": 0,
        "modelo_final": "best_model.keras",
        "glosario_final": "glosario.json",
        "pliegues": [
            {
                "pliegue": 0,
                "estado": "completado",
                "mejor_epoca": 1,
                "epocas_ejecutadas": 2,
                "val_loss": 1.05,
                "accuracy": 0.75,
                "macro_f1": 0.7,
                "top3_accuracy": 1.0,
                "bleu_1": 0.75,
                "clases_ausentes_val": [],
                "muestras_omitidas": [],
                "duracion_epocas_seg": [1.2, 0.8],
                "sinteticas_por_epoca": 4,
                "ruta_modelo": "pliegue_0/best_model.keras",
            }
        ],
        "agregado_pliegues": {
            "media": {
                "accuracy": 0.75,
                "macro_f1": 0.7,
                "top3_accuracy": 1.0,
                "bleu_1": 0.75,
            },
            "desv_estandar": {
                "accuracy": 0.0,
                "macro_f1": 0.0,
                "top3_accuracy": 0.0,
                "bleu_1": 0.0,
            },
        },
        "metricas_oof": {
            "accuracy": 0.75,
            "macro_f1": 0.7,
            "top3_accuracy": 1.0,
            "bleu_1": 0.75,
        },
        "aumentacion": {
            "objetivo_por_clase": 4,
            "total_sinteticas_generadas": 8,
            "frecuencia_tecnicas": {"rotacion_ligera": 5, "ruido_gaussiano": 3},
        },
        "pico_ram_mb": 256.5,
        "created_at": "2026-12-29T00:00:00Z",
    }
    jsonschema.validate(payload, _load_schema("reporte-kfold.schema.json", CONTRACTS_012))


def test_resumen_augmentation_tester_matches_schema(tmp_path: Path) -> None:
    from conftest import create_dataset_out_fixture
    from modelo_lstm.augmentation_tester import (
        ConfiguracionPruebaAumentacion,
        ejecutar_prueba_aumentacion,
    )
    from modelo_lstm.config import DatasetConfig
    from modelo_lstm.dataset import discover_samples

    root = create_dataset_out_fixture(tmp_path / "dataset_out", include_failed=False)
    muestra = discover_samples(DatasetConfig(dataset_root=root, variant="all")).samples[0]
    out_dir = tmp_path / "out_contract"

    ejecutar_prueba_aumentacion(
        ConfiguracionPruebaAumentacion(
            dataset_root=root,
            sample_id=muestra.sample_id,
            output_dir=out_dir,
            image_size=(64, 64),
            seed=42,
        )
    )
    payload = json.loads((out_dir / "resumen_aumentacion.json").read_text(encoding="utf-8"))
    jsonschema.validate(
        payload,
        _load_schema("resumen_augmentation_tester.schema.json", CONTRACTS_014),
    )
