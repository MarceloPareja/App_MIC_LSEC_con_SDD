"""Pruebas de la CLI (sin entrenamiento)."""

from __future__ import annotations

import json
from pathlib import Path

from modelo_lstm.cli import EXIT_INVALID, EXIT_OK, main

from conftest import create_synthetic_dataset


def _write_config(tmp_path: Path, data_root: Path) -> Path:
    config = {
        "dataset_root": str(data_root),
        "image_size": [64, 64],
        "max_frames": 10,
        "batch_size": 2,
        "epochs": 1,
        "output_dir": str(tmp_path / "artifacts"),
        "run_name": "cli",
    }
    path = tmp_path / "train.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_train_dry_run(tmp_path: Path, capsys) -> None:
    root = create_synthetic_dataset(tmp_path / "dataset_out")
    config_path = _write_config(tmp_path, root)
    code = main(["train", "--config", str(config_path), "--dry-run"])
    assert code == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["samples"] == 6
    assert payload["classes"] == 3


def test_train_dry_run_accepts_arbitrary_variant_flag(tmp_path: Path, capsys) -> None:
    root = create_synthetic_dataset(tmp_path / "dataset_out")
    config_path = _write_config(tmp_path, root)
    code = main(["train", "--config", str(config_path), "--variant", "all", "--dry-run"])
    assert code == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["samples"] == 6


def test_train_missing_dataset(tmp_path: Path, capsys) -> None:
    config_path = _write_config(tmp_path, tmp_path / "missing")
    code = main(["train", "--config", str(config_path), "--dry-run"])
    assert code == EXIT_INVALID
    assert "dataset_root" in capsys.readouterr().err


def test_train_cli_k_folds_flags_and_validation(tmp_path: Path, capsys) -> None:
    from conftest import create_dataset_out_fixture

    root = create_dataset_out_fixture(tmp_path / "dataset_out")
    config_path = _write_config(tmp_path, root)

    code_ok = main(
        [
            "train",
            "--config",
            str(config_path),
            "--k-folds",
            "4",
            "--solo-pliegue",
            "0",
            "--objetivo-por-clase",
            "5",
            "--max-transformaciones",
            "2",
            "--limite-cache-mb",
            "128",
            "--learning-rate",
            "0.0005",
            "--dry-run",
        ]
    )
    assert code_ok == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["k_folds"] == 4
    assert payload["clases_excluidas"] == 1

    code_bad_k = main(["train", "--config", str(config_path), "--k-folds", "5", "--dry-run"])
    assert code_bad_k == EXIT_INVALID
    assert "3 o 4" in capsys.readouterr().err

    code_bad_fold = main(
        ["train", "--config", str(config_path), "--k-folds", "3", "--solo-pliegue", "3", "--dry-run"]
    )
    assert code_bad_fold == EXIT_INVALID
    assert "solo_pliegue" in capsys.readouterr().err


def test_train_cli_bistream_y_export_flags(tmp_path: Path, capsys) -> None:
    root = create_synthetic_dataset(tmp_path / "dataset_out")
    config_path = _write_config(tmp_path, root)
    code = main(
        [
            "train",
            "--config",
            str(config_path),
            "--image-size",
            "224",
            "--backbone-weights",
            "none",
            "--backbone-trainable-layers",
            "5",
            "--no-forward-fill",
            "--umbral-confianza",
            "0.2",
            "--dry-run",
        ]
    )
    assert code == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["samples"] == 6

    code_missing = main(
        [
            "export-tflite",
            "--model",
            str(tmp_path / "no_existe.keras"),
            "--output",
            str(tmp_path / "out.tflite"),
        ]
    )
    assert code_missing == EXIT_INVALID


def test_cli_augmentation_tester_catalogo_y_errores(tmp_path: Path, capsys) -> None:
    from conftest import create_dataset_out_fixture
    from modelo_lstm.config import DatasetConfig
    from modelo_lstm.dataset import discover_samples

    root = create_dataset_out_fixture(tmp_path / "dataset_out", include_failed=False)
    config_path = _write_config(tmp_path, root)
    muestra = discover_samples(DatasetConfig(dataset_root=root, variant="all")).samples[0]
    out_dir = tmp_path / "out_aug_cli"

    code = main(
        [
            "augmentation-tester",
            "--dataset-root",
            str(root),
            "--sample-id",
            muestra.sample_id,
            "--config",
            str(config_path),
            "--output-dir",
            str(out_dir),
            "--seed",
            "11",
            "--image-size",
            "64",
            "--tecnicas",
            "rotacion_ligera,cambio_contraste",
        ]
    )
    assert code == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["sample_id"] == muestra.sample_id
    assert (out_dir / "rotacion_ligera_comparacion.png").is_file()
    assert (out_dir / "cambio_contraste_frame.png").is_file()
    assert not (out_dir / "cambio_contraste_comparacion.png").exists()
    assert (out_dir / "resumen_aumentacion.json").is_file()

    code_err = main(
        [
            "augmentation-tester",
            "--dataset-root",
            str(root),
            "--sample-id",
            "inexistente_000",
        ]
    )
    assert code_err == EXIT_INVALID
    assert "Error" in capsys.readouterr().err
