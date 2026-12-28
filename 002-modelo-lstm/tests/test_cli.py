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
