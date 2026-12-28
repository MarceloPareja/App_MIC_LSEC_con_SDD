"""Prueba smoke de punta a punta con TensorFlow sobre el fixture sintético."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("tensorflow")

from modelo_lstm.cli import main  # noqa: E402
from modelo_lstm.config import TrainConfig  # noqa: E402
from modelo_lstm.evaluate import evaluate  # noqa: E402
from modelo_lstm.predict import predict_sample  # noqa: E402
from modelo_lstm.train import train  # noqa: E402

from conftest import create_synthetic_dataset  # noqa: E402


@pytest.fixture
def train_config(tmp_path: Path) -> TrainConfig:
    root = create_synthetic_dataset(tmp_path / "dataset_out", samples_per_class=2, frames=10)
    return TrainConfig(
        dataset_root=root,
        image_size=(64, 64),
        max_frames=10,
        batch_size=2,
        epochs=1,
        output_dir=tmp_path / "artifacts",
        run_name="smoke",
        class_weight=True,
        glossary_snapshots=False,
    )


def test_train_evaluate_predict(train_config: TrainConfig, tmp_path: Path, capsys) -> None:
    summary = train(train_config)
    run_dir = Path(summary["run_dir"])

    for artifact in (
        "best_model.keras",
        "history.csv",
        "glosario.json",
        "split.json",
        "run_config.json",
    ):
        assert (run_dir / artifact).is_file(), artifact

    glossary = json.loads((run_dir / "glosario.json").read_text(encoding="utf-8"))
    assert len(glossary["words"]) == 3
    assert any(word["value"] != 0.0 for word in glossary["words"])

    metrics = evaluate(
        model_path=run_dir / "best_model.keras",
        run_dir=run_dir,
        config=train_config,
        split="test",
    )
    assert 0.0 <= metrics["classification"]["accuracy"] <= 1.0
    assert "bleu" in metrics
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "confusion_matrix.png").is_file()

    sample_dir = next((Path(train_config.dataset_root) / "lexical_level").rglob("vb_*"))
    prediction = predict_sample(
        model_path=run_dir / "best_model.keras",
        glossary_path=run_dir / "glosario.json",
        sample_path=sample_dir,
        config=train_config,
        dataset_root=Path(train_config.dataset_root),
    )
    assert prediction["schema_version"] == "1.0"
    assert len(prediction["top3"]) == 3
    assert prediction["predicted"]["name"] in {word["name"] for word in glossary["words"]}

    code = main(
        [
            "validate-glossary",
            "--model",
            str(run_dir / "best_model.keras"),
            "--glossary",
            str(run_dir / "glosario.json"),
        ]
    )
    assert code == 0
    assert "Glosario válido" in capsys.readouterr().out
