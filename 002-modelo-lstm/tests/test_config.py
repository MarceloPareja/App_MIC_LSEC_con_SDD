"""Pruebas de la configuración Pydantic."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from modelo_lstm.config import DatasetConfig, TrainConfig


def test_dataset_config_defaults() -> None:
    config = DatasetConfig()
    assert config.dataset_root == Path("../dataset_augmented")
    assert config.variant == "all"
    assert config.selected_variants() is None
    assert config.max_frames == 15
    assert config.image_size == (128, 128)
    assert set(config.split_ratios) == {"train", "val", "test"}


def test_dataset_config_accepts_any_variant() -> None:
    assert DatasetConfig(variant="motion").selected_variants() == ["motion"]
    assert DatasetConfig(variant="uniform, motion , quality").selected_variants() == [
        "uniform",
        "motion",
        "quality",
    ]
    assert DatasetConfig(variant="*").variant == "all"
    assert DatasetConfig(variant="espejado_horizontal+rotacion_ligera").selected_variants() == [
        "espejado_horizontal+rotacion_ligera"
    ]


def test_blank_variant_rejected() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(variant="   ")


def test_invalid_max_frames() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(max_frames=5)


def test_invalid_image_size() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(image_size=(32, 32))


def test_empty_subsets_rejected() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(subsets=[])


def test_ratios_must_sum_one() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(split_ratios={"train": 0.5, "val": 0.2, "test": 0.2})


def test_train_config_from_file(tmp_path: Path) -> None:
    path = tmp_path / "train.json"
    path.write_text(
        '{"dataset_root": "data", "epochs": 3, "batch_size": 4, "image_size": [64, 64],'
        ' "max_frames": 10}',
        encoding="utf-8",
    )
    config = TrainConfig.from_file(path)
    assert config.epochs == 3
    assert config.batch_size == 4
    assert config.max_frames == 10


def test_train_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({"unknown": True})


def test_blank_run_name_rejected() -> None:
    with pytest.raises(ValidationError):
        TrainConfig(run_name="  ")
