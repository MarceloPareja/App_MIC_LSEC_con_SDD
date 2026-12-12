"""Pruebas de descubrimiento, entidades y splits del dataset."""

from __future__ import annotations

from pathlib import Path

from modelo_lstm.config import DatasetConfig
from modelo_lstm.dataset import (
    assign_splits,
    class_labels,
    discover_samples,
    load_sample,
    save_split,
)

from conftest import create_synthetic_dataset


def test_discover_samples(dataset_config: DatasetConfig) -> None:
    result = discover_samples(dataset_config)
    assert len(result.samples) == 6
    assert result.errors == []
    sample = result.samples[0]
    assert sample.variant == "uniform"
    assert len(sample.frames) == 10
    assert sample.frames[0].image_path.is_file()
    assert "pose" in sample.frames[0].groups


def test_discover_missing_root(tmp_path: Path) -> None:
    config = DatasetConfig(dataset_root=tmp_path / "missing")
    try:
        discover_samples(config)
    except FileNotFoundError as exc:
        assert "dataset_root" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("se esperaba FileNotFoundError")


def test_generated_splits_are_disjoint(dataset_config: DatasetConfig) -> None:
    result = discover_samples(dataset_config)
    document = assign_splits(result.samples, dataset_config)
    ids = [item.sample_id for item in document.samples]
    assert len(ids) == len(set(ids))
    assert document.source == "generated"
    assert document.counts["train"] >= 1
    assert all(item.split in {"train", "val", "test"} for item in document.samples)


def test_metadata_split_is_respected(tmp_path: Path) -> None:
    root = create_synthetic_dataset(tmp_path / "data", samples_per_class=2, split="train")
    config = DatasetConfig(dataset_root=root)
    result = discover_samples(config)
    document = assign_splits(result.samples, config)
    assert document.source == "metadata"
    assert all(item.split == "train" for item in document.samples)


def test_save_split_roundtrip(dataset_config: DatasetConfig, tmp_path: Path) -> None:
    result = discover_samples(dataset_config)
    document = assign_splits(result.samples, dataset_config)
    path = tmp_path / "nested" / "split.json"
    save_split(path, document)
    assert path.is_file()
    assert "schema_version" in path.read_text(encoding="utf-8")


def test_class_labels_sorted(dataset_config: DatasetConfig) -> None:
    result = discover_samples(dataset_config)
    labels = class_labels(result.samples)
    assert labels == sorted(labels)
    assert "comprar_comida" in labels


def test_load_sample_from_directory(synthetic_dataset: Path) -> None:
    sample_dir = next((synthetic_dataset / "lexical_level").rglob("vb_*"))
    sample = load_sample(sample_dir, dataset_root=synthetic_dataset)
    assert sample.sample_id.startswith("vb_")
    assert len(sample.frames) == 10


def test_load_sample_from_keypoints(synthetic_dataset: Path) -> None:
    keypoints = next((synthetic_dataset / "lexical_level").rglob("keypoints.json"))
    sample = load_sample(keypoints, dataset_root=synthetic_dataset)
    assert sample.keypoints_path == keypoints


def test_load_sample_missing(synthetic_dataset: Path) -> None:
    try:
        load_sample(synthetic_dataset / "no_existe")
    except FileNotFoundError:
        pass
    else:  # pragma: no cover
        raise AssertionError("se esperaba FileNotFoundError")
