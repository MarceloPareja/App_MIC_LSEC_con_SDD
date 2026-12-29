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


def _write_variant(
    root: Path,
    variant_dir: Path,
    *,
    sample_id: str,
    subset: str,
    class_label: str,
    variant: str,
    split: str | None = None,
) -> None:
    import json
    import cv2
    import numpy as np

    frames_dir = variant_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_docs = []
    for idx in range(10):
        image_path = frames_dir / f"frm_{idx:06d}.jpg"
        cv2.imwrite(str(image_path), np.full((64, 64), 100, dtype=np.uint8))
        frame_docs.append(
            {
                "frame_index": idx,
                "timestamp_ms": idx * 33.3,
                "image": image_path.relative_to(root).as_posix(),
                "groups": {"pose": [], "face": [], "left_hand": [], "right_hand": []},
            }
        )
    (variant_dir / "keypoints.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "sample_id": sample_id,
                "subset": subset,
                "class_label": class_label,
                "variant": variant,
                "frames": frame_docs,
            }
        ),
        encoding="utf-8",
    )
    metadata = {"sample_id": sample_id, "status": "ok", "class_label": class_label, "variant": variant}
    if split is not None:
        metadata["split"] = split
    (variant_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def test_discover_augmented_dataset_with_spanish_splits_and_variants(tmp_path: Path) -> None:
    root = tmp_path / "dataset_augmented"
    for variant in ("original", "espejado_horizontal", "rotacion_ligera"):
        _write_variant(
            root,
            root / "entrenamiento" / "fruits_subset" / "badea" / "badea_1" / variant,
            sample_id="badea_1",
            subset="fruits_subset",
            class_label="BADEA",
            variant=variant,
            split="entrenamiento",
        )
    _write_variant(
        root,
        root / "validacion" / "fruits_subset" / "badea" / "badea_2" / "original",
        sample_id="badea_2",
        subset="fruits_subset",
        class_label="BADEA",
        variant="original",
        split="validacion",
    )
    _write_variant(
        root,
        root / "prueba" / "fruits_subset" / "badea" / "badea_3" / "original",
        sample_id="badea_3",
        subset="fruits_subset",
        class_label="BADEA",
        variant="original",
        split="prueba",
    )

    config = DatasetConfig(dataset_root=root, variant="all", subsets=["fruits_subset"], image_size=(64, 64), max_frames=10)
    result = discover_samples(config)
    assert result.errors == []
    assert len(result.samples) == 5

    split_doc = assign_splits(result.samples, config)
    assert split_doc.source == "metadata"
    assert split_doc.counts["train"] == 3
    assert split_doc.counts["val"] == 1
    assert split_doc.counts["test"] == 1

    # load_sample debe resolver imágenes sin necesidad de pasar dataset_root
    loaded = load_sample(root / "entrenamiento" / "fruits_subset" / "badea" / "badea_1")
    assert loaded.variant == "original"
    assert loaded.frames[0].image_path.is_file()


def test_discover_flat_dataset_multiple_variants_grouped_without_leakage(tmp_path: Path) -> None:
    root = tmp_path / "dataset_out"
    for idx in range(3):
        sample_id = f"vb_{idx:03d}"
        for variant in ("motion", "quality"):
            _write_variant(
                root,
                root / "lexical_level" / "hola" / sample_id / variant,
                sample_id=sample_id,
                subset="lexical_level",
                class_label="hola",
                variant=variant,
            )

    config = DatasetConfig(
        dataset_root=root,
        variant="motion,quality",
        subsets=["lexical_level"],
        image_size=(64, 64),
        max_frames=10,
    )
    result = discover_samples(config)
    assert len(result.samples) == 6
    split_doc = assign_splits(result.samples, config)
    assert split_doc.source == "generated"
    # Todas las variantes de un mismo source_sample_id deben compartir el mismo split.
    by_source: dict[str, set[str]] = {}
    for sample in result.samples:
        by_source.setdefault(sample.source_sample_id or sample.sample_id, set()).add(
            str(sample.split)
        )
    assert all(len(splits) == 1 for splits in by_source.values())


def test_discover_dataset_out_via_index_csv(tmp_path: Path) -> None:
    from conftest import create_dataset_out_fixture

    root = create_dataset_out_fixture(
        tmp_path / "dataset_out",
        include_failed=True,
        include_partial=True,
        write_index_csv=True,
    )
    config = DatasetConfig(dataset_root=root, image_size=(64, 64), max_frames=10)
    result = discover_samples(config)
    # 1 + 2 + 3 + 4 = 10 muestras válidas (incluyendo partial), 1 failed omitida
    assert len(result.samples) == 10
    assert any(s.status == "partial" for s in result.samples)
    assert all(s.status != "failed" for s in result.samples)
    assert any(err.reason == "status_failed" for err in result.errors)


def test_discover_dataset_out_index_csv_multivariant_preserves_source_id(tmp_path: Path) -> None:
    from conftest import create_dataset_out_fixture

    root = create_dataset_out_fixture(
        tmp_path / "dataset_out",
        class_counts={("lexical_level", "hola"): 2, ("fruits_subset", "badea"): 2},
        variants=("motion", "uniform"),
        include_failed=False,
        write_index_csv=True,
    )
    config = DatasetConfig(dataset_root=root, variant="all", image_size=(64, 64), max_frames=10)
    result = discover_samples(config)
    assert len(result.samples) == 8
    fuentes = {s.source_sample_id for s in result.samples}
    assert len(fuentes) == 4
    assert len({s.sample_id for s in result.samples}) == 8


def test_discover_filtra_face_y_pose_fuera_de_lsec(tmp_path: Path) -> None:
    import json

    import cv2
    import numpy as np

    root = tmp_path / "dataset_out"
    variant_dir = root / "lexical_level" / "hola" / "vid_001" / "motion"
    frames_dir = variant_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    img_path = frames_dir / "frm_000000.jpg"
    cv2.imwrite(str(img_path), np.full((64, 64), 100, dtype=np.uint8))

    (variant_dir / "keypoints.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "sample_id": "vid_001",
                "subset": "lexical_level",
                "class_label": "hola",
                "variant": "motion",
                "frames": [
                    {
                        "frame_index": 0,
                        "timestamp_ms": 0.0,
                        "image": img_path.relative_to(root).as_posix(),
                        "groups": {
                            "pose": [
                                {"name": "nose", "x": 0.5, "y": 0.3, "visibility": 0.9},
                                {"name": "left_shoulder", "x": 0.4, "y": 0.5, "visibility": 0.9},
                                {"name": "left_ankle", "x": 0.4, "y": 0.95, "visibility": 0.9},
                            ],
                            "face": [
                                {"name": f"face_{i}", "x": 0.5, "y": 0.3, "visibility": 1.0}
                                for i in range(478)
                            ],
                            "left_hand": [
                                {"name": "left_hand_0", "x": 0.3, "y": 0.6, "visibility": 0.9}
                            ],
                            "right_hand": [],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (variant_dir / "metadata.json").write_text(
        json.dumps({"sample_id": "vid_001", "status": "ok", "class_label": "hola"}),
        encoding="utf-8",
    )

    config = DatasetConfig(
        dataset_root=root, subsets=["lexical_level"], image_size=(64, 64), max_frames=10
    )
    result = discover_samples(config)
    assert len(result.samples) == 1
    grupos = result.samples[0].frames[0].groups
    assert len(grupos["face"]) == 26
    assert "face_46" in {p.name for p in grupos["face"]}
    assert "face_0" not in {p.name for p in grupos["face"]}
    assert [p.name for p in grupos["pose"]] == ["nose", "left_shoulder"]
    assert len(grupos["left_hand"]) == 1
