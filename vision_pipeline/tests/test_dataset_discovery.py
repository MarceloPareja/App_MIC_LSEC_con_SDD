from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from vision_pipeline.dataset.config import DatasetConfig
from vision_pipeline.dataset.discovery import discover_inventory


def _make_video(path: Path, frames: int = 5, size: int = 16) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (size, size)
    )
    for _ in range(frames):
        writer.write(np.zeros((size, size, 3), dtype=np.uint8))
    writer.release()


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["sample_id", "video_path", "label_clean", "status", "duration_seconds"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_discovery_finds_lexical_and_fruits_and_missing(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    package = root / "lsec_lexical_level_1.0.0"
    _make_video(package / "lexical_level" / "videos" / "vb_000001.mp4")
    manifest = package / "lexical_level" / "manifests" / "lexical_level_manifest.csv"
    _write_manifest(
        manifest,
        [
            {
                "sample_id": "vb_000001",
                "video_path": "lexical_level/videos/vb_000001.mp4",
                "label_clean": "A",
                "status": "ok",
                "duration_seconds": "0.5",
            },
            {
                "sample_id": "vb_000002",
                "video_path": "lexical_level/videos/vb_000002.mp4",
                "label_clean": "B",
                "status": "ok",
                "duration_seconds": "0.5",
            },
            {
                "sample_id": "vb_000003",
                "video_path": "lexical_level/videos/vb_000003.mp4",
                "label_clean": "C",
                "status": "missing",
                "duration_seconds": "",
            },
            {
                "sample_id": "vb_000004",
                "video_path": "lexical_level/videos/vb_000004.mp4",
                "label_clean": "",
                "status": "ok",
                "duration_seconds": "0.5",
            },
        ],
    )
    _make_video(root / "LSecFruits_subset" / "raw" / "BADEA" / "b1.mp4")

    config = DatasetConfig.model_validate(
        {
            "dataset": {
                "root": str(root),
                "manifest_glob": (
                    "lsec_lexical_level_1.0.0/lexical_level/manifests/"
                    "lexical_level_manifest.csv"
                ),
                "fruits_root": "LSecFruits_subset/raw",
            },
            "filters": [],
        }
    )
    inventory = discover_inventory(config, dataset_root=root)
    assert [sample.sample_id for sample in inventory.lexical_level] == ["vb_000001"]
    assert inventory.lexical_level[0].class_slug == "a"
    assert [sample.class_slug for sample in inventory.fruits_subset] == ["badea"]
    reasons = sorted(entry.reason for entry in inventory.missing)
    assert "not_found" in reasons
    assert "status_not_ok" in reasons
    assert "unlabeled" in reasons
    assert inventory.manifest_found == manifest


def test_discovery_rejects_unsupported_manifest_extension(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    package = root / "lsec_lexical_level_1.0.0"
    video = package / "lexical_level" / "videos" / "vb_000001.avi"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"no es un mp4")
    manifest = package / "lexical_level" / "manifests" / "lexical_level_manifest.csv"
    _write_manifest(
        manifest,
        [
            {
                "sample_id": "vb_000001",
                "video_path": "lexical_level/videos/vb_000001.avi",
                "label_clean": "A",
                "status": "ok",
                "duration_seconds": "0.5",
            }
        ],
    )
    config = DatasetConfig.model_validate(
        {
            "dataset": {
                "root": str(root),
                "manifest_glob": (
                    "lsec_lexical_level_1.0.0/lexical_level/manifests/"
                    "lexical_level_manifest.csv"
                ),
                "fruits_root": "LSecFruits_subset/raw",
            },
            "filters": [],
        }
    )
    inventory = discover_inventory(config, dataset_root=root)
    assert inventory.lexical_level == []
    assert [entry.reason for entry in inventory.missing] == ["unsupported_format"]
