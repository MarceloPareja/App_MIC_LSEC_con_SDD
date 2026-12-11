from __future__ import annotations

import csv
from pathlib import Path

from vision_pipeline.dataset.manifests import (
    discover_fruit_videos,
    read_lexical_manifest,
    slugify,
)


def test_slugify_handles_accents_and_case() -> None:
    assert slugify("CAÑA") == "cana"
    assert slugify("Tomate de árbol") == "tomate_de_arbol"
    assert slugify("  BADEA  ") == "badea"


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    fields = [
        "sample_id",
        "video_path",
        "label_raw",
        "label_clean",
        "status",
        "split",
        "duration_seconds",
        "video_sha256",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_read_lexical_manifest_normalizes_entries(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        [
            {
                "sample_id": "vb_000001",
                "video_path": "lexical_level/videos/vb_000001.mp4",
                "label_raw": "A",
                "label_clean": "a",
                "status": "ok",
                "split": "train",
                "duration_seconds": "4.0",
                "video_sha256": "a" * 64,
            },
            {
                "sample_id": "vb_000002",
                "video_path": "lexical_level/videos/vb_000002.mp4",
                "label_raw": "",
                "label_clean": "",
                "status": "missing",
                "split": "",
                "duration_seconds": "",
                "video_sha256": "",
            },
        ],
    )
    entries = read_lexical_manifest(manifest, tmp_path / "package")
    assert len(entries) == 2
    first = entries[0]
    assert first.sample_id == "vb_000001"
    assert first.label == "a"
    assert first.split == "train"
    assert first.duration_ms == 4000.0
    assert entries[1].label == ""
    assert entries[1].status == "missing"


def test_discover_fruit_videos_uses_folder_label(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    (root / "BADEA").mkdir(parents=True)
    (root / "BADEA" / "video1.mp4").write_bytes(b"x")
    (root / "CAÑA").mkdir()
    (root / "CAÑA" / "video2.MP4").write_bytes(b"x")
    (root / "VACIA").mkdir()

    videos, empty = discover_fruit_videos(root, [".mp4", ".MP4"])
    labels = sorted(video.label for video in videos)
    assert labels == ["BADEA", "CAÑA"]
    assert [folder.name for folder in empty] == ["VACIA"]
