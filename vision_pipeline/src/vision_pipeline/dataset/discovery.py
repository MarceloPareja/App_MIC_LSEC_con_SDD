"""Inventario de videos: manifiesto léxico, ``LSecFruits_subset`` y ausentes."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2

from .config import DatasetConfig
from .manifests import discover_fruit_videos, read_lexical_manifest, slugify
from .models import DatasetInventory, MissingEntry, SampleRef

logger = logging.getLogger(__name__)


def probe_video(path: str | Path) -> dict[str, float] | None:
    """Devuelve ``{duration_ms, width, height, fps}`` o ``None`` si no es legible."""

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if width <= 0 or height <= 0 or frame_count <= 0:
            return None
        if not (1.0 <= fps <= 240.0):
            fps = 30.0
        duration_ms = frame_count / fps * 1000.0
        if duration_ms <= 0:
            return None
        return {
            "duration_ms": duration_ms,
            "width": width,
            "height": height,
            "fps": fps,
        }
    finally:
        capture.release()


def _package_root(manifest_path: Path) -> Path:
    parents = manifest_path.parents
    if len(parents) >= 3:
        return parents[2]
    return manifest_path.parent


def discover_inventory(
    config: DatasetConfig,
    *,
    dataset_root: str | Path | None = None,
) -> DatasetInventory:
    """Construye el inventario de muestras de los dos subconjuntos permitidos."""

    root = Path(dataset_root) if dataset_root is not None else config.dataset.root
    inventory = DatasetInventory()

    supported_extensions = {
        extension.lower() for extension in config.dataset.video_extensions
    }
    manifest_path = root / config.dataset.manifest_glob
    if manifest_path.is_file():
        inventory.manifest_found = manifest_path
        entries = read_lexical_manifest(manifest_path, _package_root(manifest_path))
        for entry in entries:
            if not entry.label.strip():
                inventory.missing.append(
                    MissingEntry(
                        sample_id=entry.sample_id,
                        video_path=entry.video_path,
                        subset="lexical_level",
                        reason="unlabeled",
                    )
                )
                continue
            if entry.status != "ok":
                inventory.missing.append(
                    MissingEntry(
                        sample_id=entry.sample_id,
                        video_path=entry.video_path,
                        subset="lexical_level",
                        reason="status_not_ok",
                    )
                )
                continue
            if not entry.video_path.is_file():
                inventory.missing.append(
                    MissingEntry(
                        sample_id=entry.sample_id,
                        video_path=entry.video_path,
                        subset="lexical_level",
                        reason="not_found",
                    )
                )
                continue
            if entry.video_path.suffix.lower() not in supported_extensions:
                inventory.missing.append(
                    MissingEntry(
                        sample_id=entry.sample_id,
                        video_path=entry.video_path,
                        subset="lexical_level",
                        reason="unsupported_format",
                    )
                )
                continue
            info = probe_video(entry.video_path)
            if info is None:
                inventory.missing.append(
                    MissingEntry(
                        sample_id=entry.sample_id,
                        video_path=entry.video_path,
                        subset="lexical_level",
                        reason="unreadable",
                    )
                )
                continue
            duration_ms = entry.duration_ms or info["duration_ms"] or 1.0
            inventory.lexical_level.append(
                SampleRef(
                    sample_id=entry.sample_id,
                    subset="lexical_level",
                    class_label=entry.label,
                    class_slug=slugify(entry.label),
                    video_path=entry.video_path,
                    label_source="manifest",
                    manifest=entry,
                    duration_ms=duration_ms,
                    split=entry.split,
                )
            )
    else:
        logger.warning("No se encontró el manifiesto léxico en %s", manifest_path)

    fruits_root = root / config.dataset.fruits_root
    fruit_videos, empty_folders = discover_fruit_videos(
        fruits_root, config.dataset.video_extensions
    )
    for video in fruit_videos:
        info = probe_video(video.video_path)
        if info is None:
            inventory.missing.append(
                MissingEntry(
                    sample_id=None,
                    video_path=video.video_path,
                    subset="fruits_subset",
                    reason="unreadable",
                )
            )
            continue
        slug = slugify(video.label)
        stem = slugify(video.video_path.stem)
        inventory.fruits_subset.append(
            SampleRef(
                sample_id=f"fruit_{slug}_{stem}",
                subset="fruits_subset",
                class_label=video.label,
                class_slug=slug,
                video_path=video.video_path,
                label_source="folder",
                duration_ms=info["duration_ms"],
                split=None,
            )
        )
    for folder in empty_folders:
        inventory.missing.append(
            MissingEntry(
                sample_id=None,
                video_path=folder,
                subset="fruits_subset",
                reason="not_found",
            )
        )
    return inventory
