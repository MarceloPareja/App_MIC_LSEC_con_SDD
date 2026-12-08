"""Lectura y normalización del manifiesto léxico y etiquetas por carpeta."""

from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

from .models import FruitVideo, ManifestEntry


def slugify(value: str) -> str:
    """Convierte una etiqueta en un ``class_slug`` estable ``[a-z0-9_-]``."""

    normalized = unicodedata.normalize("NFKD", value)
    ascii_only = "".join(char for char in normalized if not unicodedata.combining(char))
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_only.strip().lower())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug or "sin_etiqueta"


def read_lexical_manifest(
    manifest_path: str | Path,
    package_root: str | Path,
) -> list[ManifestEntry]:
    """Lee el manifiesto léxico y devuelve entradas normalizadas."""

    manifest_path = Path(manifest_path)
    package_root = Path(package_root)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No se encontró el manifiesto léxico en {manifest_path}")

    entries: list[ManifestEntry] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            sample_id = (row.get("sample_id") or "").strip()
            if not sample_id:
                continue
            video_rel = (row.get("video_path") or "").strip()
            if not video_rel:
                continue
            label_clean = (row.get("label_clean") or "").strip()
            label_raw = (row.get("label_raw") or "").strip() or None
            status = (row.get("status") or "ok").strip() or "ok"
            duration_raw = (row.get("duration_seconds") or "").strip()
            duration_ms = None
            if duration_raw:
                try:
                    duration_ms = float(duration_raw) * 1000.0
                except ValueError:
                    duration_ms = None
            entries.append(
                ManifestEntry(
                    sample_id=sample_id,
                    package_root=package_root,
                    video_path=package_root / video_rel,
                    label=label_clean,
                    label_raw=label_raw,
                    split=(row.get("split") or "").strip() or None,
                    status=status,
                    video_sha256=(row.get("video_sha256") or "").strip() or None,
                    duration_ms=duration_ms,
                    manifest_path=manifest_path.resolve(),
                )
            )
    return entries


def discover_fruit_videos(
    fruits_root: str | Path,
    extensions: list[str],
) -> tuple[list[FruitVideo], list[Path]]:
    """Recorre ``LSecFruits_subset`` y deriva la etiqueta del nombre de carpeta.

    Devuelve los videos válidos y las carpetas sin videos legibles.
    """

    fruits_root = Path(fruits_root)
    videos: list[FruitVideo] = []
    empty_folders: list[Path] = []
    if not fruits_root.is_dir():
        return videos, empty_folders

    normalized_ext = {ext.lower() for ext in extensions}
    folders = sorted(path for path in fruits_root.iterdir() if path.is_dir())
    for folder in folders:
        folder_videos = [
            path
            for path in sorted(folder.iterdir())
            if path.is_file() and path.suffix.lower() in normalized_ext
        ]
        if not folder_videos:
            empty_folders.append(folder)
            continue
        for video_path in folder_videos:
            videos.append(
                FruitVideo(
                    video_path=video_path,
                    folder_label=folder.name,
                    label=folder.name,
                )
            )
    return videos, empty_folders
