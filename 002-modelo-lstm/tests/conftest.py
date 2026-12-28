"""Fixtures compartidas: dataset sintético mínimo para las pruebas."""

from __future__ import annotations

import os

# Debe fijarse antes de que cualquier prueba importe TensorFlow (ver
# modelo_lstm/__init__.py para el motivo).
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from modelo_lstm.config import DatasetConfig

CLASSES = {
    "lexical_level": ["comprar_comida", "pedir_ayuda"],
    "fruits_subset": ["manzana_roja"],
}


def _write_image(path: Path, value: int, size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((size[1], size[0]), value, dtype=np.uint8)
    cv2.imwrite(str(path), image)


def create_synthetic_dataset(
    root: Path,
    samples_per_class: int = 2,
    frames: int = 10,
    split: str | None = None,
) -> Path:
    """Crea ``root/<subset>/<clase>/<sample>/uniform`` con keypoints e imágenes."""

    counter = 0
    for subset, labels in CLASSES.items():
        for label_index, label in enumerate(labels):
            for sample_index in range(samples_per_class):
                counter += 1
                sample_id = f"vb_{counter:06d}"
                sample_dir = root / subset / label / sample_id
                variant_dir = sample_dir / "uniform"
                frames_dir = variant_dir / "frames"
                variant_dir.mkdir(parents=True, exist_ok=True)

                frame_docs = []
                for frame_index in range(frames):
                    image_path = frames_dir / f"frm_{frame_index:06d}.jpg"
                    _write_image(image_path, value=(label_index * 40 + frame_index) % 255)
                    frame_docs.append(
                        {
                            "frame_index": frame_index,
                            "timestamp_ms": frame_index * 33.3,
                            "image": image_path.relative_to(root).as_posix(),
                            "groups": {
                                "pose": [
                                    {
                                        "id": 0,
                                        "name": "nose",
                                        "x": 0.5,
                                        "y": 0.5,
                                        "z": 0.0,
                                        "visibility": 0.9,
                                        "out_of_frame": False,
                                    }
                                ],
                                "left_hand": [
                                    {
                                        "id": 0,
                                        "name": "wrist",
                                        "x": 0.3,
                                        "y": 0.4,
                                        "z": 0.0,
                                        "visibility": 0.8,
                                        "out_of_frame": False,
                                    }
                                ],
                                "right_hand": [],
                            },
                        }
                    )

                keypoints = {
                    "schema_version": "1.0",
                    "sample_id": sample_id,
                    "subset": subset,
                    "class_label": label,
                    "frames": frame_docs,
                }
                (variant_dir / "keypoints.json").write_text(
                    json.dumps(keypoints, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                metadata = {"sample_id": sample_id, "status": "ok", "class_label": label}
                if split is not None:
                    metadata["split"] = split
                (variant_dir / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
                )
    return root


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> Path:
    return create_synthetic_dataset(tmp_path / "dataset_out")


@pytest.fixture
def dataset_config(synthetic_dataset: Path) -> DatasetConfig:
    return DatasetConfig(
        dataset_root=synthetic_dataset,
        image_size=(64, 64),
        max_frames=10,
        seed=42,
    )
