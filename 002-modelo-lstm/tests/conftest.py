"""Fixtures compartidas: dataset sintético mínimo para las pruebas."""

from __future__ import annotations

import os

# Debe fijarse antes de que cualquier prueba importe TensorFlow (ver
# modelo_lstm/__init__.py para el motivo).
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import csv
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


def create_dataset_out_fixture(
    root: Path,
    *,
    class_counts: dict[tuple[str, str], int] | None = None,
    frames: int = 10,
    variants: tuple[str, ...] = ("motion",),
    include_failed: bool = True,
    include_partial: bool = True,
    write_index_csv: bool = True,
) -> Path:
    """Crea un ``dataset_out`` sintético realista con ``index.csv`` y clases desbalanceadas."""

    if class_counts is None:
        class_counts = {
            ("lexical_level", "clase_unica"): 1,
            ("lexical_level", "comprar_comida"): 2,
            ("lexical_level", "pedir_ayuda"): 3,
            ("fruits_subset", "manzana_roja"): 4,
        }

    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    counter = 0

    for label_index, ((subset, label), count) in enumerate(class_counts.items()):
        class_slug = label.lower().replace(" ", "_")
        for sample_index in range(count):
            counter += 1
            sample_id = f"vid_{counter:06d}"
            status = "partial" if (include_partial and sample_index % 2 == 1) else "ok"
            for variant in variants:
                variant_dir = root / subset / class_slug / sample_id / variant
                frames_dir = variant_dir / "frames"
                variant_dir.mkdir(parents=True, exist_ok=True)
                frame_docs = []
                for frame_index in range(frames):
                    image_path = frames_dir / f"frm_{frame_index:06d}.jpg"
                    _write_image(
                        image_path,
                        value=(30 + label_index * 35 + sample_index * 11 + frame_index * 3) % 240,
                    )
                    frame_docs.append(
                        {
                            "frame_index": frame_index,
                            "timestamp_ms": frame_index * 33.3,
                            "image": image_path.relative_to(root).as_posix(),
                            "groups": {
                                "pose": [
                                    {
                                        "id": 11,
                                        "name": "left_shoulder",
                                        "x": 0.4,
                                        "y": 0.45,
                                        "z": 0.0,
                                        "visibility": 0.95,
                                        "out_of_frame": False,
                                    },
                                    {
                                        "id": 12,
                                        "name": "right_shoulder",
                                        "x": 0.6,
                                        "y": 0.45,
                                        "z": 0.0,
                                        "visibility": 0.95,
                                        "out_of_frame": False,
                                    },
                                ],
                                "left_hand": [
                                    {
                                        "id": 0,
                                        "name": "wrist",
                                        "x": 0.35,
                                        "y": 0.55,
                                        "z": 0.0,
                                        "visibility": 0.9,
                                        "out_of_frame": False,
                                    }
                                ],
                                "right_hand": [
                                    {
                                        "id": 0,
                                        "name": "wrist",
                                        "x": 0.65,
                                        "y": 0.55,
                                        "z": 0.0,
                                        "visibility": 0.9,
                                        "out_of_frame": False,
                                    }
                                ],
                            },
                        }
                    )
                kp_path = variant_dir / "keypoints.json"
                meta_path = variant_dir / "metadata.json"
                kp_path.write_text(
                    json.dumps(
                        {
                            "schema_version": "1.0",
                            "sample_id": sample_id,
                            "subset": subset,
                            "class_label": label,
                            "variant": variant,
                            "frames": frame_docs,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                meta_path.write_text(
                    json.dumps(
                        {
                            "sample_id": sample_id,
                            "status": status,
                            "class_label": label,
                            "variant": variant,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                rows.append(
                    {
                        "sample_id": sample_id,
                        "subset": subset,
                        "class_label": label,
                        "variant": variant,
                        "status": status,
                        "frames_count": frames,
                        "keypoints_path": kp_path.relative_to(root).as_posix(),
                        "metadata_path": meta_path.relative_to(root).as_posix(),
                        "processed_video_path": "",
                        "error": "",
                    }
                )

    if include_failed:
        failed_dir = root / "lexical_level" / "comprar_comida" / "vid_failed" / variants[0]
        failed_dir.mkdir(parents=True, exist_ok=True)
        kp_failed = failed_dir / "keypoints.json"
        meta_failed = failed_dir / "metadata.json"
        kp_failed.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "sample_id": "vid_failed",
                    "subset": "lexical_level",
                    "class_label": "comprar_comida",
                    "variant": variants[0],
                    "frames": [],
                }
            ),
            encoding="utf-8",
        )
        meta_failed.write_text(
            json.dumps(
                {
                    "sample_id": "vid_failed",
                    "status": "failed",
                    "class_label": "comprar_comida",
                    "variant": variants[0],
                }
            ),
            encoding="utf-8",
        )
        rows.append(
            {
                "sample_id": "vid_failed",
                "subset": "lexical_level",
                "class_label": "comprar_comida",
                "variant": variants[0],
                "status": "failed",
                "frames_count": 0,
                "keypoints_path": kp_failed.relative_to(root).as_posix(),
                "metadata_path": meta_failed.relative_to(root).as_posix(),
                "processed_video_path": "",
                "error": "error_simulado",
            }
        )

    if write_index_csv:
        fieldnames = [
            "sample_id",
            "subset",
            "class_label",
            "variant",
            "status",
            "frames_count",
            "keypoints_path",
            "metadata_path",
            "processed_video_path",
            "error",
        ]
        with (root / "index.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return root


@pytest.fixture
def dataset_out_fixture(tmp_path: Path) -> Path:
    return create_dataset_out_fixture(tmp_path / "dataset_out")
