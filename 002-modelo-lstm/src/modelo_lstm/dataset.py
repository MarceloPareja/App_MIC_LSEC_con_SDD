"""Descubrimiento del dataset 004, entidades y splits sin fuga."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import DatasetConfig

GROUPS = ("pose", "face", "left_hand", "right_hand")
VALID_SPLITS = ("train", "val", "test")
SplitName = Literal["train", "val", "test"]


class Keypoint3D(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int = 0
    name: str = ""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    visibility: float = 1.0
    out_of_frame: bool = False


class FrameRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    frame_index: int = Field(ge=0)
    timestamp_ms: float = Field(default=0.0, ge=0.0)
    image_path: Path
    groups: dict[str, list[Keypoint3D]] = Field(default_factory=dict)


class SampleRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str
    subset: str
    class_label: str
    class_slug: str
    variant: str
    split: SplitName | None = None
    frames: list[FrameRecord] = Field(default_factory=list)
    keypoints_path: Path
    frames_dir: Path
    status: str = "ok"
    context_id: str | None = None


class DiscoveryError(BaseModel):
    path: str
    reason: str


class DiscoveryResult(BaseModel):
    dataset_root: str
    samples: list[SampleRecord] = Field(default_factory=list)
    errors: list[DiscoveryError] = Field(default_factory=list)


class SplitSample(BaseModel):
    sample_id: str
    class_label: str
    split: SplitName


class SplitDocument(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    seed: int
    source: Literal["metadata", "generated"]
    ratios: dict[str, float]
    samples: list[SplitSample]
    counts: dict[str, object]
    created_at: str


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _load_contexts(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("contexts debe ser un objeto JSON sample_id -> context_id")
    return {str(k): str(v) for k, v in payload.items()}


def _resolve_image(dataset_root: Path, variant_dir: Path, frame: dict, index: int) -> Path:
    image = frame.get("image")
    if image:
        candidate = Path(str(image))
        return candidate if candidate.is_absolute() else dataset_root / candidate
    frame_index = int(frame.get("frame_index", index))
    return variant_dir / "frames" / f"frm_{frame_index:06d}.jpg"


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} no contiene un objeto JSON")
    return payload


def discover_samples(config: DatasetConfig) -> DiscoveryResult:
    """Recorre ``dataset_out/<subset>/<class>/<sample>/<variant>`` y valida lo mínimo."""

    root = Path(config.dataset_root).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"No existe dataset_root: {root}")
    contexts = _load_contexts(config.contexts_path)

    samples: list[SampleRecord] = []
    errors: list[DiscoveryError] = []

    for subset in config.subsets:
        subset_root = root / subset
        if not subset_root.is_dir():
            errors.append(DiscoveryError(path=str(subset_root), reason="subset_not_found"))
            continue
        for class_dir in sorted(p for p in subset_root.iterdir() if p.is_dir()):
            for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
                variant_dir = sample_dir / config.variant
                keypoints_path = variant_dir / "keypoints.json"
                if not keypoints_path.is_file():
                    keypoints_path = sample_dir / "keypoints.json"
                if not keypoints_path.is_file():
                    errors.append(DiscoveryError(path=str(sample_dir), reason="keypoints_not_found"))
                    continue
                try:
                    document = _read_json(keypoints_path)
                except (OSError, ValueError) as exc:
                    errors.append(DiscoveryError(path=str(keypoints_path), reason=str(exc)))
                    continue

                metadata: dict = {}
                metadata_path = variant_dir / "metadata.json"
                if not metadata_path.is_file():
                    metadata_path = sample_dir / "metadata.json"
                if metadata_path.is_file():
                    try:
                        metadata = _read_json(metadata_path)
                    except (OSError, ValueError) as exc:
                        errors.append(DiscoveryError(path=str(metadata_path), reason=str(exc)))

                status = str(metadata.get("status", "ok"))
                if status == "failed":
                    errors.append(DiscoveryError(path=str(sample_dir), reason="status_failed"))
                    continue

                class_label = str(
                    document.get("class_label")
                    or metadata.get("class_label")
                    or class_dir.name
                ).strip()
                if not class_label:
                    errors.append(DiscoveryError(path=str(sample_dir), reason="unlabeled"))
                    continue

                frames: list[FrameRecord] = []
                for index, frame in enumerate(document.get("frames", [])):
                    if not isinstance(frame, dict):
                        errors.append(DiscoveryError(path=str(keypoints_path), reason="frame_invalid"))
                        continue
                    groups_in = frame.get("groups", {})
                    groups = {
                        group: [
                            Keypoint3D.model_validate(point)
                            for point in groups_in.get(group, [])
                        ]
                        for group in GROUPS
                    }
                    frames.append(
                        FrameRecord(
                            frame_index=int(frame.get("frame_index", index)),
                            timestamp_ms=float(frame.get("timestamp_ms", 0.0)),
                            image_path=_resolve_image(root, variant_dir, frame, index),
                            groups=groups,
                        )
                    )
                if not frames:
                    errors.append(DiscoveryError(path=str(keypoints_path), reason="no_frames"))
                    continue

                sample_id = str(
                    document.get("sample_id") or metadata.get("sample_id") or sample_dir.name
                )
                metadata_split = metadata.get("split")
                split_value = metadata_split if metadata_split in VALID_SPLITS else None
                samples.append(
                    SampleRecord(
                        sample_id=sample_id,
                        subset=str(document.get("subset") or subset),
                        class_label=class_label,
                        class_slug=class_dir.name,
                        variant=config.variant,
                        split=split_value,
                        frames=frames,
                        keypoints_path=keypoints_path,
                        frames_dir=frames[0].image_path.parent,
                        status=status,
                        context_id=contexts.get(sample_id),
                    )
                )

    return DiscoveryResult(dataset_root=str(root), samples=samples, errors=errors)


def class_labels(samples: list[SampleRecord]) -> list[str]:
    return sorted({sample.class_label for sample in samples})


def _allocate(count: int, ratios: dict[str, float]) -> tuple[int, int, int]:
    if count <= 0:
        return (0, 0, 0)
    if count == 1:
        return (1, 0, 0)
    if count == 2:
        return (1, 0, 1)
    n_test = max(1, int(round(count * ratios["test"])))
    n_val = max(1, int(round(count * ratios["val"])))
    n_train = count - n_test - n_val
    while n_train < 1 and n_test > 1:
        n_test -= 1
        n_train += 1
    while n_train < 1 and n_val > 1:
        n_val -= 1
        n_train += 1
    if n_train < 1:
        n_train, n_val, n_test = 1, 0, count - 1
    return (n_train, n_val, n_test)


def assign_splits(samples: list[SampleRecord], config: DatasetConfig) -> SplitDocument:
    """Asigna splits respetando ``metadata.split`` o generando 70/15/15 agrupado."""

    has_metadata = all(sample.split in VALID_SPLITS for sample in samples)
    source: Literal["metadata", "generated"] = "metadata" if has_metadata else "generated"
    mapping: dict[str, SplitName] = {}

    if has_metadata:
        mapping = {sample.sample_id: sample.split for sample in samples}  # type: ignore[misc]
    else:
        by_class: dict[str, list[str]] = defaultdict(list)
        for sample in samples:
            by_class[sample.class_label].append(sample.sample_id)
        for label, ids in by_class.items():
            ordered = sorted(ids)
            random.Random(f"{config.seed}:{label}").shuffle(ordered)
            n_train, n_val, n_test = _allocate(len(ordered), config.split_ratios)
            for sample_id in ordered[:n_train]:
                mapping[sample_id] = "train"
            for sample_id in ordered[n_train : n_train + n_val]:
                mapping[sample_id] = "val"
            for sample_id in ordered[n_train + n_val : n_train + n_val + n_test]:
                mapping[sample_id] = "test"

    for sample in samples:
        sample.split = mapping[sample.sample_id]

    split_samples = [
        SplitSample(
            sample_id=sample.sample_id,
            class_label=sample.class_label,
            split=sample.split,  # type: ignore[arg-type]
        )
        for sample in samples
    ]
    counts: dict[str, object] = {
        "train": sum(1 for s in split_samples if s.split == "train"),
        "val": sum(1 for s in split_samples if s.split == "val"),
        "test": sum(1 for s in split_samples if s.split == "test"),
        "by_class": {},
    }
    by_class: dict[str, dict[str, int]] = {}
    for item in split_samples:
        bucket = by_class.setdefault(item.class_label, {"train": 0, "val": 0, "test": 0})
        bucket[item.split] += 1
    counts["by_class"] = by_class

    assert len({item.sample_id for item in split_samples}) == len(split_samples), (
        "sample_id duplicado en split"
    )
    return SplitDocument(
        seed=config.seed,
        source=source,
        ratios=config.split_ratios,
        samples=split_samples,
        counts=counts,
        created_at=_now_iso(),
    )


def save_split(path: Path, document: SplitDocument) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(document.model_dump_json(indent=2), encoding="utf-8")
    temporary.replace(path)


def load_sample(
    sample_path: Path | str,
    variant: str = "uniform",
    dataset_root: Path | None = None,
) -> SampleRecord:
    """Carga una muestra individual para ``predict``."""

    path = Path(sample_path)
    if path.is_file():
        keypoints_path = path
        sample_dir = path.parent.parent
        variant_dir = path.parent
    else:
        sample_dir = path
        variant_dir = path / variant
        keypoints_path = variant_dir / "keypoints.json"
        if not keypoints_path.is_file():
            keypoints_path = sample_dir / "keypoints.json"

    if not keypoints_path.is_file():
        raise FileNotFoundError(f"No se encontró keypoints.json en {sample_path}")

    document = _read_json(keypoints_path)
    metadata: dict = {}
    metadata_path = variant_dir / "metadata.json"
    if not metadata_path.is_file():
        metadata_path = sample_dir / "metadata.json"
    if metadata_path.is_file():
        metadata = _read_json(metadata_path)

    if dataset_root is None:
        dataset_root = sample_dir.parents[3] if len(sample_dir.parents) >= 4 else sample_dir.parent

    class_label = str(
        document.get("class_label") or metadata.get("class_label") or sample_dir.parent.name
    )
    frames: list[FrameRecord] = []
    for index, frame in enumerate(document.get("frames", [])):
        if not isinstance(frame, dict):
            continue
        groups_in = frame.get("groups", {})
        frames.append(
            FrameRecord(
                frame_index=int(frame.get("frame_index", index)),
                timestamp_ms=float(frame.get("timestamp_ms", 0.0)),
                image_path=_resolve_image(Path(dataset_root), variant_dir, frame, index),
                groups={
                    group: [
                        Keypoint3D.model_validate(point)
                        for point in groups_in.get(group, [])
                    ]
                    for group in GROUPS
                },
            )
        )
    if not frames:
        raise ValueError(f"La muestra {sample_path} no tiene frames")

    return SampleRecord(
        sample_id=str(document.get("sample_id") or metadata.get("sample_id") or sample_dir.name),
        subset=str(document.get("subset") or sample_dir.parents[1].name),
        class_label=class_label,
        class_slug=sample_dir.parent.name,
        variant=variant,
        frames=frames,
        keypoints_path=keypoints_path,
        frames_dir=frames[0].image_path.parent,
        status=str(metadata.get("status", "ok")),
    )
