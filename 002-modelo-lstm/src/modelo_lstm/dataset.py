"""Descubrimiento del dataset 004, entidades y splits sin fuga."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import ALL_VARIANTS_TOKENS, DatasetConfig

GROUPS = ("pose", "face", "left_hand", "right_hand")
PUNTOS_POSE_LSEC: frozenset[str] = frozenset(
    {
        "nose",
        "left_eye_inner",
        "left_eye",
        "left_eye_outer",
        "right_eye_inner",
        "right_eye",
        "right_eye_outer",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
    }
)
PUNTOS_FACE_LSEC: frozenset[str] = frozenset(
    {
        "face_46",
        "face_105",
        "face_55",
        "face_276",
        "face_334",
        "face_285",
        "face_61",
        "face_291",
        "face_78",
        "face_80",
        "face_81",
        "face_82",
        "face_13",
        "face_312",
        "face_311",
        "face_310",
        "face_308",
        "face_324",
        "face_318",
        "face_402",
        "face_317",
        "face_14",
        "face_87",
        "face_178",
        "face_88",
        "face_95",
    }
)
PUNTOS_LEFT_HAND_LSEC: frozenset[str] = frozenset(
    {*(f"left_hand_{i}" for i in range(21)), "wrist"}
)
PUNTOS_RIGHT_HAND_LSEC: frozenset[str] = frozenset(
    {*(f"right_hand_{i}" for i in range(21)), "wrist"}
)
_PERMITIDOS_POR_GRUPO: dict[str, frozenset[str]] = {
    "pose": PUNTOS_POSE_LSEC,
    "face": PUNTOS_FACE_LSEC,
    "left_hand": PUNTOS_LEFT_HAND_LSEC,
    "right_hand": PUNTOS_RIGHT_HAND_LSEC,
}


def _parsear_grupos(groups_in: dict) -> dict[str, list[Keypoint3D]]:
    """Extrae únicamente los 83 puntos LSEC definidos en clasificacion.json y holistic_lsec.json."""

    resultado: dict[str, list[Keypoint3D]] = {}
    for group in GROUPS:
        permitidos = _PERMITIDOS_POR_GRUPO[group]
        puntos_brutos = groups_in.get(group, [])
        resultado[group] = [
            Keypoint3D.model_validate(point)
            for point in puntos_brutos
            if not point.get("name") or str(point.get("name")) in permitidos
        ]
    return resultado
VALID_SPLITS = ("train", "val", "test")
SplitName = Literal["train", "val", "test"]
SPLIT_ALIASES: dict[str, SplitName] = {
    "train": "train",
    "entrenamiento": "train",
    "val": "val",
    "validacion": "val",
    "validation": "val",
    "test": "test",
    "prueba": "test",
}


def _normalize_split(value: object) -> SplitName | None:
    if not isinstance(value, str):
        return None
    return SPLIT_ALIASES.get(value.strip().lower())


class Keypoint3D(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int = 0
    name: str = ""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    visibility: float = 1.0
    presence: float | None = None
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
    source_sample_id: str | None = None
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


class ClaseExcluida(BaseModel):
    class_label: str
    videos_originales: int = Field(ge=0)
    motivo: str


class AsignacionPliegue(BaseModel):
    pliegue: int = Field(ge=0)
    entrenamiento: list[str]
    validacion: list[str]
    videos_entrenamiento: list[str]
    videos_validacion: list[str]
    clases_presentes_val: list[str]
    clases_ausentes_val: list[str]


class DocumentoPliegues(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    k_folds: int = Field(ge=3, le=4)
    seed: int = Field(ge=0)
    min_videos_por_clase: int = Field(ge=2)
    clases_activas: list[str]
    clases_excluidas: list[ClaseExcluida]
    pliegues: list[AsignacionPliegue]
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
        if candidate.is_absolute():
            return candidate
        resolved = dataset_root / candidate
        if resolved.is_file():
            return resolved
        local_candidate = variant_dir / candidate
        if local_candidate.is_file():
            return local_candidate
        by_name = variant_dir / "frames" / candidate.name
        if by_name.is_file():
            return by_name
        return resolved
    frame_index = int(frame.get("frame_index", index))
    return variant_dir / "frames" / f"frm_{frame_index:06d}.jpg"


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} no contiene un objeto JSON")
    return payload


def _discover_split_roots(root: Path) -> list[tuple[SplitName | None, Path]]:
    split_roots: list[tuple[SplitName | None, Path]] = []
    for child in sorted(p for p in root.iterdir() if p.is_dir()):
        normalized = _normalize_split(child.name)
        if normalized is not None:
            split_roots.append((normalized, child))
    return split_roots if split_roots else [(None, root)]


def _discover_sample_variants(
    sample_dir: Path, selected_variants: list[str] | None
) -> list[tuple[str, Path, Path]]:
    entries: list[tuple[str, Path, Path]] = []
    if selected_variants is None:
        for child in sorted(p for p in sample_dir.iterdir() if p.is_dir()):
            keypoints_path = child / "keypoints.json"
            if keypoints_path.is_file():
                entries.append((child.name, child, keypoints_path))
        if not entries and (sample_dir / "keypoints.json").is_file():
            entries.append(("default", sample_dir, sample_dir / "keypoints.json"))
        return entries

    for variant_name in selected_variants:
        variant_dir = sample_dir / variant_name
        keypoints_path = variant_dir / "keypoints.json"
        if keypoints_path.is_file():
            entries.append((variant_name, variant_dir, keypoints_path))
        elif len(selected_variants) == 1 and (sample_dir / "keypoints.json").is_file():
            entries.append((variant_name, sample_dir, sample_dir / "keypoints.json"))
    return entries


def _discover_from_index_csv(
    root: Path,
    index_path: Path,
    config: DatasetConfig,
    contexts: dict[str, str],
    selected_variants: list[str] | None,
) -> tuple[list[SampleRecord], list[DiscoveryError]]:
    samples: list[SampleRecord] = []
    errors: list[DiscoveryError] = []
    allowed_subsets = set(config.subsets)
    allowed_variants = set(selected_variants) if selected_variants is not None else None

    with index_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        subset = str(row.get("subset") or "").strip()
        if subset not in allowed_subsets:
            continue
        variant_row = str(row.get("variant") or "").strip()
        if allowed_variants is not None and variant_row and variant_row not in allowed_variants:
            continue

        kp_rel = str(row.get("keypoints_path") or "").strip()
        meta_rel = str(row.get("metadata_path") or "").strip()
        keypoints_path = (root / kp_rel) if kp_rel else None
        variant_dir = keypoints_path.parent if keypoints_path is not None else root

        status_row = str(row.get("status") or "ok").strip().lower()
        if status_row == "failed":
            errors.append(DiscoveryError(path=str(variant_dir), reason="status_failed"))
            continue

        if keypoints_path is None or not keypoints_path.is_file():
            errors.append(
                DiscoveryError(path=str(keypoints_path or root), reason="keypoints_not_found")
            )
            continue

        try:
            document = _read_json(keypoints_path)
        except (OSError, ValueError) as exc:
            errors.append(DiscoveryError(path=str(keypoints_path), reason=str(exc)))
            continue

        metadata: dict = {}
        metadata_path = (root / meta_rel) if meta_rel else (variant_dir / "metadata.json")
        if metadata_path.is_file():
            try:
                metadata = _read_json(metadata_path)
            except (OSError, ValueError) as exc:
                errors.append(DiscoveryError(path=str(metadata_path), reason=str(exc)))

        status = str(metadata.get("status") or status_row or "ok")
        if status == "failed":
            errors.append(DiscoveryError(path=str(variant_dir), reason="status_failed"))
            continue

        class_label = str(
            document.get("class_label")
            or metadata.get("class_label")
            or row.get("class_label")
            or ""
        ).strip()
        if not class_label:
            errors.append(DiscoveryError(path=str(variant_dir), reason="unlabeled"))
            continue

        frames: list[FrameRecord] = []
        for index, frame in enumerate(document.get("frames", [])):
            if not isinstance(frame, dict):
                errors.append(DiscoveryError(path=str(keypoints_path), reason="frame_invalid"))
                continue
            groups = _parsear_grupos(frame.get("groups", {}))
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

        base_sample_id = str(
            document.get("sample_id")
            or metadata.get("sample_id")
            or row.get("sample_id")
            or variant_dir.parent.name
        )
        actual_variant = str(
            document.get("variant")
            or metadata.get("variant")
            or variant_row
            or variant_dir.name
        )
        class_slug = variant_dir.parents[1].name if len(variant_dir.parents) >= 2 else class_label.lower()
        split_value = _normalize_split(metadata.get("split"))
        samples.append(
            SampleRecord(
                sample_id=base_sample_id,
                source_sample_id=base_sample_id,
                subset=str(document.get("subset") or subset),
                class_label=class_label,
                class_slug=class_slug,
                variant=actual_variant,
                split=split_value,
                frames=frames,
                keypoints_path=keypoints_path,
                frames_dir=frames[0].image_path.parent,
                status=status,
                context_id=contexts.get(base_sample_id),
            )
        )

    return samples, errors


def discover_samples(config: DatasetConfig) -> DiscoveryResult:
    """Recorre ``dataset_out`` (vía ``index.csv`` o carpetas) o ``dataset_augmented``."""

    root = Path(config.dataset_root).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"No existe dataset_root: {root}")
    contexts = _load_contexts(config.contexts_path)
    selected_variants = config.selected_variants()
    split_roots = _discover_split_roots(root)

    index_path = root / "index.csv"
    has_split_dirs = any(dir_split is not None for dir_split, _ in split_roots)
    if index_path.is_file() and not has_split_dirs:
        samples, errors = _discover_from_index_csv(
            root, index_path, config, contexts, selected_variants
        )
    else:
        samples = []
        errors = []
        for dir_split, split_root in split_roots:
            for subset in config.subsets:
                subset_root = split_root / subset
                if not subset_root.is_dir():
                    errors.append(DiscoveryError(path=str(subset_root), reason="subset_not_found"))
                    continue
                for class_dir in sorted(p for p in subset_root.iterdir() if p.is_dir()):
                    for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
                        variant_entries = _discover_sample_variants(sample_dir, selected_variants)
                        if not variant_entries:
                            errors.append(
                                DiscoveryError(path=str(sample_dir), reason="keypoints_not_found")
                            )
                            continue
                        multi_variant = len(variant_entries) > 1
                        for variant_name, variant_dir, keypoints_path in variant_entries:
                            try:
                                document = _read_json(keypoints_path)
                            except (OSError, ValueError) as exc:
                                errors.append(
                                    DiscoveryError(path=str(keypoints_path), reason=str(exc))
                                )
                                continue

                            metadata: dict = {}
                            metadata_path = variant_dir / "metadata.json"
                            if not metadata_path.is_file():
                                metadata_path = sample_dir / "metadata.json"
                            if metadata_path.is_file():
                                try:
                                    metadata = _read_json(metadata_path)
                                except (OSError, ValueError) as exc:
                                    errors.append(
                                        DiscoveryError(path=str(metadata_path), reason=str(exc))
                                    )

                            status = str(metadata.get("status", "ok"))
                            if status == "failed":
                                errors.append(
                                    DiscoveryError(path=str(variant_dir), reason="status_failed")
                                )
                                continue

                            class_label = str(
                                document.get("class_label")
                                or metadata.get("class_label")
                                or class_dir.name
                            ).strip()
                            if not class_label:
                                errors.append(
                                    DiscoveryError(path=str(variant_dir), reason="unlabeled")
                                )
                                continue

                            frames: list[FrameRecord] = []
                            for index, frame in enumerate(document.get("frames", [])):
                                if not isinstance(frame, dict):
                                    errors.append(
                                        DiscoveryError(
                                            path=str(keypoints_path), reason="frame_invalid"
                                        )
                                    )
                                    continue
                                groups = _parsear_grupos(frame.get("groups", {}))
                                frames.append(
                                    FrameRecord(
                                        frame_index=int(frame.get("frame_index", index)),
                                        timestamp_ms=float(frame.get("timestamp_ms", 0.0)),
                                        image_path=_resolve_image(root, variant_dir, frame, index),
                                        groups=groups,
                                    )
                                )
                            if not frames:
                                errors.append(
                                    DiscoveryError(path=str(keypoints_path), reason="no_frames")
                                )
                                continue

                            base_sample_id = str(
                                document.get("sample_id")
                                or metadata.get("sample_id")
                                or sample_dir.name
                            )
                            actual_variant = str(
                                document.get("variant")
                                or metadata.get("variant")
                                or variant_name
                            )
                            record_sample_id = (
                                f"{base_sample_id}__{actual_variant}"
                                if multi_variant
                                else base_sample_id
                            )
                            split_value = _normalize_split(metadata.get("split")) or dir_split
                            samples.append(
                                SampleRecord(
                                    sample_id=record_sample_id,
                                    source_sample_id=base_sample_id,
                                    subset=str(document.get("subset") or subset),
                                    class_label=class_label,
                                    class_slug=class_dir.name,
                                    variant=actual_variant,
                                    split=split_value,
                                    frames=frames,
                                    keypoints_path=keypoints_path,
                                    frames_dir=frames[0].image_path.parent,
                                    status=status,
                                    context_id=contexts.get(record_sample_id)
                                    or contexts.get(base_sample_id),
                                )
                            )

    # Desambiguar sample_id si coincidiera entre registros de distintas variantes/subsets.
    id_counts: dict[str, int] = defaultdict(int)
    for sample in samples:
        id_counts[sample.sample_id] += 1
    if any(count > 1 for count in id_counts.values()):
        for sample in samples:
            if id_counts[sample.sample_id] > 1:
                base_id = sample.source_sample_id or sample.sample_id
                sample.sample_id = f"{base_id}__{sample.variant}"
                if sample.context_id is None:
                    sample.context_id = contexts.get(sample.sample_id) or contexts.get(base_id)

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
        for sample in samples:
            sample.split = mapping[sample.sample_id]
    else:
        by_class: dict[str, set[str]] = defaultdict(set)
        for sample in samples:
            group_id = sample.source_sample_id or sample.sample_id
            by_class[sample.class_label].add(group_id)
        for label, group_ids in by_class.items():
            ordered = sorted(group_ids)
            random.Random(f"{config.seed}:{label}").shuffle(ordered)
            n_train, n_val, n_test = _allocate(len(ordered), config.split_ratios)
            for group_id in ordered[:n_train]:
                mapping[group_id] = "train"
            for group_id in ordered[n_train : n_train + n_val]:
                mapping[group_id] = "val"
            for group_id in ordered[n_train + n_val : n_train + n_val + n_test]:
                mapping[group_id] = "test"
        for sample in samples:
            group_id = sample.source_sample_id or sample.sample_id
            sample.split = mapping[group_id]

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


def construir_pliegues(
    samples: list[SampleRecord],
    config: DatasetConfig,
) -> DocumentoPliegues:
    """Construye k pliegues estratificados por clase y agrupados por video original."""

    videos_por_clase: dict[str, set[str]] = defaultdict(set)
    for sample in samples:
        vid = sample.source_sample_id or sample.sample_id
        videos_por_clase[sample.class_label].add(vid)

    clases_excluidas: list[ClaseExcluida] = []
    clases_activas: list[str] = []
    for label in sorted(videos_por_clase):
        n_videos = len(videos_por_clase[label])
        if n_videos < config.min_videos_por_clase:
            clases_excluidas.append(
                ClaseExcluida(
                    class_label=label,
                    videos_originales=n_videos,
                    motivo=f"menos_de_{config.min_videos_por_clase}_videos_originales",
                )
            )
        else:
            clases_activas.append(label)

    if len(clases_activas) < 2:
        raise ValueError(
            "Se requieren al menos 2 clases activas con el mínimo de videos originales "
            f"({config.min_videos_por_clase}) para construir {config.k_folds} pliegues"
        )

    activas_set = set(clases_activas)
    muestras_activas = [s for s in samples if s.class_label in activas_set]
    videos_unicos = sorted({s.source_sample_id or s.sample_id for s in muestras_activas})
    if len(videos_unicos) < config.k_folds:
        raise ValueError(
            f"No hay suficientes videos originales ({len(videos_unicos)}) para construir "
            f"{config.k_folds} pliegues"
        )

    # Asignación determinista estratificada por clase y agrupada por video original:
    # para cada clase se reparten sus videos en los pliegues con menor presencia de esa clase
    # y menor carga total acumulada, garantizando que clases con 2 videos nunca compartan pliegue.
    pliegue_de_video: dict[str, int] = {}
    carga_total = [0] * config.k_folds
    clases_ordenadas = sorted(
        clases_activas,
        key=lambda c: (-len(videos_por_clase[c]), c),
    )
    for label in clases_ordenadas:
        vids = sorted(videos_por_clase[label])
        random.Random(f"{config.seed}:{label}").shuffle(vids)
        carga_clase = [0] * config.k_folds
        for vid in vids:
            pliegue_destino = min(
                range(config.k_folds),
                key=lambda f: (carga_clase[f], carga_total[f], f),
            )
            pliegue_de_video[vid] = pliegue_destino
            carga_clase[pliegue_destino] += 1
            carga_total[pliegue_destino] += 1

    pliegues: list[AsignacionPliegue] = []
    for fold_idx in range(config.k_folds):
        entrenamiento: list[str] = []
        validacion: list[str] = []
        videos_ent: set[str] = set()
        videos_val: set[str] = set()
        clases_val: set[str] = set()
        for sample in muestras_activas:
            vid = sample.source_sample_id or sample.sample_id
            if pliegue_de_video[vid] == fold_idx:
                validacion.append(sample.sample_id)
                videos_val.add(vid)
                clases_val.add(sample.class_label)
            else:
                entrenamiento.append(sample.sample_id)
                videos_ent.add(vid)

        clases_presentes = sorted(clases_val)
        clases_ausentes = [c for c in clases_activas if c not in clases_val]
        pliegues.append(
            AsignacionPliegue(
                pliegue=fold_idx,
                entrenamiento=entrenamiento,
                validacion=validacion,
                videos_entrenamiento=sorted(videos_ent),
                videos_validacion=sorted(videos_val),
                clases_presentes_val=clases_presentes,
                clases_ausentes_val=clases_ausentes,
            )
        )

    return DocumentoPliegues(
        k_folds=config.k_folds,
        seed=config.seed,
        min_videos_por_clase=config.min_videos_por_clase,
        clases_activas=clases_activas,
        clases_excluidas=clases_excluidas,
        pliegues=pliegues,
        created_at=_now_iso(),
    )


def guardar_pliegues(path: Path, document: DocumentoPliegues) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(document.model_dump_json(indent=2), encoding="utf-8")
    temporary.replace(path)


def _infer_dataset_root(sample_dir: Path, document: dict) -> Path:
    frames = document.get("frames", [])
    if frames and isinstance(frames[0], dict) and frames[0].get("image"):
        rel = Path(str(frames[0]["image"]))
        if not rel.is_absolute():
            for parent in sample_dir.parents:
                if (parent / rel).is_file():
                    return parent
    return sample_dir.parents[3] if len(sample_dir.parents) >= 4 else sample_dir.parent


def load_sample(
    sample_path: Path | str,
    variant: str = "all",
    dataset_root: Path | None = None,
) -> SampleRecord:
    """Carga una muestra individual para ``predict``."""

    path = Path(sample_path)
    resolved_variant = variant
    if path.is_file():
        keypoints_path = path
        variant_dir = path.parent
        sample_dir = path.parent.parent
        resolved_variant = variant_dir.name
    elif str(variant).strip().lower() in ALL_VARIANTS_TOKENS:
        if (path / "keypoints.json").is_file():
            variant_dir = path
            sample_dir = path.parent
            keypoints_path = path / "keypoints.json"
            resolved_variant = path.name
        else:
            sample_dir = path
            keypoints_path = path / "keypoints.json"
            variant_dir = path
            preferred = ("original", "uniform")
            for candidate_name in preferred:
                candidate = path / candidate_name / "keypoints.json"
                if candidate.is_file():
                    variant_dir = candidate.parent
                    keypoints_path = candidate
                    resolved_variant = candidate_name
                    break
            else:
                if path.is_dir():
                    for child in sorted(p for p in path.iterdir() if p.is_dir()):
                        candidate = child / "keypoints.json"
                        if candidate.is_file():
                            variant_dir = child
                            keypoints_path = candidate
                            resolved_variant = child.name
                            break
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
        dataset_root = _infer_dataset_root(sample_dir, document)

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
                groups=_parsear_grupos(frame.get("groups", {})),
            )
        )
    if not frames:
        raise ValueError(f"La muestra {sample_path} no tiene frames")

    sample_id = str(document.get("sample_id") or metadata.get("sample_id") or sample_dir.name)
    actual_variant = str(
        document.get("variant") or metadata.get("variant") or resolved_variant
    )
    return SampleRecord(
        sample_id=sample_id,
        source_sample_id=sample_id,
        subset=str(document.get("subset") or sample_dir.parents[1].name),
        class_label=class_label,
        class_slug=sample_dir.parent.name,
        variant=actual_variant,
        split=_normalize_split(metadata.get("split")),
        frames=frames,
        keypoints_path=keypoints_path,
        frames_dir=frames[0].image_path.parent,
        status=str(metadata.get("status", "ok")),
    )
