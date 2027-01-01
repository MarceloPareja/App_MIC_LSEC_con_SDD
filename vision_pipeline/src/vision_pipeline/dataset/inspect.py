"""Validación de un dataset generado contra los contratos JSON."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import VARIANT_CRITERIA
from .export import video_is_readable
from .models import COVERAGE_THRESHOLD

MIN_KEYFRAMES = 10
MAX_KEYFRAMES = 15


@dataclass(slots=True)
class InspectionResult:
    root: Path
    checked_variants: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _load_schema(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _relative_file(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    return root / value


def _check_threshold(metrics: dict, path: Path, result: InspectionResult) -> None:
    """Valida que el umbral SC-002 quede declarado y sea el 90 %."""

    threshold = metrics.get("coverage_threshold")
    if threshold is None:
        result.errors.append(f"{path}: metrics.coverage_threshold no está declarado")
    elif abs(float(threshold) - COVERAGE_THRESHOLD) > 1e-9:
        result.errors.append(
            f"{path}: coverage_threshold {threshold} no coincide con "
            f"{COVERAGE_THRESHOLD:.2f} (SC-002)"
        )


def inspect_dataset(root: str | Path, schema_dir: str | Path | None = None) -> InspectionResult:
    root = Path(root)
    result = InspectionResult(root=root)
    if not root.is_dir():
        result.errors.append(f"No existe el directorio de dataset: {root}")
        return result

    legacy_schema_dir = (
        Path(schema_dir)
        if schema_dir is not None
        else (
            Path(__file__).resolve().parents[4]
            / "specs"
            / "004-filtro-mediapipe"
            / "contracts"
        )
    )
    schema_dir = legacy_schema_dir
    framing_schema_dir = (
        Path(__file__).resolve().parents[4]
        / "specs"
        / "005-encuadre-video"
        / "contracts"
    )
    try:
        import jsonschema
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "inspect-dataset requiere 'jsonschema'. Instala las dependencias dev."
        ) from exc
    keypoints_schema = _load_schema(schema_dir / "keypoints.schema.json")
    metadata_schema_10 = _load_schema(schema_dir / "metadata.schema.json")
    metadata_schema_11 = _load_schema(
        framing_schema_dir / "metadata.schema.json"
    )
    framing_schema = _load_schema(framing_schema_dir / "framing.schema.json")
    index_schema = _load_schema(schema_dir / "dataset-index.schema.json")
    framing_resolver = jsonschema.RefResolver.from_schema(
        metadata_schema_11,
        store={
            "framing.schema.json": framing_schema,
            "https://lsec.local/contracts/dataset/framing.schema.json": framing_schema,
        },
    )

    summary_path = root / "summary.json"
    if not summary_path.is_file():
        result.errors.append(f"Falta summary.json en {root}")
    else:
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            jsonschema.validate(summary, index_schema)
            _check_threshold(
                summary.get("summary", {}).get("metrics", {}),
                summary_path,
                result,
            )
        except json.JSONDecodeError as exc:
            result.errors.append(f"{summary_path}: JSON inválido ({exc})")
        except jsonschema.ValidationError as exc:
            result.errors.append(f"{summary_path}: esquema inválido ({exc.message})")

    metadata_files = set(root.rglob("metadata.json"))
    for metadata_path in sorted(metadata_files):
        result.checked_variants += 1
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            result.errors.append(f"{metadata_path}: JSON inválido ({exc})")
            continue
        try:
            version = metadata.get("schema_version")
            if version == "1.1":
                jsonschema.validate(
                    metadata, metadata_schema_11, resolver=framing_resolver
                )
            else:
                jsonschema.validate(metadata, metadata_schema_10)
        except jsonschema.ValidationError as exc:
            result.errors.append(f"{metadata_path}: esquema inválido ({exc.message})")
            continue

        if metadata.get("schema_version") == "1.1":
            framing = metadata.get("preprocess", {}).get("framing", {})
            source_width, source_height = framing.get("source_size", [0, 0])
            previous_index = -1
            previous_timestamp = -1.0
            for transform in framing.get("transforms", []):
                x, y, width, height = transform.get("crop_rect", [0, 0, 0, 0])
                if x + width > source_width or y + height > source_height:
                    result.errors.append(
                        f"{metadata_path}: crop_rect {transform.get('crop_rect')} "
                        f"queda fuera de source_size {framing.get('source_size')}"
                    )
                pad = transform.get("pad", [0, 0])
                if (
                    isinstance(pad, list)
                    and len(pad) == 2
                    and int(pad[0]) > 0
                    and int(pad[1]) > 0
                ):
                    result.errors.append(
                        f"{metadata_path}: transforms.pad {pad} aplica relleno en ambos ejes"
                    )
                index = transform.get("frame_index", 0)
                timestamp = transform.get("timestamp_ms", 0.0)
                if index <= previous_index:
                    result.errors.append(
                        f"{metadata_path}: transforms.frame_index no es creciente"
                    )
                if timestamp < previous_timestamp:
                    result.errors.append(
                        f"{metadata_path}: transforms.timestamp_ms no es monotónico"
                    )
                previous_index = index
                previous_timestamp = timestamp

        sampling = metadata.get("sampling", {})
        params = sampling.get("params", {}) if isinstance(sampling, dict) else {}
        strategy = sampling.get("strategy") if isinstance(sampling, dict) else None
        criteria = params.get("criteria") if isinstance(params, dict) else None
        expected_criteria = VARIANT_CRITERIA.get(strategy)
        if not isinstance(criteria, list) or not criteria:
            result.errors.append(
                f"{metadata_path}: falta sampling.params.criteria de la estrategia"
            )
        elif expected_criteria is not None and criteria != expected_criteria:
            result.errors.append(
                f"{metadata_path}: criteria {criteria} no coincide con "
                f"{expected_criteria} para {strategy}"
            )

        processed = _relative_file(root, metadata.get("artifacts", {}).get("processed_video"))
        if processed is None or not processed.is_file():
            result.errors.append(f"{metadata_path}: falta processed.mp4 referenciado")
        elif not video_is_readable(processed):
            result.errors.append(
                f"{metadata_path}: processed.mp4 no es decodificable o está truncado"
            )

        if metadata.get("status") == "failed":
            result.errors.append(f"{metadata_path}: una variante failed no debe tener paquete")
            continue
        keypoints_path = metadata_path.parent / "keypoints.json"
        if not keypoints_path.is_file():
            result.errors.append(f"{metadata_path}: falta keypoints.json")
            continue
        try:
            keypoints = json.loads(keypoints_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            result.errors.append(f"{keypoints_path}: JSON inválido ({exc})")
            continue
        try:
            jsonschema.validate(keypoints, keypoints_schema)
        except jsonschema.ValidationError as exc:
            result.errors.append(f"{keypoints_path}: esquema inválido ({exc.message})")
            continue

        frames = keypoints.get("frames", [])
        if metadata.get("status") == "ok" and not (
            MIN_KEYFRAMES <= len(frames) <= MAX_KEYFRAMES
        ):
            result.errors.append(
                f"{keypoints_path}: una variante ok debe tener 10–15 frames "
                f"(tiene {len(frames)})"
            )
        metrics = metadata.get("metrics", {})
        _check_threshold(metrics, metadata_path, result)
        coverage = metrics.get("group_coverage")
        threshold = metrics.get("coverage_threshold", COVERAGE_THRESHOLD)
        if (
            metadata.get("status") == "ok"
            and coverage is not None
            and coverage < threshold
        ):
            result.errors.append(
                f"{metadata_path}: cobertura {coverage:.2f} < {threshold:.2f} "
                "para una variante ok (SC-002)"
            )

        previous = -1
        for frame in frames:
            if frame["frame_index"] <= previous:
                result.errors.append(f"{keypoints_path}: frame_index no monótono")
                break
            previous = frame["frame_index"]
            image = frame.get("image")
            if image and not (root / image).is_file():
                result.errors.append(f"{keypoints_path}: falta imagen {image}")
            for group, points in frame.get("groups", {}).items():
                for point in points:
                    if "z" not in point:
                        result.errors.append(f"{keypoints_path}: keypoint sin z en {group}")

    index_path = root / "index.csv"
    if not index_path.is_file():
        result.errors.append(f"Falta index.csv en {root}")
        return result

    try:
        with index_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as exc:
        result.errors.append(f"{index_path}: no se pudo leer ({exc})")
        return result

    indexed_metadata: set[Path] = set()
    indexed_processed: set[Path] = set()
    failed_only: dict[tuple[str, str], None] = {}
    successful: set[tuple[str, str]] = set()
    for row in rows:
        label = f"{index_path}: fila {row.get('sample_id')}/{row.get('variant')}"
        status = row.get("status")
        subset = row.get("subset") or ""
        sample_id = row.get("sample_id") or ""
        key = (subset, sample_id)
        if status == "failed":
            failed_only[key] = None
        else:
            successful.add(key)
        if status == "failed":
            if (
                row.get("keypoints_path")
                or row.get("metadata_path")
                or row.get("processed_video_path")
            ):
                result.errors.append(f"{label}: variante failed con paquete")
            if not (row.get("error") or "").strip():
                result.errors.append(f"{label}: variante failed sin motivo")
            continue
        for field_name in ("keypoints_path", "metadata_path", "processed_video_path"):
            path = _relative_file(root, row.get(field_name))
            if path is None or not path.is_file():
                result.errors.append(f"{label}: falta {field_name}")
        processed_path = _relative_file(root, row.get("processed_video_path"))
        if processed_path is not None and processed_path.is_file():
            indexed_processed.add(processed_path.resolve())
        metadata_path = _relative_file(root, row.get("metadata_path"))
        if metadata_path is not None and metadata_path.is_file():
            indexed_metadata.add(metadata_path)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("status") != status:
                result.errors.append(f"{label}: estado incoherente con metadata.json")

    orphan_metadata = metadata_files - indexed_metadata
    for orphan in sorted(orphan_metadata):
        result.errors.append(f"{orphan}: metadata.json sin fila en index.csv")
    for orphan in sorted(root.rglob("processed.mp4")):
        if orphan.resolve() not in indexed_processed:
            result.errors.append(f"{orphan}: processed.mp4 sin fila en index.csv")
    for subset, sample_id in sorted(set(failed_only) - successful):
        if not subset or not sample_id:
            continue
        for leftover in sorted(root.glob(f"{subset}/*/{sample_id}")):
            if _has_package(leftover):
                result.errors.append(
                    f"{leftover}: restos de paquete de una muestra failed (SC-006)"
                )
    return result


def _has_package(sample_dir: Path) -> bool:
    """Indica si quedan artefactos empaquetados bajo una muestra fallida."""

    if not sample_dir.is_dir():
        return False
    if (sample_dir / "processed.mp4").is_file():
        return True
    return (
        (sample_dir / "frames").is_dir()
        or any(sample_dir.rglob("keypoints.json"))
        or any(sample_dir.rglob("metadata.json"))
    )
