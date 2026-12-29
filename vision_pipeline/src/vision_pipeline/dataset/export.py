"""Escritura atómica de variantes, keypoints, metadatos, índice y resumen."""

from __future__ import annotations

import csv
import json
import logging
import shutil
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from pydantic import ValidationError

from .analyzer import AnalysisResult
from .config import VARIANT_CRITERIA, DatasetConfig
from .models import (
    COVERAGE_THRESHOLD,
    ArtifactsInfo,
    DatasetSummary,
    FrameKeypoints,
    FramingInfo,
    IndexEntry,
    MetricInfo,
    PreprocessInfo,
    SampleMetadata,
    SampleRef,
    SamplingInfo,
    SourceRef,
    TransformRecord,
    VariantName,
    VariantOutput,
    VideoInfo,
)
from ..geometry import dimensiones_visibles, orientacion_visible

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def variant_dir(output_root: Path, sample: SampleRef, variant: VariantName) -> Path:
    return output_root / sample.subset / sample.class_slug / sample.sample_id / variant


def sample_dir(output_root: Path, sample: SampleRef) -> Path:
    return output_root / sample.subset / sample.class_slug / sample.sample_id


def _relative(path: Path, output_root: Path) -> str:
    try:
        return path.resolve().relative_to(output_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def video_is_readable(path: Path) -> bool:
    """Comprueba que un video exista y pueda decodificarse al menos un frame."""

    if not path.is_file() or path.stat().st_size == 0:
        return False
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return False
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        ok, frame = capture.read()
        return bool(ok and frame is not None and frames > 0 and fps > 0.0)
    finally:
        capture.release()


PUNTOS_EXPORTACION_LSEC: dict[str, frozenset[str]] = {
    "pose": frozenset(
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
    ),
    "face": frozenset(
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
    ),
    "left_hand": frozenset(f"left_hand_{i}" for i in range(21)),
    "right_hand": frozenset(f"right_hand_{i}" for i in range(21)),
}


def _filtrar_grupos_exportacion_lsec(groups: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Conserva únicamente los 83 puntos definidos en clasificacion.json y holistic_lsec.json."""

    filtrados: dict[str, list[dict]] = {}
    for grupo, permitidos in PUNTOS_EXPORTACION_LSEC.items():
        puntos = groups.get(grupo, [])
        filtrados[grupo] = [
            punto
            for punto in puntos
            if not punto.get("name") or str(punto.get("name")) in permitidos
        ]
    return filtrados


def build_keypoints_document(
    sample: SampleRef,
    variant: VariantName,
    frames: Iterable[FrameKeypoints],
) -> dict:
    serialized_frames: list[dict] = []
    for frame in frames:
        payload = frame.model_dump(mode="json")
        payload["groups"] = _filtrar_grupos_exportacion_lsec(payload.get("groups", {}))
        serialized_frames.append(payload)
    return {
        "schema_version": "1.0",
        "sample_id": sample.sample_id,
        "subset": sample.subset,
        "class_label": sample.class_label,
        "variant": variant,
        "origin": sample.origin,
        "frames": serialized_frames,
    }


def _build_framing(
    analysis: AnalysisResult,
    config: DatasetConfig,
) -> FramingInfo:
    rotation = analysis.rotation % 360
    visible_width, visible_height = dimensiones_visibles(
        analysis.width, analysis.height, rotation
    )
    transforms = [
        item
        if isinstance(item, TransformRecord)
        else TransformRecord.model_validate(item)
        for item in analysis.transforms
    ]
    method = analysis.framing_method
    if method not in {"adaptive_signer", "full_frame_fallback", "legacy_center"}:
        method = "legacy_center"
    return FramingInfo(
        source_orientation=orientacion_visible(visible_width, visible_height),
        rotation_degrees=rotation,
        source_aspect=round(visible_width / visible_height, 6),
        source_size=[visible_width, visible_height],
        output_size=list(config.crop.output_size),
        method=method,
        fallback_frames=max(0, int(analysis.fallback_frames)),
        transforms=transforms,
    )


def build_metadata_document(
    sample: SampleRef,
    variant: VariantName,
    output: VariantOutput,
    analysis: AnalysisResult,
    config: DatasetConfig,
    output_root: Path,
    source: SourceRef,
) -> SampleMetadata:
    sample_path = sample_dir(output_root, sample)
    processed_path = sample_path / "processed.mp4"
    frames_dir = variant_dir(output_root, sample, variant) / "frames"
    return SampleMetadata(
        sample_id=sample.sample_id,
        subset=sample.subset,
        class_label=sample.class_label,
        class_slug=sample.class_slug,
        label_source=sample.label_source,
        split=sample.split,
        variant=variant,
        video=VideoInfo(
            path=sample.video_path.as_posix(),
            sha256=sample.manifest.video_sha256 if sample.manifest else None,
            duration_ms=analysis.duration_ms,
            width=analysis.width,
            height=analysis.height,
            fps=analysis.fps,
        ),
        source=source,
        preprocess=PreprocessInfo(
            filters=config.filter_names,
            output_size=list(config.crop.output_size),
            grayscale="grayscale" in config.filter_names,
            framing=_build_framing(analysis, config),
        ),
        sampling=SamplingInfo(
            strategy=variant,
            target_frames=config.sampling.target_frames,
            params={
                "min_gap_frames": config.sampling.min_gap_frames,
                "histogram_bins": config.sampling.histogram_bins,
                "analysis_target_fps": config.sampling.analysis_target_fps,
                "analysis_fps": analysis.analysis_fps,
                "frame_stride": analysis.frame_stride,
                "analysis_max_frames": config.sampling.analysis_max_frames,
                "framing_margin": config.crop.adaptive_margin,
                "framing_smoothing": config.crop.adaptive_smoothing,
                "criteria": list(VARIANT_CRITERIA[variant]),
            },
        ),
        artifacts=ArtifactsInfo(
            processed_video=_relative(processed_path, output_root),
            frames_dir=_relative(frames_dir, output_root),
        ),
        frames_written=len(output.frames),
        metrics=MetricInfo(
            frames_processed=analysis.frames_processed,
            keyframes_selected=len(output.frames),
            elapsed_ms=round(analysis.elapsed_ms, 3),
            group_coverage=analysis.group_coverage,
            group_coverage_by_group=analysis.group_coverage_by_group,
            coverage_threshold=COVERAGE_THRESHOLD,
            person_presence=analysis.person_presence,
            analysis_fps=analysis.analysis_fps or None,
            frame_stride=analysis.frame_stride,
        ),
        created_at=_now_iso(),
        status=output.status,
        error=output.error,
        ambiguous_person=analysis.ambiguous_person,
        dominant_person=(
            "mediapipe_primary"
            if analysis.person_presence is not None and not analysis.ambiguous_person
            else None
        ),
    )


def write_variant(
    sample: SampleRef,
    output: VariantOutput,
    analysis: AnalysisResult,
    config: DatasetConfig,
    output_root: Path,
    source: SourceRef,
    frames_by_index: dict[int, np.ndarray],
) -> IndexEntry:
    """Exporta una variante: imágenes, ``keypoints.json`` y ``metadata.json``."""

    target = variant_dir(output_root, sample, output.variant)
    # Al reprocesar una muestra, no deben sobrevivir frames ni JSON obsoletos.
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)

    keypoints_path = target / "keypoints.json"
    metadata_path = target / "metadata.json"
    if output.status == "failed":
        # FR-002: una variante no consumible no genera paquete parcial.
        return IndexEntry(
            sample_id=sample.sample_id,
            subset=sample.subset,
            class_label=sample.class_label,
            variant=output.variant,
            status="failed",
            frames_count=0,
            keypoints_path=None,
            metadata_path=None,
            processed_video_path=None,
            error=output.error,
        )

    (target / "frames").mkdir(parents=True, exist_ok=True)
    written = 0
    for frame in output.frames:
        image = frames_by_index.get(frame.frame_index)
        if image is None:
            continue
        relative_image = _relative(
            target / "frames" / f"frm_{frame.frame_index:06d}.jpg", output_root
        )
        frame.image = relative_image
        path = output_root / relative_image
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            raise OSError(f"No se pudo escribir la imagen {path}")
        written += 1

    _write_json_atomic(
        keypoints_path, build_keypoints_document(sample, output.variant, output.frames)
    )
    metadata = build_metadata_document(
        sample, output.variant, output, analysis, config, output_root, source
    )
    metadata.frames_written = written
    _write_json_atomic(metadata_path, metadata.model_dump(mode="json"))

    return IndexEntry(
        sample_id=sample.sample_id,
        subset=sample.subset,
        class_label=sample.class_label,
        variant=output.variant,
        status=output.status,
        frames_count=written,
        keypoints_path=_relative(keypoints_path, output_root),
        metadata_path=_relative(metadata_path, output_root),
        processed_video_path=_relative(
            sample_dir(output_root, sample) / "processed.mp4", output_root
        ),
        error=output.error,
    )


INDEX_FIELDS = [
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


def write_index_csv(entries: list[IndexEntry], output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "index.csv"
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=INDEX_FIELDS)
            writer.writeheader()
            for entry in entries:
                row = entry.model_dump(mode="json")
                row["error"] = row.get("error") or ""
                writer.writerow({key: row.get(key) for key in INDEX_FIELDS})
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def read_index_csv(output_root: Path) -> list[IndexEntry]:
    """Lee ``index.csv`` para reanudar sin perder filas ya escritas."""

    path = output_root / "index.csv"
    if not path.is_file():
        return []
    entries: list[IndexEntry] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            payload = dict(row)
            for key in (
                "keypoints_path",
                "metadata_path",
                "processed_video_path",
                "error",
            ):
                if not (payload.get(key) or "").strip():
                    payload[key] = None
            frames_count = (payload.get("frames_count") or "").strip()
            payload["frames_count"] = int(frames_count) if frames_count else None
            try:
                entries.append(IndexEntry.model_validate(payload))
            except (ValidationError, ValueError) as exc:
                logger.warning("Fila de índice ignorada en %s: %s", path, exc)
    return entries


def write_summary(
    summary: DatasetSummary,
    entries: list[IndexEntry],
    output_root: Path,
    dataset_root: Path,
) -> Path:
    path = output_root / "summary.json"
    payload = {
        "schema_version": "1.0",
        "created_at": _now_iso(),
        "dataset_root": dataset_root.as_posix(),
        "output_root": output_root.as_posix(),
        "summary": summary.model_dump(mode="json"),
        "entries": [entry.model_dump(mode="json") for entry in entries],
    }
    _write_json_atomic(path, payload)
    return path
