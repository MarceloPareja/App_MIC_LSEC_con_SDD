"""Orquestación del lote: inventario → análisis → muestreo ×4 → exportación."""

from __future__ import annotations

import json
import logging
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .analyzer import AnalysisResult, AnalyzedFrame, VideoAnalyzer
from .conditioning import VideoConditioner
from .config import VARIANTS, DatasetConfig, VariantName
from .discovery import discover_inventory
from .export import (
    read_index_csv,
    sample_dir,
    video_is_readable,
    write_index_csv,
    write_summary,
    write_variant,
)
from .models import (
    COVERAGE_THRESHOLD,
    DatasetSummary,
    FrameKeypoints,
    IndexEntry,
    SampleRef,
    SubsetSummary,
    SummaryMetrics,
    VariantOutput,
)
from .sampling import FrameScore, InsufficientFramesError, select_frames

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class BuildResult:
    counts: dict[str, int]
    summary: DatasetSummary
    entries: list[IndexEntry] = field(default_factory=list)
    index_path: Path | None = None
    summary_path: Path | None = None
    skipped: int = 0
    dry_run: bool = False


class DatasetBuilder:
    def __init__(self, config: DatasetConfig, *, analyzer: VideoAnalyzer | None = None) -> None:
        self.config = config
        self._analyzer = analyzer

    def _get_analyzer(self) -> VideoAnalyzer:
        if self._analyzer is None:
            self._analyzer = VideoAnalyzer(self.config)
        return self._analyzer

    def build(
        self,
        *,
        dataset_root: str | Path | None = None,
        output_root: str | Path | None = None,
        subsets: list[str] | None = None,
        sample_ids: list[str] | None = None,
        strategies: list[str] | None = None,
        max_videos: int | None = None,
        limit_frames: int | None = None,
        force: bool = False,
        dry_run: bool = False,
        ignore_audio: bool = True,
    ) -> BuildResult:
        root = Path(dataset_root) if dataset_root is not None else self.config.dataset.root
        out = Path(output_root) if output_root is not None else self.config.dataset.output_root
        selected_subsets = subsets or ["lexical_level", "fruits_subset"]
        selected_variants: list[VariantName] = [
            variant for variant in VARIANTS if variant in (strategies or list(VARIANTS))
        ]
        if not selected_variants:
            raise ValueError("No hay estrategias de muestreo válidas")

        inventory = discover_inventory(self.config, dataset_root=root)
        samples: list[SampleRef] = []
        if "lexical_level" in selected_subsets:
            samples.extend(inventory.lexical_level)
        if "fruits_subset" in selected_subsets:
            samples.extend(inventory.fruits_subset)
        if sample_ids:
            wanted = set(sample_ids)
            samples = [sample for sample in samples if sample.sample_id in wanted]
        samples.sort(key=lambda item: (item.subset, item.class_slug, item.sample_id))
        if max_videos is not None:
            samples = samples[: max(0, max_videos)]

        counts = {
            "lexical_videos": len(inventory.lexical_level),
            "fruits_videos": len(inventory.fruits_subset),
            "missing_videos": len(inventory.missing),
            "unlabeled_videos": sum(
                1 for entry in inventory.missing if entry.reason == "unlabeled"
            ),
            "samples": len(samples),
        }
        if dry_run:
            summary = DatasetSummary(
                lexical_videos=counts["lexical_videos"],
                fruits_videos=counts["fruits_videos"],
                missing_videos=counts["missing_videos"],
                samples=counts["samples"],
                variants_ok=0,
                variants_partial=0,
                variants_failed=0,
                metrics=SummaryMetrics(
                    frames_processed=0, keyframes_selected=0, elapsed_ms=0.0,
                    group_coverage=None,
                ),
            )
            logger.info("Dry run: %s", counts)
            return BuildResult(counts=counts, summary=summary, dry_run=True)

        entries: list[IndexEntry] = []
        skipped = 0
        frames_processed = 0
        keyframes_selected = 0
        elapsed_ms = 0.0
        coverage_weighted = 0.0
        coverage_weight = 0
        coverage_by_group_weighted: dict[str, float] = {}

        for position, sample in enumerate(samples, start=1):
            logger.info(
                "[%d/%d] %s (%s)", position, len(samples), sample.sample_id, sample.subset
            )
            if not force and self._is_complete(sample, out, selected_variants):
                skipped += 1
                continue
            try:
                analysis = self._get_analyzer().analyze(sample, limit_frames=limit_frames)
                if analysis.ambiguous_person:
                    logger.warning(
                        "Muestra %s con varias personas; se conserva la principal.",
                        sample.sample_id,
                    )
                variants = self._sample_variants(analysis, selected_variants)
                if not variants:
                    self._discard_sample(sample, out)
                    continue
                usable = [output for output in variants if output.status != "failed"]
                union = {
                    frame.frame_index
                    for output in usable
                    for frame in output.frames
                }
                # FR-002: una muestra sin variantes consumibles no genera paquete.
                if not usable:
                    self._discard_sample(sample, out)
                    frames_by_index: dict[int, np.ndarray] = {}
                else:
                    frames_by_index = self._write_processed(
                        sample, analysis, union, out, force=force
                    )
                source = self._source_ref(sample, root)
                for output in variants:
                    entries.append(
                        write_variant(
                            sample,
                            output,
                            analysis,
                            self.config,
                            out,
                            source,
                            frames_by_index,
                        )
                    )
                frames_processed += analysis.frames_processed
                selected_count = sum(len(output.frames) for output in usable)
                keyframes_selected += selected_count
                elapsed_ms += analysis.elapsed_ms
                if analysis.group_coverage is not None:
                    coverage_weighted += analysis.group_coverage * analysis.frames_processed
                    coverage_weight += analysis.frames_processed
                for group, value in analysis.group_coverage_by_group.items():
                    coverage_by_group_weighted[group] = (
                        coverage_by_group_weighted.get(group, 0.0)
                        + value * analysis.frames_processed
                    )
            except Exception as exc:  # noqa: BLE001 - aislar fallos por video (US4)
                logger.error("Video fallido %s: %s", sample.sample_id, exc)
                self._discard_sample(sample, out)
                for variant in selected_variants:
                    output = VariantOutput(
                        variant=variant,
                        target_frames=self.config.sampling.target_frames,
                        frames=[],
                        status="failed",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    entries.append(
                        IndexEntry(
                            sample_id=sample.sample_id,
                            subset=sample.subset,
                            class_label=sample.class_label,
                            variant=variant,
                            status="failed",
                            frames_count=0,
                            keypoints_path=None,
                            metadata_path=None,
                            processed_video_path=None,
                            error=output.error,
                        )
                    )

        existing_entries = read_index_csv(out)
        new_sample_ids = {entry.sample_id for entry in entries}
        existing_by_sample: dict[str, list[IndexEntry]] = {}
        for entry in existing_entries:
            existing_by_sample.setdefault(entry.sample_id, []).append(entry)

        preserved: list[IndexEntry] = []
        for sample_id, sample_entries in existing_by_sample.items():
            if sample_id in new_sample_ids:
                continue
            if all(self._entry_is_valid(entry, out) for entry in sample_entries):
                preserved.extend(sample_entries)
                continue
            # T091: si algún artefacto preservado no es válido, el paquete
            # completo queda incoherente. Se descarta entero para no dejar
            # metadata/keypoints/frames huérfanos que rompan inspect-dataset.
            logger.warning(
                "Muestra preservada %s con artefactos inválidos; se descarta su paquete.",
                sample_id,
            )
            self._discard_preserved_sample(sample_entries, out)
        all_entries = preserved + entries

        # T084/T087: una reanudación no debe perder las métricas de las muestras
        # omitidas, pero tampoco conservar filas cuyo paquete ya no existe.
        for sample_id in sorted({entry.sample_id for entry in preserved}):
            sample_entries = [
                entry
                for entry in all_entries
                if entry.sample_id == sample_id
                and entry.status != "failed"
                and entry.metadata_path
            ]
            if not sample_entries:
                continue
            metadata = self._read_metadata(out, sample_entries[0].metadata_path)
            if metadata is None:
                continue
            metrics = metadata.get("metrics", {})
            sample_frames = int(metrics.get("frames_processed") or 0)
            frames_processed += sample_frames
            elapsed_ms += float(metrics.get("elapsed_ms") or 0.0)
            coverage = metrics.get("group_coverage")
            if coverage is not None and sample_frames:
                coverage_weighted += float(coverage) * sample_frames
                coverage_weight += sample_frames
            for group, value in (metrics.get("group_coverage_by_group") or {}).items():
                coverage_by_group_weighted[group] = (
                    coverage_by_group_weighted.get(group, 0.0)
                    + float(value) * sample_frames
                )
            keyframes_selected += sum(
                int(entry.frames_count or 0) for entry in sample_entries
            )

        variant_order = {variant: position for position, variant in enumerate(VARIANTS)}
        all_entries.sort(
            key=lambda entry: (
                entry.subset,
                entry.class_label,
                entry.sample_id,
                variant_order.get(entry.variant, len(VARIANTS)),
            )
        )
        summary_samples = (
            len({entry.sample_id for entry in all_entries})
            if all_entries
            else len(samples)
        )

        by_subset: dict[str, SubsetSummary] = {}
        for subset in ("lexical_level", "fruits_subset"):
            subset_entries = [entry for entry in all_entries if entry.subset == subset]
            processed_ids = {
                entry.sample_id
                for entry in subset_entries
                if entry.status != "failed"
            }
            failed_ids = {
                entry.sample_id for entry in subset_entries
            } - processed_ids
            subset_missing = [
                item for item in inventory.missing if item.subset == subset
            ]
            reasons = Counter(item.reason for item in subset_missing)
            failure_reasons: Counter[str] = Counter()
            for sample_id in failed_ids:
                sample_entries = [
                    entry for entry in subset_entries if entry.sample_id == sample_id
                ]
                failure_reasons[self._sample_failure_reason(sample_entries)] += 1
            by_subset[subset] = SubsetSummary(
                samples_processed=len(processed_ids),
                samples_failed=len(failed_ids),
                samples_missing=len(subset_missing),
                samples_unlabeled=reasons.get("unlabeled", 0),
                missing_reasons=dict(sorted(reasons.items())),
                failure_reasons=dict(sorted(failure_reasons.items())),
            )

        summary = DatasetSummary(
            lexical_videos=counts["lexical_videos"],
            fruits_videos=counts["fruits_videos"],
            missing_videos=counts["missing_videos"],
            samples=summary_samples,
            variants_ok=sum(1 for entry in all_entries if entry.status == "ok"),
            variants_partial=sum(1 for entry in all_entries if entry.status == "partial"),
            variants_failed=sum(1 for entry in all_entries if entry.status == "failed"),
            metrics=SummaryMetrics(
                frames_processed=frames_processed,
                keyframes_selected=keyframes_selected,
                elapsed_ms=round(elapsed_ms, 3),
                group_coverage=(
                    coverage_weighted / coverage_weight if coverage_weight else None
                ),
                group_coverage_by_group={
                    group: weighted / coverage_weight
                    for group, weighted in coverage_by_group_weighted.items()
                    if coverage_weight
                },
                coverage_threshold=COVERAGE_THRESHOLD,
            ),
            by_subset=by_subset,
        )
        index_path = write_index_csv(all_entries, out)
        summary_path = write_summary(summary, all_entries, out, root)
        return BuildResult(
            counts=counts,
            summary=summary,
            entries=entries,
            index_path=index_path,
            summary_path=summary_path,
            skipped=skipped,
        )

    @staticmethod
    def _entry_is_valid(entry: IndexEntry, output_root: Path) -> bool:
        """Valida una fila preservada antes de reutilizarla en la reanudación."""

        if entry.status == "failed":
            return True
        paths = (
            entry.keypoints_path,
            entry.metadata_path,
            entry.processed_video_path,
        )
        if any(not value or not (output_root / value).is_file() for value in paths):
            return False
        if not video_is_readable(output_root / entry.processed_video_path):
            return False
        try:
            metadata = json.loads(
                (output_root / entry.metadata_path).read_text(encoding="utf-8")
            )
            keypoints = json.loads(
                (output_root / entry.keypoints_path).read_text(encoding="utf-8")
            )
        except (OSError, ValueError, TypeError):
            return False
        if not isinstance(metadata, dict) or not isinstance(keypoints, dict):
            return False
        if metadata.get("sample_id") != entry.sample_id:
            return False
        if metadata.get("variant") != entry.variant:
            return False
        if metadata.get("status") != entry.status:
            return False
        if keypoints.get("sample_id") != entry.sample_id:
            return False
        if keypoints.get("variant") != entry.variant:
            return False
        frames = keypoints.get("frames")
        if not isinstance(frames, list) or not (10 <= len(frames) <= 15):
            return False
        if metadata.get("frames_written") != len(frames):
            return False
        artifacts = metadata.get("artifacts")
        frames_dir = artifacts.get("frames_dir") if isinstance(artifacts, dict) else None
        if not isinstance(frames_dir, str) or not (output_root / frames_dir).is_dir():
            return False
        for frame in frames:
            image = frame.get("image") if isinstance(frame, dict) else None
            if not isinstance(image, str) or not (output_root / image).is_file():
                return False
        return True

    def _is_complete(
        self,
        sample: SampleRef,
        output_root: Path,
        variants: list[VariantName],
    ) -> bool:
        if not self.config.dataset.resume:
            return False
        base = sample_dir(output_root, sample)
        processed = base / "processed.mp4"
        if not video_is_readable(processed):
            return False
        for variant in variants:
            target = base / variant
            metadata_path = target / "metadata.json"
            keypoints_path = target / "keypoints.json"
            if not metadata_path.is_file() or not keypoints_path.is_file():
                return False
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                keypoints = json.loads(keypoints_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                return False
            if not isinstance(metadata, dict) or not isinstance(keypoints, dict):
                return False
            if metadata.get("sample_id") != sample.sample_id:
                return False
            if metadata.get("variant") != variant:
                return False
            if metadata.get("status") not in {"ok", "partial"}:
                return False
            if keypoints.get("sample_id") != sample.sample_id:
                return False
            if keypoints.get("variant") != variant:
                return False
            frames = keypoints.get("frames")
            if not isinstance(frames, list) or not (10 <= len(frames) <= 15):
                return False
            if metadata.get("frames_written") != len(frames):
                return False
            artifacts = metadata.get("artifacts")
            if not isinstance(artifacts, dict):
                return False
            frames_dir = artifacts.get("frames_dir")
            if not isinstance(frames_dir, str) or not (output_root / frames_dir).is_dir():
                return False
            images: set[str] = set()
            for frame in frames:
                image = frame.get("image") if isinstance(frame, dict) else None
                if not isinstance(image, str) or not image:
                    return False
                if image in images:
                    return False
                images.add(image)
                if not (output_root / image).is_file():
                    return False
        return True

    @staticmethod
    def _discard_sample(sample: SampleRef, output_root: Path) -> None:
        """Elimina el paquete completo de una muestra fallida (FR-002/FR-013)."""

        target = sample_dir(output_root, sample)
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)

    @staticmethod
    def _discard_preserved_sample(
        entries: list[IndexEntry], output_root: Path
    ) -> None:
        """Elimina el paquete de una muestra preservada con artefactos inválidos."""

        sample_dirs: set[Path] = set()
        for entry in entries:
            if entry.processed_video_path:
                candidate = (output_root / entry.processed_video_path).parent
            elif entry.metadata_path:
                candidate = (output_root / entry.metadata_path).parent.parent
            elif entry.keypoints_path:
                candidate = (output_root / entry.keypoints_path).parent.parent
            else:
                continue
            if candidate.name == entry.sample_id:
                sample_dirs.add(candidate)
        for sample_dir_path in sample_dirs:
            if sample_dir_path.is_dir():
                shutil.rmtree(sample_dir_path, ignore_errors=True)

    @staticmethod
    def _read_metadata(output_root: Path, relative: str) -> dict | None:
        path = output_root / relative
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def _sample_failure_reason(entries: list[IndexEntry]) -> str:
        errors = [entry.error for entry in entries if entry.error]
        for reason in ("insufficient_frames", "no_person_detected"):
            if reason in errors:
                return reason
        if any("unsupported_format" in error for error in errors):
            return "unsupported_format"
        return "analysis_error"

    def _sample_variants(
        self,
        analysis: AnalysisResult,
        variants: list[VariantName],
    ) -> list[VariantOutput]:
        scores = [
            FrameScore(
                frame_index=frame.frame_index,
                motion=frame.scores.motion or 0.0,
                quality=frame.scores.quality or 0.0,
                histogram=frame.scores.histogram or 0.0,
                histogram_vector=frame.histogram_vector,
            )
            for frame in analysis.frames
        ]
        by_index: dict[int, AnalyzedFrame] = {
            frame.frame_index: frame for frame in analysis.frames
        }
        coverage = analysis.group_coverage
        status = "ok" if coverage is not None and coverage >= 1.0 else "partial"
        error = None
        pose_detected = any(bool(frame.groups.get("pose")) for frame in analysis.frames)
        if coverage is None or not pose_detected:
            status = "failed"
            error = "no_person_detected"

        outputs: list[VariantOutput] = []
        for variant in variants:
            try:
                indices = select_frames(variant, scores, self.config.sampling)
            except InsufficientFramesError:
                outputs.append(
                    VariantOutput(
                        variant=variant,
                        target_frames=self.config.sampling.target_frames,
                        frames=[],
                        status="failed",
                        error="insufficient_frames",
                    )
                )
                continue
            frames = [
                FrameKeypoints(
                    frame_index=index,
                    timestamp_ms=round(by_index[index].timestamp_ms, 3),
                    groups=by_index[index].groups,
                    scores=by_index[index].scores,
                    detection=by_index[index].detection,
                )
                for index in indices
                if index in by_index
            ]
            outputs.append(
                VariantOutput(
                    variant=variant,
                    target_frames=self.config.sampling.target_frames,
                    frames=frames,
                    status=status if len(frames) >= 10 else "failed",
                    error=error if (status == "failed" or len(frames) < 10) else None,
                )
            )
        return outputs

    def _write_processed(
        self,
        sample: SampleRef,
        analysis: AnalysisResult,
        selected: set[int],
        output_root: Path,
        *,
        force: bool,
    ) -> dict[int, np.ndarray]:
        target = sample_dir(output_root, sample) / "processed.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        write_video = force or not video_is_readable(target)

        cached = analysis.conditioned_frames
        if cached and all(frame.frame_index in cached for frame in analysis.frames):
            # El analizador ya acondicionó los frames; se reutilizan para el
            # video y las imágenes evitando una segunda pasada de filtros.
            if write_video:
                writer = cv2.VideoWriter(
                    str(target),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    analysis.analysis_fps or analysis.fps,
                    self.config.crop.output_size,
                )
                try:
                    for index in sorted(cached):
                        writer.write(cached[index])
                finally:
                    writer.release()
            return {
                index: cached[index] for index in selected if index in cached
            }

        capture = cv2.VideoCapture(str(sample.video_path))
        if not capture.isOpened():
            raise RuntimeError(f"No se pudo abrir el video: {sample.video_path}")
        writer = None
        frames: dict[int, np.ndarray] = {}
        conditioner = VideoConditioner(
            self.config,
            (analysis.width, analysis.height),
            rotation=analysis.rotation,
            mirror=analysis.mirror,
        )
        analyzed = sorted(analysis.frames, key=lambda frame: frame.frame_index)
        analyzed_pointer = 0
        last_landmarks: dict = {}
        records = sorted(
            analysis.transforms, key=lambda item: int(item.get("frame_index", 0))
        )
        record_pointer = -1
        current_record: dict | None = None
        try:
            conditioner.setup()
            if write_video:
                writer = cv2.VideoWriter(
                    str(target),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    analysis.fps,
                    self.config.crop.output_size,
                )
            index = 0
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                # Misma máscara adaptativa que en análisis: se usa la pose del
                # frame analizado anterior, no la del frame actual.
                while (
                    analyzed_pointer < len(analyzed)
                    and analyzed[analyzed_pointer].frame_index < index
                ):
                    last_landmarks = analyzed[analyzed_pointer].groups
                    analyzed_pointer += 1
                conditioner.set_landmarks(last_landmarks)
                while (
                    record_pointer + 1 < len(records)
                    and int(records[record_pointer + 1].get("frame_index", 0))
                    <= index
                ):
                    record_pointer += 1
                    current_record = records[record_pointer]
                if current_record is not None:
                    crop_rect = tuple(
                        int(value) for value in current_record["crop_rect"]
                    )
                    conditioner.set_recorded_transform(
                        crop_rect,  # type: ignore[arg-type]
                        str(current_record["mode"]),
                        current_record.get("source_landmarks_frame"),
                    )
                timestamp_ms = index / max(analysis.fps, 1e-9) * 1000.0
                conditioned = conditioner.apply(frame, index, timestamp_ms)
                if index in selected:
                    frames[index] = conditioned.copy()
                if writer is not None:
                    writer.write(conditioned)
                index += 1
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            conditioner.close()
        return frames

    @staticmethod
    def _source_ref(sample: SampleRef, dataset_root: Path):
        from .models import SourceRef

        if sample.subset == "lexical_level" and sample.manifest is not None:
            manifest_path = (
                sample.manifest.manifest_path or sample.manifest.package_root
            )
            return SourceRef(manifest_path=manifest_path.as_posix())
        return SourceRef(folder_path=sample.video_path.parent.as_posix())
