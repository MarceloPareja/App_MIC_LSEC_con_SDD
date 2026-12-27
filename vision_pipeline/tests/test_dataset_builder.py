from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from vision_pipeline.dataset.analyzer import AnalysisResult, AnalyzedFrame, VideoAnalyzer
from vision_pipeline.dataset.builder import DatasetBuilder
from vision_pipeline.dataset.config import DatasetConfig
from vision_pipeline.dataset.inspect import inspect_dataset
from vision_pipeline.dataset.models import (
    DetectionFlags,
    Keypoint3D,
    SampleRef,
    ScoreSet,
)
from vision_pipeline.landmarks.schema import Landmark, Landmarks

SIZE = 40
FRAMES = 20
SCHEMA_DIR = (
    Path(__file__).resolve().parents[2]
    / "specs"
    / "004-filtro-mediapipe"
    / "contracts"
)


def _make_video(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (SIZE, SIZE)
    )
    rng = np.random.default_rng(2)
    for _ in range(FRAMES):
        writer.write(rng.integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8))
    writer.release()


class _FakeAnalyzer:
    def analyze(self, sample: SampleRef, *, limit_frames: int | None = None) -> AnalysisResult:
        frames = []
        for index in range(0, FRAMES, max(1, FRAMES // 15)):
            frames.append(
                AnalyzedFrame(
                    frame_index=index,
                    timestamp_ms=index * 50.0,
                    scores=ScoreSet(motion=0.1, quality=0.5, histogram=0.3),
                    histogram_vector=[0.5, 0.5],
                    groups={
                        "pose": [Keypoint3D(id=0, name="nose", x=0.5, y=0.5, z=-0.1)],
                        "face": [],
                        "left_hand": [],
                        "right_hand": [],
                    },
                    detection=DetectionFlags(
                        pose=True, face=True, left_hand=True, right_hand=True
                    ),
                )
            )
        return AnalysisResult(
            sample=sample,
            frames=frames,
            frames_processed=FRAMES,
            elapsed_ms=12.5,
            width=SIZE,
            height=SIZE,
            fps=20.0,
            duration_ms=1000.0,
            group_coverage=1.0,
            analysis_fps=10.0,
            frame_stride=2,
            person_presence=0.9,
        )


def _setup(tmp_path: Path) -> tuple[Path, DatasetConfig]:
    root = tmp_path / "dataset"
    package = root / "lsec_lexical_level_1.0.0"
    video = package / "lexical_level" / "videos" / "vb_000001.mp4"
    _make_video(video)
    manifest = package / "lexical_level" / "manifests" / "lexical_level_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "video_path",
                "label_clean",
                "status",
                "duration_seconds",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": "vb_000001",
                "video_path": "lexical_level/videos/vb_000001.mp4",
                "label_clean": "A",
                "status": "ok",
                "duration_seconds": "1.0",
            }
        )
    config = DatasetConfig.model_validate(
        {
            "dataset": {
                "root": str(root),
                "manifest_glob": (
                    "lsec_lexical_level_1.0.0/lexical_level/manifests/"
                    "lexical_level_manifest.csv"
                ),
                "fruits_root": "LSecFruits_subset/raw",
            },
            "crop": {"output_size": [SIZE, SIZE]},
            "landmarks": {"model": "holistic", "analysis_size": [SIZE, SIZE]},
            "filters": [],
        }
    )
    return root, config


def test_builder_exports_four_variants_and_resumes(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"
    builder = DatasetBuilder(config, analyzer=_FakeAnalyzer())

    result = builder.build(dataset_root=root, output_root=out)
    assert result.counts["samples"] == 1
    assert len(result.entries) == 4
    assert all(entry.status == "ok" for entry in result.entries)

    sample_dir = out / "lexical_level" / "a" / "vb_000001"
    assert (sample_dir / "processed.mp4").is_file()
    for variant in ("uniform", "motion", "quality", "histogram"):
        variant_dir = sample_dir / variant
        assert (variant_dir / "keypoints.json").is_file()
        assert (variant_dir / "metadata.json").is_file()
        images = list((variant_dir / "frames").glob("*.jpg"))
        assert 10 <= len(images) <= 15
    assert (out / "index.csv").is_file()
    assert (out / "summary.json").is_file()

    second = builder.build(dataset_root=root, output_root=out)
    assert second.skipped == 1
    assert second.entries == []
    assert second.summary.variants_ok == 4
    assert second.summary.metrics.frames_processed == FRAMES
    assert second.summary.metrics.keyframes_selected == 60
    assert second.summary.by_subset is not None
    assert second.summary.by_subset["lexical_level"].samples_processed == 1
    with (out / "index.csv").open("r", encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 4

    forced = builder.build(dataset_root=root, output_root=out, force=True)
    assert len(forced.entries) == 4


def test_builder_reprocesses_incomplete_package(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"
    builder = DatasetBuilder(config, analyzer=_FakeAnalyzer())
    builder.build(dataset_root=root, output_root=out)

    keypoints = (
        out / "lexical_level" / "a" / "vb_000001" / "uniform" / "keypoints.json"
    )
    keypoints.unlink()

    result = builder.build(dataset_root=root, output_root=out)
    assert result.skipped == 0
    assert len(result.entries) == 4
    assert keypoints.is_file()


def test_builder_reprocesses_package_with_missing_frame_image(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"
    builder = DatasetBuilder(config, analyzer=_FakeAnalyzer())
    builder.build(dataset_root=root, output_root=out)

    frames_dir = (
        out / "lexical_level" / "a" / "vb_000001" / "motion" / "frames"
    )
    missing = min(frames_dir.glob("*.jpg"))
    missing.unlink()

    result = builder.build(dataset_root=root, output_root=out)
    assert result.skipped == 0
    assert len(result.entries) == 4
    assert missing.is_file()


def test_builder_dry_run_creates_no_output(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"
    builder = DatasetBuilder(config, analyzer=_FakeAnalyzer())
    result = builder.build(dataset_root=root, output_root=out, dry_run=True)
    assert result.dry_run is True
    assert result.counts["samples"] == 1
    assert not out.exists()


def test_builder_summary_reports_counts_by_subset(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"
    builder = DatasetBuilder(config, analyzer=_FakeAnalyzer())
    result = builder.build(dataset_root=root, output_root=out)
    by_subset = result.summary.by_subset
    assert by_subset is not None
    assert by_subset["lexical_level"].samples_processed == 1
    assert by_subset["lexical_level"].samples_failed == 0
    assert "unlabeled_videos" in result.counts


def test_builder_records_manifest_file_path(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"
    builder = DatasetBuilder(config, analyzer=_FakeAnalyzer())
    builder.build(dataset_root=root, output_root=out)
    metadata = (
        out / "lexical_level" / "a" / "vb_000001" / "uniform" / "metadata.json"
    )
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    assert payload["source"]["manifest_path"].endswith("lexical_level_manifest.csv")
    assert payload["sampling"]["params"]["analysis_fps"] == 10.0
    assert payload["sampling"]["params"]["frame_stride"] == 2
    assert payload["sampling"]["params"]["analysis_max_frames"] == 40
    assert payload["sampling"]["params"]["criteria"] == ["temporal_coverage"]
    assert payload["metrics"]["person_presence"] == 0.9
    assert payload["metrics"]["analysis_fps"] == 10.0
    assert payload["metrics"]["frame_stride"] == 2
    assert payload["dominant_person"] == "mediapipe_primary"


def test_builder_summary_breaks_down_missing_and_unlabeled(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    manifest = root / config.dataset.manifest_glob
    with manifest.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "vb_000002",
                "lexical_level/videos/vb_000002.mp4",
                "",
                "ok",
                "1.0",
            ]
        )
    out = tmp_path / "dataset_out"
    result = DatasetBuilder(config, analyzer=_FakeAnalyzer()).build(
        dataset_root=root, output_root=out
    )
    assert result.summary.by_subset is not None
    lexical = result.summary.by_subset["lexical_level"]
    fruits = result.summary.by_subset["fruits_subset"]
    assert lexical.samples_missing == 1
    assert lexical.samples_unlabeled == 1
    assert lexical.missing_reasons == {"unlabeled": 1}
    assert fruits.samples_processed == 0
    assert fruits.samples_missing == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["summary"]["by_subset"]["fruits_subset"]["samples_processed"] == 0


def test_inspect_validates_sampling_criteria(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"
    DatasetBuilder(config, analyzer=_FakeAnalyzer()).build(
        dataset_root=root, output_root=out
    )
    assert inspect_dataset(out, schema_dir=SCHEMA_DIR).ok

    metadata_path = (
        out / "lexical_level" / "a" / "vb_000001" / "uniform" / "metadata.json"
    )
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload["sampling"]["params"].pop("criteria")
    metadata_path.write_text(json.dumps(payload), encoding="utf-8")

    result = inspect_dataset(out, schema_dir=SCHEMA_DIR)
    assert not result.ok
    assert any("sampling.params.criteria" in error for error in result.errors)


def _add_second_sample(root: Path, config: DatasetConfig) -> None:
    video = (
        root
        / "lsec_lexical_level_1.0.0"
        / "lexical_level"
        / "videos"
        / "vb_000002.mp4"
    )
    _make_video(video)
    manifest = root / config.dataset.manifest_glob
    with manifest.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "vb_000002",
                "lexical_level/videos/vb_000002.mp4",
                "B",
                "ok",
                "1.0",
            ]
        )


def test_resume_drops_preserved_rows_for_deleted_packages(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    _add_second_sample(root, config)
    out = tmp_path / "dataset_out"
    builder = DatasetBuilder(config, analyzer=_FakeAnalyzer())
    first = builder.build(dataset_root=root, output_root=out)
    assert len(first.entries) == 8

    shutil.rmtree(out / "lexical_level" / "a" / "vb_000001")
    second = builder.build(
        dataset_root=root, output_root=out, sample_ids=["vb_000002"]
    )
    assert second.skipped == 1
    assert second.summary.samples == 1
    assert second.summary.variants_ok == 4
    with (out / "index.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert {row["sample_id"] for row in rows} == {"vb_000002"}


def test_resume_discards_preserved_sample_with_corrupt_artifact(
    tmp_path: Path,
) -> None:
    root, config = _setup(tmp_path)
    _add_second_sample(root, config)
    out = tmp_path / "dataset_out"
    builder = DatasetBuilder(config, analyzer=_FakeAnalyzer())
    builder.build(dataset_root=root, output_root=out)

    sample_dir = out / "lexical_level" / "a" / "vb_000001"
    (sample_dir / "uniform" / "keypoints.json").unlink()

    second = builder.build(
        dataset_root=root, output_root=out, sample_ids=["vb_000002"]
    )
    assert second.skipped == 1
    assert second.summary.samples == 1
    assert second.summary.variants_ok == 4
    assert not sample_dir.exists()
    assert inspect_dataset(out, schema_dir=SCHEMA_DIR).ok


def test_builder_reprocesses_unreadable_processed_video(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"
    builder = DatasetBuilder(config, analyzer=_FakeAnalyzer())
    builder.build(dataset_root=root, output_root=out)
    processed = out / "lexical_level" / "a" / "vb_000001" / "processed.mp4"
    processed.write_bytes(b"no es un video")
    assert not inspect_dataset(out, schema_dir=SCHEMA_DIR).ok

    result = builder.build(dataset_root=root, output_root=out)
    assert result.skipped == 0
    assert len(result.entries) == 4
    assert inspect_dataset(out, schema_dir=SCHEMA_DIR).ok


class _LandmarkerSecuencia:
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, frame: np.ndarray, timestamp_ms: float) -> Landmarks:
        self.calls += 1
        dx = 0.01 * (self.calls - 1)
        return {
            "pose": [
                Landmark(name="nariz", x=0.5 + dx, y=0.25, z=0.0, visibility=1.0),
                Landmark(name="hombro", x=0.45 + dx, y=0.5, z=0.0, visibility=1.0),
            ],
            "face": [],
            "left_hand": [
                Landmark(name="mano_i", x=0.35 + dx, y=0.55, z=0.0, visibility=1.0)
            ],
            "right_hand": [
                Landmark(name="mano_d", x=0.65 + dx, y=0.55, z=0.0, visibility=1.0)
            ],
        }

    def close(self) -> None:
        pass


def _setup_16x9(tmp_path: Path) -> tuple[Path, DatasetConfig]:
    root = tmp_path / "dataset"
    package = root / "lsec_lexical_level_1.0.0"
    video = package / "lexical_level" / "videos" / "vb_000001.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 90)
    )
    for index in range(20):
        frame = np.full((90, 160, 3), 50, dtype=np.uint8)
        frame[20:70, 40 + index : 80 + index] = (180, 190, 200)
        writer.write(frame)
    writer.release()
    manifest = package / "lexical_level" / "manifests" / "lexical_level_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer_csv = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "video_path",
                "label_clean",
                "status",
                "duration_seconds",
            ],
        )
        writer_csv.writeheader()
        writer_csv.writerow(
            {
                "sample_id": "vb_000001",
                "video_path": "lexical_level/videos/vb_000001.mp4",
                "label_clean": "A",
                "status": "ok",
                "duration_seconds": "1.0",
            }
        )
    config = DatasetConfig.model_validate(
        {
            "dataset": {
                "root": str(root),
                "manifest_glob": (
                    "lsec_lexical_level_1.0.0/lexical_level/manifests/"
                    "lexical_level_manifest.csv"
                ),
                "fruits_root": "LSecFruits_subset/raw",
            },
            "crop": {"output_size": [32, 32]},
            "sampling": {"analysis_target_fps": 30},
            "landmarks": {"model": "holistic", "analysis_size": [32, 32]},
            "filters": [],
        }
    )
    return root, config


def test_builder_exporta_metadata_11_con_trazas_deterministas(
    tmp_path: Path,
) -> None:
    root, config = _setup_16x9(tmp_path)
    out = tmp_path / "dataset_out"
    analyzer = VideoAnalyzer(
        config, landmarker_factory=lambda _cfg: _LandmarkerSecuencia()
    )
    builder = DatasetBuilder(config, analyzer=analyzer)
    result = builder.build(dataset_root=root, output_root=out)
    assert all(entry.status in {"ok", "partial"} for entry in result.entries)
    assert inspect_dataset(out).ok

    metadata_path = (
        out / "lexical_level" / "a" / "vb_000001" / "uniform" / "metadata.json"
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    framing = metadata["preprocess"]["framing"]
    assert metadata["schema_version"] == "1.1"
    assert framing["source_orientation"] == "landscape"
    assert framing["source_size"] == [160, 90]
    assert framing["output_size"] == [32, 32]
    assert metadata["sampling"]["params"]["framing_margin"] == config.crop.adaptive_margin
    assert metadata["sampling"]["params"]["framing_smoothing"] == config.crop.adaptive_smoothing
    indices = [item["frame_index"] for item in framing["transforms"]]
    assert indices == sorted(indices)
    assert len(indices) == metadata["metrics"]["frames_processed"]

    # La exportación forzada reproduce exactamente la misma traza geométrica.
    resultado2 = builder.build(dataset_root=root, output_root=out, force=True)
    assert resultado2.entries
    metadata2 = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata2["preprocess"]["framing"]["transforms"] == framing["transforms"]

    keypoints_path = metadata_path.parent / "keypoints.json"
    keypoints = json.loads(keypoints_path.read_text(encoding="utf-8"))
    for frame in keypoints["frames"]:
        image = out / frame["image"]
        assert image.is_file()
        loaded = cv2.imread(str(image))
        assert loaded.shape[:2] == (32, 32)


