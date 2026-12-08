from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from vision_pipeline.dataset.analyzer import (
    AnalysisResult,
    AnalyzedFrame,
    VideoAnalyzer,
)
from vision_pipeline.dataset.builder import DatasetBuilder
from vision_pipeline.dataset.config import DatasetConfig
from vision_pipeline.dataset.models import (
    DetectionFlags,
    Keypoint3D,
    SampleRef,
    ScoreSet,
)
from vision_pipeline.landmarks.schema import Landmark, Landmarks

SIZE = 32


def _make_video(path: Path, frames: int = 15) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (SIZE, SIZE)
    )
    for _ in range(frames):
        writer.write(np.full((SIZE, SIZE, 3), 120, dtype=np.uint8))
    writer.release()


class _FlakyAnalyzer:
    def analyze(self, sample: SampleRef, *, limit_frames: int | None = None) -> AnalysisResult:
        if "bad" in sample.video_path.name:
            raise RuntimeError("video corrupto")
        frames = [
            AnalyzedFrame(
                frame_index=index,
                timestamp_ms=index * 66.0,
                scores=ScoreSet(motion=0.2, quality=0.4, histogram=0.6),
                histogram_vector=[0.5, 0.5],
                groups={
                    "pose": [Keypoint3D(id=0, name="nose", x=0.5, y=0.5, z=0.0)],
                    "face": [],
                    "left_hand": [],
                    "right_hand": [],
                },
                detection=DetectionFlags(
                    pose=True, face=True, left_hand=True, right_hand=True
                ),
            )
            for index in range(15)
        ]
        return AnalysisResult(
            sample=sample,
            frames=frames,
            frames_processed=15,
            elapsed_ms=5.0,
            width=SIZE,
            height=SIZE,
            fps=15.0,
            duration_ms=1000.0,
            group_coverage=1.0,
        )


def _setup(tmp_path: Path) -> tuple[Path, DatasetConfig]:
    root = tmp_path / "dataset"
    package = root / "lsec_lexical_level_1.0.0"
    _make_video(package / "lexical_level" / "videos" / "vb_000001.mp4")
    _make_video(package / "lexical_level" / "videos" / "vb_000002_bad.mp4")
    manifest = package / "lexical_level" / "manifests" / "lexical_level_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "video_path", "label_clean", "status", "duration_seconds"],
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
        writer.writerow(
            {
                "sample_id": "vb_000002",
                "video_path": "lexical_level/videos/vb_000002_bad.mp4",
                "label_clean": "B",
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


def test_failed_video_is_isolated_and_batch_continues(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"
    builder = DatasetBuilder(config, analyzer=_FlakyAnalyzer())
    result = builder.build(dataset_root=root, output_root=out)

    failed = [entry for entry in result.entries if entry.status == "failed"]
    ok = [entry for entry in result.entries if entry.status == "ok"]
    assert len(failed) == 4
    assert len(ok) == 4
    assert all("video corrupto" in (entry.error or "") for entry in failed)
    assert (out / "lexical_level" / "a" / "vb_000001" / "uniform").is_dir()
    assert result.summary.variants_failed == 4
    assert result.summary.variants_ok == 4


def test_insufficient_frames_marks_variant_failed(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"

    class _FewFrames(_FlakyAnalyzer):
        def analyze(self, sample: SampleRef, *, limit_frames: int | None = None) -> AnalysisResult:
            result = super().analyze(sample, limit_frames=limit_frames)
            result.frames = result.frames[:5]
            result.frames_processed = 5
            return result

    builder = DatasetBuilder(config, analyzer=_FewFrames())
    result = builder.build(
        dataset_root=root, output_root=out, sample_ids=["vb_000001"]
    )
    assert len(result.entries) == 4
    assert all(entry.status == "failed" for entry in result.entries)
    assert all(entry.error == "insufficient_frames" for entry in result.entries)
    assert all(entry.metadata_path is None for entry in result.entries)
    sample_dir = out / "lexical_level" / "a" / "vb_000001"
    assert not (sample_dir / "processed.mp4").exists()
    assert not list(sample_dir.rglob("metadata.json"))
    assert not list(sample_dir.rglob("keypoints.json"))
    assert result.summary.by_subset is not None
    assert result.summary.by_subset["lexical_level"].failure_reasons == {
        "insufficient_frames": 1
    }


def test_force_failure_removes_previous_sample_package(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"
    DatasetBuilder(config, analyzer=_FlakyAnalyzer()).build(
        dataset_root=root, output_root=out, sample_ids=["vb_000001"]
    )
    sample_dir = out / "lexical_level" / "a" / "vb_000001"
    assert (sample_dir / "processed.mp4").is_file()

    class _AlwaysFail:
        def analyze(
            self, sample: SampleRef, *, limit_frames: int | None = None
        ) -> AnalysisResult:
            raise RuntimeError("fallo posterior")

    result = DatasetBuilder(config, analyzer=_AlwaysFail()).build(
        dataset_root=root, output_root=out, sample_ids=["vb_000001"], force=True
    )
    assert all(entry.status == "failed" for entry in result.entries)
    assert not sample_dir.exists()


def test_force_insufficient_frames_removes_previous_sample_package(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"
    DatasetBuilder(config, analyzer=_FlakyAnalyzer()).build(
        dataset_root=root, output_root=out, sample_ids=["vb_000001"]
    )
    sample_dir = out / "lexical_level" / "a" / "vb_000001"
    assert (sample_dir / "processed.mp4").is_file()

    class _FewFrames(_FlakyAnalyzer):
        def analyze(
            self, sample: SampleRef, *, limit_frames: int | None = None
        ) -> AnalysisResult:
            result = super().analyze(sample, limit_frames=limit_frames)
            result.frames = result.frames[:5]
            result.frames_processed = 5
            return result

    result = DatasetBuilder(config, analyzer=_FewFrames()).build(
        dataset_root=root, output_root=out, sample_ids=["vb_000001"], force=True
    )
    assert all(entry.status == "failed" for entry in result.entries)
    assert not sample_dir.exists()


def test_transient_analysis_failure_recovers_on_third_attempt(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"

    class _TransientLandmarker:
        def __init__(self) -> None:
            self.calls = 0

        def detect(self, frame: np.ndarray, timestamp_ms: float) -> Landmarks:
            self.calls += 1
            if self.calls <= 2:
                raise RuntimeError("fallo transitorio de detección")
            return {
                "pose": [
                    Landmark(
                        name="nose",
                        x=0.5,
                        y=0.5,
                        z=-0.2,
                        visibility=0.9,
                        presence=0.9,
                    )
                ],
                "face": [Landmark(name="face_0", x=0.4, y=0.4, z=0.1)],
                "left_hand": [Landmark(name="left_hand_0", x=0.3, y=0.3, z=0.0)],
                "right_hand": [Landmark(name="right_hand_0", x=0.7, y=0.7, z=0.0)],
            }

        def close(self) -> None:
            pass

    landmarker = _TransientLandmarker()
    analyzer = VideoAnalyzer(
        config, landmarker_factory=lambda _cfg: landmarker
    )
    result = DatasetBuilder(config, analyzer=analyzer).build(
        dataset_root=root, output_root=out, sample_ids=["vb_000001"]
    )
    # 2 fallos + 1 recuperación en el primer frame, más los 14 frames restantes.
    assert landmarker.calls == 17
    assert len(result.entries) == 4
    assert all(entry.status == "ok" for entry in result.entries)
    assert (out / "lexical_level" / "a" / "vb_000001" / "processed.mp4").is_file()


def test_video_without_person_fails_without_package(tmp_path: Path) -> None:
    root, config = _setup(tmp_path)
    out = tmp_path / "dataset_out"

    class _NoPerson:
        def analyze(
            self, sample: SampleRef, *, limit_frames: int | None = None
        ) -> AnalysisResult:
            frames = [
                AnalyzedFrame(
                    frame_index=index,
                    timestamp_ms=index * 66.0,
                    scores=ScoreSet(motion=0.0, quality=0.2, histogram=0.4),
                    histogram_vector=[0.5, 0.5],
                    groups={"pose": [], "face": [], "left_hand": [], "right_hand": []},
                )
                for index in range(15)
            ]
            return AnalysisResult(
                sample=sample,
                frames=frames,
                frames_processed=15,
                elapsed_ms=1.0,
                width=SIZE,
                height=SIZE,
                fps=15.0,
                duration_ms=1000.0,
                group_coverage=0.0,
            )

    result = DatasetBuilder(config, analyzer=_NoPerson()).build(
        dataset_root=root, output_root=out, sample_ids=["vb_000001"]
    )
    assert all(entry.status == "failed" for entry in result.entries)
    assert all(entry.error == "no_person_detected" for entry in result.entries)
    sample_dir = out / "lexical_level" / "a" / "vb_000001"
    assert not sample_dir.exists()
    assert result.summary.by_subset is not None
    assert result.summary.by_subset["lexical_level"].failure_reasons == {
        "no_person_detected": 1
    }
