from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_pipeline.dataset.analyzer import VideoAnalyzer
from vision_pipeline.dataset.config import DatasetConfig
from vision_pipeline.dataset.models import SampleRef
from vision_pipeline.geometry import dimensiones_visibles
from vision_pipeline.landmarks.schema import Landmark, Landmarks


def _make_video(path: Path, frames: int = 12, size: int = 40, fps: float = 30.0) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size)
    )
    rng = np.random.default_rng(0)
    for index in range(frames):
        frame = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _sample(path: Path) -> SampleRef:
    return SampleRef(
        sample_id="vb_000001",
        subset="lexical_level",
        class_label="A",
        class_slug="a",
        video_path=path,
        label_source="manifest",
        duration_ms=400.0,
    )


class _FakeLandmarker:
    def __init__(self, complete: bool = True) -> None:
        self.complete = complete
        self.calls = 0

    def detect(self, frame: np.ndarray, timestamp_ms: float) -> Landmarks:
        self.calls += 1
        hands = self.complete or self.calls % 2 == 1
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
            "left_hand": (
                [Landmark(name="left_hand_0", x=0.3, y=0.3, z=0.0)] if hands else []
            ),
            "right_hand": (
                [Landmark(name="right_hand_0", x=0.7, y=0.7, z=0.0)] if hands else []
            ),
        }

    def close(self) -> None:
        pass


class _RetryLandmarker(_FakeLandmarker):
    def __init__(self, failures: int = 2) -> None:
        super().__init__(complete=True)
        self.failures = failures

    def detect(self, frame: np.ndarray, timestamp_ms: float) -> Landmarks:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("fallo transitorio")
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


def test_analyzer_extracts_frames_and_full_coverage(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    _make_video(video)
    fake = _FakeLandmarker(complete=True)
    config = DatasetConfig.model_validate(
        {
            "crop": {"output_size": [32, 32]},
            "sampling": {"analysis_target_fps": 60},
            "landmarks": {"model": "holistic", "analysis_size": [16, 16]},
            "filters": [],
        }
    )
    analyzer = VideoAnalyzer(config, landmarker_factory=lambda _cfg: fake)
    result = analyzer.analyze(_sample(video))
    assert result.frames_processed == 12
    assert result.group_coverage == 1.0
    first = result.frames[0]
    assert first.groups["pose"][0].z == -0.2
    assert first.detection.pose is True
    assert len(first.histogram_vector) == config.sampling.histogram_bins


def test_analyzer_reports_partial_coverage(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    _make_video(video)
    fake = _FakeLandmarker(complete=False)
    config = DatasetConfig.model_validate(
        {
            "crop": {"output_size": [32, 32]},
            "sampling": {"analysis_target_fps": 60},
            "landmarks": {"model": "holistic", "analysis_size": [16, 16]},
            "filters": [],
        }
    )
    analyzer = VideoAnalyzer(config, landmarker_factory=lambda _cfg: fake)
    result = analyzer.analyze(_sample(video))
    assert result.group_coverage == 0.5
    assert result.group_coverage_by_group["pose"] == 1.0
    assert result.group_coverage_by_group["left_hand"] == 0.5
    assert result.group_coverage_by_group["right_hand"] == 0.5


def test_analyzer_respects_analysis_target_fps(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    _make_video(video, frames=12, fps=30.0)
    config = DatasetConfig.model_validate(
        {
            "crop": {"output_size": [32, 32]},
            "sampling": {"analysis_target_fps": 10},
            "landmarks": {"model": "holistic", "analysis_size": [16, 16]},
            "filters": [],
        }
    )
    analyzer = VideoAnalyzer(
        config, landmarker_factory=lambda _cfg: _FakeLandmarker(complete=True)
    )
    result = analyzer.analyze(_sample(video))
    assert result.frames_processed == 4
    assert [frame.frame_index for frame in result.frames] == [0, 3, 6, 9]
    assert result.frame_stride == 3
    assert result.analysis_fps == pytest.approx(10.0)
    assert result.person_presence == pytest.approx(0.9)


def test_analyzer_applies_landmark_smoothing(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    _make_video(video, frames=12, fps=30.0)

    class _Moving(_FakeLandmarker):
        def detect(self, frame: np.ndarray, timestamp_ms: float) -> Landmarks:
            groups = super().detect(frame, timestamp_ms)
            groups["pose"][0] = Landmark(
                name="nose", x=0.2 + 0.05 * self.calls, y=0.5, z=0.0
            )
            return groups

    fake = _Moving(complete=True)
    config = DatasetConfig.model_validate(
        {
            "crop": {"output_size": [32, 32]},
            "sampling": {"analysis_target_fps": 60},
            "landmarks": {"model": "holistic", "analysis_size": [16, 16], "smoothing": 0.5},
            "filters": [],
        }
    )
    analyzer = VideoAnalyzer(config, landmarker_factory=lambda _cfg: fake)
    result = analyzer.analyze(_sample(video))
    xs = [frame.groups["pose"][0].x for frame in result.frames]
    assert xs[1] == pytest.approx(0.275)  # 0.5 * 0.25 + 0.5 * 0.30


def test_analyzer_retries_transient_detection_failure(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    _make_video(video, frames=12)
    fake = _RetryLandmarker()
    config = DatasetConfig.model_validate(
        {
            "crop": {"output_size": [32, 32]},
            "sampling": {"analysis_target_fps": 60},
            "landmarks": {"model": "holistic", "analysis_size": [16, 16]},
            "filters": [],
        }
    )
    analyzer = VideoAnalyzer(config, landmarker_factory=lambda _cfg: fake)
    result = analyzer.analyze(_sample(video))
    # El primer frame falla dos veces y se recupera en el tercer intento; los
    # 11 frames restantes se detectan una sola vez.
    assert fake.calls == 14
    assert result.frames_processed == 12


def test_analyzer_stops_after_three_detection_attempts(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    _make_video(video, frames=12)
    fake = _RetryLandmarker(failures=10_000)
    config = DatasetConfig.model_validate(
        {
            "crop": {"output_size": [32, 32]},
            "sampling": {"analysis_target_fps": 60},
            "landmarks": {"model": "holistic", "analysis_size": [16, 16]},
            "filters": [],
        }
    )
    analyzer = VideoAnalyzer(config, landmarker_factory=lambda _cfg: fake)
    with pytest.raises(RuntimeError, match="detección fallida tras 3 intentos"):
        analyzer.analyze(_sample(video))
    assert fake.calls == 3


def test_analyzer_rejects_unsupported_extension(tmp_path: Path) -> None:
    video = tmp_path / "video.avi"
    video.write_bytes(b"no es un mp4")
    config = DatasetConfig.model_validate(
        {
            "crop": {"output_size": [32, 32]},
            "landmarks": {"model": "holistic", "analysis_size": [16, 16]},
            "filters": [],
        }
    )
    analyzer = VideoAnalyzer(config, landmarker_factory=lambda _cfg: _FakeLandmarker())
    with pytest.raises(ValueError, match="unsupported_format"):
        analyzer.analyze(_sample(video))


def test_analyzer_caps_analysis_frames_and_keeps_conditioned_frames(
    tmp_path: Path,
) -> None:
    video = tmp_path / "video.mp4"
    _make_video(video, frames=120, fps=30.0)
    config = DatasetConfig.model_validate(
        {
            "crop": {"output_size": [32, 32]},
            "sampling": {
                "analysis_target_fps": 30,
                "analysis_max_frames": 20,
            },
            "landmarks": {"model": "holistic", "analysis_size": [16, 16]},
            "filters": [],
        }
    )
    analyzer = VideoAnalyzer(
        config, landmarker_factory=lambda _cfg: _FakeLandmarker(complete=True)
    )
    result = analyzer.analyze(_sample(video))
    assert result.frames_processed == 20
    assert result.frame_stride == 6
    assert result.analysis_fps == pytest.approx(5.0)
    assert set(result.conditioned_frames) == {
        frame.frame_index for frame in result.frames
    }


def test_analyzer_marks_out_of_frame_keypoints_as_unavailable(
    tmp_path: Path,
) -> None:
    video = tmp_path / "video.mp4"
    _make_video(video, frames=12)

    class _OutOfFrame(_FakeLandmarker):
        def detect(self, frame: np.ndarray, timestamp_ms: float) -> Landmarks:
            groups = super().detect(frame, timestamp_ms)
            groups["pose"][0] = Landmark(
                name="nose",
                x=1.25,
                y=-0.2,
                z=0.0,
                visibility=0.9,
                presence=0.8,
            )
            return groups

    config = DatasetConfig.model_validate(
        {
            "crop": {"output_size": [32, 32]},
            "sampling": {"analysis_target_fps": 60},
            "landmarks": {"model": "holistic", "analysis_size": [16, 16]},
            "filters": [],
        }
    )
    analyzer = VideoAnalyzer(
        config, landmarker_factory=lambda _cfg: _OutOfFrame(complete=True)
    )
    result = analyzer.analyze(_sample(video))
    point = result.frames[0].groups["pose"][0]
    assert point.x == 1.0
    assert point.y == 0.0
    assert point.out_of_frame is True
    assert point.presence == 0.0


def test_analyzer_consume_clips_del_conjunto_de_aceptacion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = (
        Path(__file__).resolve().parents[2]
        / "specs"
        / "005-encuadre-video"
        / "acceptance-set.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["clips"]) >= 8
    for clip in manifest["clips"]:
        video = tmp_path / f"{clip['id']}.mp4"
        writer = cv2.VideoWriter(
            str(video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            15.0,
            (clip["width"], clip["height"]),
        )
        for _ in range(3):
            writer.write(np.full((clip["height"], clip["width"], 3), 90, dtype=np.uint8))
        writer.release()
        monkeypatch.setattr(
            "vision_pipeline.dataset.analyzer.read_rotation",
            lambda capture, value=clip["rotation_degrees"]: value,
        )
        config = DatasetConfig.model_validate(
            {
                "crop": {"output_size": [32, 32]},
                "sampling": {"analysis_target_fps": 15},
                "landmarks": {"model": "holistic", "analysis_size": [16, 16]},
                "filters": [],
            }
        )
        analyzer = VideoAnalyzer(
            config, landmarker_factory=lambda _cfg: _FakeLandmarker(complete=True)
        )
        result = analyzer.analyze(_sample(video))
        assert result.frames_processed == 3
        visible = dimensiones_visibles(clip["width"], clip["height"], clip["rotation_degrees"])
        assert visible == (clip["visible_width"], clip["visible_height"])
        assert result.transforms
        assert len(result.transforms) == 3

