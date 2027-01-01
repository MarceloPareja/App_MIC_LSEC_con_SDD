"""Análisis de un video completo: filtros, MediaPipe, scores y landmarks 3D."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..landmarks import Landmarks, LandmarkSmoother, MediaPipeLandmarker
from .conditioning import VideoConditioner, read_rotation
from .config import DatasetConfig
from .models import DetectionFlags, Keypoint3D, SampleRef, ScoreSet

logger = logging.getLogger(__name__)

GROUP_NAMES = ("pose", "face", "left_hand", "right_hand")


class DetectionFailed(RuntimeError):
    """La detección de un frame agotó los tres intentos permitidos."""


class UnreadableVideoError(RuntimeError):
    """El video no contiene cuadros decodificables o legibles."""


@dataclass(slots=True)
class AnalyzedFrame:
    frame_index: int
    timestamp_ms: float
    scores: ScoreSet
    histogram_vector: list[float]
    groups: dict[str, list[Keypoint3D]] = field(default_factory=dict)
    detection: DetectionFlags = field(default_factory=DetectionFlags)


@dataclass(slots=True)
class AnalysisResult:
    sample: SampleRef
    frames: list[AnalyzedFrame]
    frames_processed: int
    elapsed_ms: float
    width: int
    height: int
    fps: float
    duration_ms: float
    group_coverage: float | None
    group_coverage_by_group: dict[str, float] = field(default_factory=dict)
    rotation: int = 0
    mirror: bool = False
    ambiguous_person: bool = False
    analysis_fps: float = 0.0
    frame_stride: int = 1
    person_presence: float | None = None
    conditioned_frames: dict[int, np.ndarray] = field(default_factory=dict)
    transforms: list[dict] = field(default_factory=list)
    framing_method: str = "legacy_center"
    fallback_frames: int = 0

    @property
    def source(self) -> dict[str, float]:
        return {
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "duration_ms": self.duration_ms,
        }


class VideoAnalyzer:
    """Pasada única de análisis; retiene solo los frames analizados (acotados)."""

    def __init__(
        self,
        config: DatasetConfig,
        *,
        landmarker_factory: Callable[[object], MediaPipeLandmarker] | None = None,
    ) -> None:
        self.config = config
        if landmarker_factory is None:
            if config.landmarks.enabled:
                self._factory: Callable[[object], MediaPipeLandmarker] = (
                    lambda cfg: MediaPipeLandmarker(cfg)
                )
            else:
                self._factory = lambda cfg: None  # type: ignore[return-value]
        else:
            self._factory = landmarker_factory

    def analyze(self, sample: SampleRef, *, limit_frames: int | None = None) -> AnalysisResult:
        attempt = 0
        last_error: Exception | None = None
        while attempt < 3:
            attempt += 1
            try:
                return self._analyze_once(sample, limit_frames=limit_frames)
            except DetectionFailed:
                # El frame ya agotó sus tres intentos de detección; no se
                # reinicia la pasada completa para no multiplicar intentos.
                raise
            except UnreadableVideoError:
                raise
            except (cv2.error, OSError, RuntimeError) as exc:  # fallas transitorias de E/S
                last_error = exc
                logger.warning(
                    "Fallo al analizar %s (intento %d/3): %s",
                    sample.sample_id,
                    attempt,
                    exc,
                )
        raise RuntimeError(
            f"No se pudo analizar el video {sample.video_path} tras 3 intentos: {last_error}"
        )

    @staticmethod
    def _detect_with_retry(
        landmarker: MediaPipeLandmarker,
        frame: np.ndarray,
        timestamp_ms: float,
    ) -> Landmarks:
        """Detecta un frame con hasta tres intentos ante fallas transitorias."""

        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                return landmarker.detect(frame, timestamp_ms)
            except (cv2.error, RuntimeError) as exc:
                last_error = exc
                logger.warning(
                    "Detección fallida (intento %d/3) en t=%.1f ms: %s",
                    attempt,
                    timestamp_ms,
                    exc,
                )
        raise DetectionFailed(
            "detección fallida tras 3 intentos; revisa el modelo holistic y el frame "
            f"en t={timestamp_ms:.1f} ms: {last_error}"
        )

    def _analyze_once(
        self,
        sample: SampleRef,
        *,
        limit_frames: int | None,
    ) -> AnalysisResult:
        supported = {extension.lower() for extension in self.config.dataset.video_extensions}
        suffix = sample.video_path.suffix.lower()
        if suffix not in supported:
            raise ValueError(
                f"unsupported_format: extensión {suffix or '<sin extensión>'} no soportada"
            )
        started = time.perf_counter()
        capture = cv2.VideoCapture(str(sample.video_path))
        if not capture.isOpened():
            raise RuntimeError(f"No se pudo abrir el video: {sample.video_path}")
        # Evita una doble rotación cuando el backend aplica orientación automática.
        auto_orientation = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
        if auto_orientation is not None:
            try:
                capture.set(auto_orientation, 0)
            except cv2.error:  # pragma: no cover - depende del backend
                pass

        landmarker: MediaPipeLandmarker | None = None
        conditioner: VideoConditioner | None = None
        frames: list[AnalyzedFrame] = []
        try:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if width <= 0 or height <= 0:
                raise RuntimeError(f"Dimensiones inválidas en {sample.video_path}")
            if not (1.0 <= fps <= 240.0):
                fps = 30.0
            if frame_count <= 0:
                raise RuntimeError(f"El video no declara frames: {sample.video_path}")

            rotation = read_rotation(capture)
            conditioner = VideoConditioner(
                self.config,
                (width, height),
                rotation=rotation,
                mirror=self.config.mirror,
            )
            conditioner.setup()
            analysis_size = self.config.landmarks.analysis_size
            landmarker = self._factory(self.config.landmarks)
            smoother = LandmarkSmoother(self.config.landmarks.smoothing)
            transformacion_anterior = None
            face_cascade = self._face_cascade()

            target_fps = self.config.sampling.analysis_target_fps
            skip = max(1, round(fps / target_fps))
            # SC-005: acota el número de frames analizados para videos largos
            # o de fps alto sin degradar la resolución de detección.
            max_frames = self.config.sampling.analysis_max_frames
            if max_frames > 0 and frame_count > max_frames:
                skip = max(skip, math.ceil(frame_count / max_frames))
            previous_gray: np.ndarray | None = None
            processed = 0
            index = 0
            ambiguous = False
            bins = self.config.sampling.histogram_bins
            conditioned_frames: dict[int, np.ndarray] = {}
            transforms: list[dict] = []
            while True:
                if limit_frames is not None and processed >= limit_frames:
                    break
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                if index % skip != 0:
                    index += 1
                    continue
                timestamp_ms = index / max(fps, 1e-9) * 1000.0
                movimiento_externo = (
                    conditioner.detectar_movimiento_externo(frame)
                    if conditioner.adaptativo and landmarker is not None
                    else False
                )
                if (
                    conditioner.adaptativo
                    and (not conditioner.ema_inicializado or movimiento_externo)
                    and landmarker is not None
                ):
                    semilla_rgb = conditioner.encuadrar_semilla(frame)
                    semilla_analisis = cv2.resize(
                        semilla_rgb,
                        analysis_size,
                        interpolation=(
                            cv2.INTER_AREA
                            if analysis_size[0] < self.config.crop.output_size[0]
                            else cv2.INTER_LINEAR
                        ),
                    )
                    semilla_landmarks = self._detect_with_retry(
                        landmarker, semilla_analisis, timestamp_ms
                    )
                    conditioner.set_landmarks(
                        semilla_landmarks,
                        frame_index=index,
                        referencia_transform=conditioner.semilla_transform(),
                    )

                conditioned = conditioner.apply(frame, index, timestamp_ms)
                transforms.append(conditioner.to_record(index, timestamp_ms))
                conditioned_frames[index] = conditioned

                scores, vector, previous_gray = self._scores(
                    conditioned, previous_gray, bins
                )
                analysis_frame = cv2.resize(
                    conditioned,
                    analysis_size,
                    interpolation=(
                        cv2.INTER_AREA
                        if analysis_size[0] < self.config.crop.output_size[0]
                        else cv2.INTER_LINEAR
                    ),
                )
                landmarks: Landmarks = {}
                if landmarker is not None:
                    if transformacion_anterior is not None:
                        smoother.reproyectar(transformacion_anterior, conditioner.transform)
                    landmarks = smoother.apply(
                        self._detect_with_retry(
                            landmarker, analysis_frame, timestamp_ms
                        )
                    )
                    transformacion_anterior = conditioner.transform
                if not self.config.face.enabled:
                    landmarks.pop("face", None)
                conditioner.set_landmarks(landmarks, frame_index=index)
                groups = self._to_keypoints(landmarks)
                detection = DetectionFlags(
                    **{group: bool(groups.get(group)) for group in GROUP_NAMES}
                )
                if (
                    face_cascade is not None
                    and processed % 15 == 0
                    and self._count_faces(conditioned, face_cascade) > 1
                ):
                    ambiguous = True
                frames.append(
                    AnalyzedFrame(
                        frame_index=index,
                        timestamp_ms=timestamp_ms,
                        scores=scores,
                        histogram_vector=vector,
                        groups=groups,
                        detection=detection,
                    )
                )
                processed += 1
                index += 1

            if processed == 0:
                raise UnreadableVideoError(
                    f"sin_cuadros_legibles: el video {sample.video_path} no contiene "
                    "cuadros decodificables."
                )
            if ambiguous:
                logger.warning(
                    "Ambigüedad en %s: se detectaron varias personas; se conserva la "
                    "persona principal.",
                    sample.sample_id,
                )
            coverage_by_group = self._group_coverage_by_group(frames)
            coverage = self._group_coverage(frames, coverage_by_group)
            person_presence = self._person_presence(frames)
            modes = [str(item.get("mode")) for item in transforms]
            if "adaptive_signer" in modes:
                framing_method = "adaptive_signer"
            elif "full_frame_fallback" in modes:
                framing_method = "full_frame_fallback"
            else:
                framing_method = "legacy_center"
            fallback_frames = sum(
                1 for mode in modes if mode == "full_frame_fallback"
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return AnalysisResult(
                sample=sample,
                frames=frames,
                frames_processed=processed,
                elapsed_ms=elapsed_ms,
                width=width,
                height=height,
                fps=fps,
                duration_ms=max(
                    sample.duration_ms, frame_count / max(fps, 1e-9) * 1000.0
                ),
                group_coverage=coverage,
                group_coverage_by_group=coverage_by_group,
                rotation=rotation,
                mirror=self.config.mirror,
                ambiguous_person=ambiguous,
                analysis_fps=(fps / skip),
                frame_stride=skip,
                person_presence=person_presence,
                conditioned_frames=conditioned_frames,
                transforms=transforms,
                framing_method=framing_method,
                fallback_frames=fallback_frames,
            )
        finally:
            capture.release()
            if landmarker is not None:
                landmarker.close()
            if conditioner is not None:
                conditioner.close()

    @staticmethod
    def _scores(
        frame: np.ndarray,
        previous_gray: np.ndarray | None,
        bins: int,
    ) -> tuple[ScoreSet, list[float], np.ndarray]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        motion = 0.0
        if previous_gray is not None:
            motion = float(np.mean(np.abs(small.astype(np.float32) - previous_gray))) / 255.0
        quality = float(np.var(cv2.Laplacian(gray, cv2.CV_64F)))
        quality = float(min(1.0, quality / 1000.0))
        histogram = cv2.calcHist([gray], [0], None, [bins], [0, 256]).flatten()
        total = float(histogram.sum()) or 1.0
        vector = (histogram / total).tolist()
        entropy = 0.0
        for probability in vector:
            if probability > 0:
                entropy -= probability * float(np.log(probability))
        max_entropy = float(np.log(bins)) or 1.0
        entropy_score = float(min(1.0, entropy / max_entropy))
        return (
            ScoreSet(motion=motion, quality=quality, histogram=entropy_score),
            vector,
            small.astype(np.float32),
        )

    @staticmethod
    def _to_keypoints(landmarks: Landmarks) -> dict[str, list[Keypoint3D]]:
        groups: dict[str, list[Keypoint3D]] = {}
        for group in GROUP_NAMES:
            items = landmarks.get(group, [])
            points: list[Keypoint3D] = []
            for position, item in enumerate(items):
                world = None
                if item.world is not None:
                    from ..records import WorldPoint

                    world = WorldPoint(
                        x=float(item.world["x"]),
                        y=float(item.world["y"]),
                        z=float(item.world["z"]),
                    )
                raw_x = float(item.x)
                raw_y = float(item.y)
                out_of_frame = not (
                    0.0 <= raw_x <= 1.0 and 0.0 <= raw_y <= 1.0
                )
                visibility = min(1.0, max(0.0, float(item.visibility)))
                presence = (
                    min(1.0, max(0.0, float(item.presence)))
                    if item.presence is not None
                    else None
                )
                if out_of_frame:
                    # Un punto fuera del encuadre no es utilizable: se marca de
                    # forma explícita en lugar de recortar x/y en silencio.
                    if presence is not None:
                        presence = 0.0
                    else:
                        visibility = 0.0
                points.append(
                    Keypoint3D(
                        id=position,
                        name=item.name,
                        x=min(1.0, max(0.0, raw_x)),
                        y=min(1.0, max(0.0, raw_y)),
                        z=float(item.z),
                        visibility=visibility,
                        presence=presence,
                        world=world,
                        out_of_frame=out_of_frame,
                    )
                )
            groups[group] = points
        return groups

    @staticmethod
    def _group_coverage_by_group(frames: list[AnalyzedFrame]) -> dict[str, float]:
        """Cobertura observada por grupo sobre los frames evaluados."""

        if not frames:
            return {}
        return {
            group: sum(1 for frame in frames if getattr(frame.detection, group))
            / len(frames)
            for group in GROUP_NAMES
        }

    @staticmethod
    def _group_coverage(
        frames: list[AnalyzedFrame],
        ratios: dict[str, float] | None = None,
    ) -> float | None:
        """Frames con torso/brazos y ambas manos presentes / frames evaluables (SC-002)."""

        if not frames:
            return None
        ratios = ratios or VideoAnalyzer._group_coverage_by_group(frames)
        logger.debug(
            "Cobertura por grupo: pose=%.2f face=%.2f left_hand=%.2f right_hand=%.2f",
            ratios["pose"],
            ratios["face"],
            ratios["left_hand"],
            ratios["right_hand"],
        )
        required = ("pose", "left_hand", "right_hand")
        complete = sum(
            1
            for frame in frames
            if all(getattr(frame.detection, group) for group in required)
        )
        return complete / len(frames)

    @staticmethod
    def _person_presence(frames: list[AnalyzedFrame]) -> float | None:
        """Visibilidad media de la pose en frames con persona detectada."""

        values = [
            sum(point.visibility for point in frame.groups.get("pose", []))
            / len(frame.groups["pose"])
            for frame in frames
            if frame.groups.get("pose")
        ]
        return sum(values) / len(values) if values else None

    @staticmethod
    def _face_cascade():
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            return None if cascade.empty() else cascade
        except (AttributeError, cv2.error):  # pragma: no cover - depende del entorno
            return None

    @staticmethod
    def _count_faces(frame: np.ndarray, cascade) -> int:
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            height, width = gray.shape[:2]
            scale = 320.0 / max(height, width)
            if scale < 1.0:
                gray = cv2.resize(gray, (int(width * scale), int(height * scale)))
            gray = cv2.equalizeHist(gray)
            faces = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24)
            )
            return len(faces)
        except cv2.error:  # pragma: no cover - depende del entorno
            return 0
