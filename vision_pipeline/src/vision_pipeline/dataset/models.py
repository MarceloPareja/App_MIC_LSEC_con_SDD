"""Modelos Pydantic de datos del dataset (contratos ``schema_version = 1.1``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..records import WorldPoint

VariantName = Literal["uniform", "motion", "quality", "histogram"]
SubsetName = Literal["lexical_level", "fruits_subset"]
Status = Literal["ok", "partial", "failed"]
LabelSource = Literal["manifest", "folder"]
SourceOrientation = Literal["landscape", "portrait", "other"]
FramingMethod = Literal["adaptive_signer", "full_frame_fallback", "legacy_center"]
RotationDegrees = Literal[0, 90, 180, 270]

SLUG_PATTERN = re.compile(r"^[a-z0-9_-]+$")
SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")
COVERAGE_THRESHOLD = 0.9


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ManifestEntry(_Base):
    """Fila normalizada del manifiesto léxico."""

    sample_id: str
    subset: Literal["lexical_level"] = "lexical_level"
    package_root: Path
    video_path: Path
    label: str = ""
    label_raw: str | None = None
    label_source: Literal["manifest"] = "manifest"
    split: str | None = None
    status: str = "ok"
    video_sha256: str | None = None
    duration_ms: float | None = None
    manifest_path: Path | None = None

    @field_validator("sample_id")
    @classmethod
    def _validate_sample_id(cls, value: str) -> str:
        if not re.fullmatch(r"vb_\d{6}", value):
            raise ValueError(f"sample_id léxico inválido: {value!r} (esperado vb_NNNNNN)")
        return value

    @field_validator("video_sha256")
    @classmethod
    def _validate_sha256(cls, value: str | None) -> str | None:
        if value in (None, ""):
            return None
        if not SHA256_PATTERN.fullmatch(value):
            raise ValueError("video_sha256 debe ser 64 caracteres hexadecimales")
        return value


class FruitVideo(_Base):
    """Video de ``LSecFruits_subset`` cuya carpeta aporta la etiqueta."""

    video_path: Path
    folder_label: str
    label: str
    label_source: Literal["folder"] = "folder"
    video_sha256: str | None = None

    @model_validator(mode="after")
    def _validate(self) -> FruitVideo:
        if not self.folder_label.strip():
            raise ValueError("folder_label no puede estar vacío")
        if not self.label.strip():
            raise ValueError("label no puede estar vacío")
        return self


class SampleRef(_Base):
    """Unidad de trabajo del builder (un video = una muestra)."""

    sample_id: str
    subset: SubsetName
    class_label: str
    class_slug: str
    video_path: Path
    label_source: LabelSource
    manifest: ManifestEntry | None = None
    origin: Literal["full_video"] = "full_video"
    duration_ms: float
    split: str | None = None

    @model_validator(mode="after")
    def _validate(self) -> SampleRef:
        if not self.sample_id.strip():
            raise ValueError("sample_id no puede estar vacío")
        if not self.class_label.strip():
            raise ValueError("class_label no puede estar vacío")
        if not SLUG_PATTERN.fullmatch(self.class_slug):
            raise ValueError(f"class_slug inválido: {self.class_slug!r}")
        if self.duration_ms <= 0:
            raise ValueError("duration_ms debe ser > 0")
        if self.subset == "fruits_subset" and self.label_source != "folder":
            raise ValueError("fruits_subset requiere label_source='folder'")
        if self.subset == "lexical_level" and self.label_source != "manifest":
            raise ValueError("lexical_level requiere label_source='manifest'")
        return self


class Keypoint3D(_Base):
    id: int = Field(ge=0)
    name: str = Field(min_length=1)
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    z: float
    visibility: float = Field(default=1.0, ge=0.0, le=1.0)
    presence: float | None = Field(default=None, ge=0.0, le=1.0)
    world: WorldPoint | None = None
    out_of_frame: bool = False


class ScoreSet(_Base):
    motion: float | None = Field(default=None, ge=0.0, le=1.0)
    quality: float | None = Field(default=None, ge=0.0, le=1.0)
    histogram: float | None = Field(default=None, ge=0.0, le=1.0)


class DetectionFlags(_Base):
    pose: bool = False
    face: bool = False
    left_hand: bool = False
    right_hand: bool = False


class FrameKeypoints(_Base):
    frame_index: int = Field(ge=0)
    timestamp_ms: float = Field(ge=0.0)
    image: str | None = None
    groups: dict[str, list[Keypoint3D]] = Field(default_factory=dict)
    scores: ScoreSet = Field(default_factory=ScoreSet)
    detection: DetectionFlags = Field(default_factory=DetectionFlags)

    @model_validator(mode="after")
    def _validate_groups(self) -> FrameKeypoints:
        for group in ("pose", "face", "left_hand", "right_hand"):
            self.groups.setdefault(group, [])
        return self


class VariantOutput(_Base):
    variant: VariantName
    target_frames: int = Field(ge=10, le=15)
    frames: list[FrameKeypoints] = Field(default_factory=list)
    status: Status = "ok"
    error: str | None = None

    @model_validator(mode="after")
    def _validate_frames(self) -> VariantOutput:
        indices = [frame.frame_index for frame in self.frames]
        if len(indices) != len(set(indices)):
            raise ValueError("frames contiene frame_index repetidos")
        if indices != sorted(indices):
            raise ValueError("frames debe estar ordenado por frame_index")
        if self.status == "ok" and not (10 <= len(self.frames) <= 15):
            raise ValueError("una variante 'ok' debe tener entre 10 y 15 frames")
        if self.status == "failed" and not (self.error or "").strip():
            raise ValueError("una variante 'failed' debe declarar error")
        return self


class VideoInfo(_Base):
    path: str
    sha256: str | None = None
    duration_ms: float = Field(gt=0)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    fps: float = Field(gt=0)


class SourceRef(_Base):
    manifest_path: str | None = None
    folder_path: str | None = None


class TransformRecord(_Base):
    """Transformación de encuadre aplicada a un cuadro fuente ya orientado."""

    frame_index: int = Field(ge=0)
    timestamp_ms: float = Field(ge=0.0)
    crop_rect: list[int] = Field(min_length=4, max_length=4)
    output_size: list[int] = Field(min_length=2, max_length=2)
    scale: float = Field(gt=0.0)
    pad: list[int] = Field(min_length=2, max_length=2)
    source_landmarks_frame: int | None = Field(default=None, ge=0)
    mode: FramingMethod

    @field_validator("crop_rect")
    @classmethod
    def _validate_rect(cls, value: list[int]) -> list[int]:
        x, y, width, height = value
        if x < 0 or y < 0:
            raise ValueError("crop_rect debe tener x e y no negativos")
        if width <= 0 or height <= 0:
            raise ValueError("crop_rect debe tener ancho y alto positivos")
        return value

    @field_validator("output_size")
    @classmethod
    def _validate_dimensions(cls, value: list[int]) -> list[int]:
        if any(item <= 0 for item in value):
            raise ValueError("output_size debe contener enteros positivos")
        return value

    @field_validator("pad")
    @classmethod
    def _validate_pad(cls, value: list[int]) -> list[int]:
        if any(item < 0 for item in value):
            raise ValueError("pad debe contener enteros no negativos")
        return value

    @model_validator(mode="after")
    def _validate_landmarks_frame(self) -> TransformRecord:
        if (
            self.source_landmarks_frame is not None
            and self.source_landmarks_frame > self.frame_index
        ):
            raise ValueError(
                "source_landmarks_frame no puede ser posterior al cuadro transformado"
            )
        return self


class FramingInfo(_Base):
    """Registro de encuadre de la muestra (``preprocess.framing`` en metadata 1.1)."""

    source_orientation: SourceOrientation
    rotation_degrees: RotationDegrees
    source_aspect: float = Field(gt=0.0)
    source_size: list[int] = Field(min_length=2, max_length=2)
    output_size: list[int] = Field(min_length=2, max_length=2)
    method: FramingMethod
    fallback_frames: int = Field(ge=0)
    transforms: list[TransformRecord] = Field(default_factory=list)

    @field_validator("source_size", "output_size")
    @classmethod
    def _validate_dimensions(cls, value: list[int]) -> list[int]:
        if any(item <= 0 for item in value):
            raise ValueError("Las dimensiones deben ser enteros positivos")
        return value

    @model_validator(mode="after")
    def _validate_transforms(self) -> FramingInfo:
        source_width, source_height = self.source_size
        previous_index = -1
        previous_timestamp = -1.0
        for transform in self.transforms:
            if transform.frame_index <= previous_index:
                raise ValueError("transforms debe estar ordenado por frame_index")
            if transform.timestamp_ms < previous_timestamp:
                raise ValueError("timestamp_ms debe ser monotónico no decreciente")
            previous_index = transform.frame_index
            previous_timestamp = transform.timestamp_ms
            x, y, width, height = transform.crop_rect
            if x + width > source_width or y + height > source_height:
                raise ValueError(
                    "crop_rect debe quedar dentro de source_size"
                )
            if transform.output_size != self.output_size:
                raise ValueError("output_size del transformado no coincide con el registro")
        return self


class PreprocessInfo(_Base):
    filters: list[str] = Field(default_factory=list)
    output_size: list[int] = Field(min_length=2, max_length=2)
    grayscale: bool = False
    framing: FramingInfo


class SamplingInfo(_Base):
    strategy: VariantName
    target_frames: int = Field(ge=10, le=15)
    params: dict[str, object] = Field(default_factory=dict)


class ArtifactsInfo(_Base):
    processed_video: str
    frames_dir: str


class MetricInfo(_Base):
    frames_processed: int = Field(ge=0)
    keyframes_selected: int = Field(ge=0)
    elapsed_ms: float = Field(ge=0.0)
    group_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    group_coverage_by_group: dict[str, float] = Field(default_factory=dict)
    coverage_threshold: float = Field(default=COVERAGE_THRESHOLD, ge=0.0, le=1.0)
    person_presence: float | None = Field(default=None, ge=0.0, le=1.0)
    analysis_fps: float | None = Field(default=None, gt=0.0)
    frame_stride: int | None = Field(default=None, ge=1)


class SampleMetadata(_Base):
    schema_version: Literal["1.1"] = "1.1"
    sample_id: str
    subset: SubsetName
    class_label: str = Field(min_length=1)
    class_slug: str
    label_source: LabelSource
    split: str | None = None
    variant: VariantName
    origin: Literal["full_video"] = "full_video"
    video: VideoInfo
    source: SourceRef = Field(default_factory=SourceRef)
    preprocess: PreprocessInfo
    sampling: SamplingInfo
    artifacts: ArtifactsInfo
    frames_written: int = Field(ge=0)
    metrics: MetricInfo
    created_at: str
    status: Status
    error: str | None = None
    ambiguous_person: bool = False
    dominant_person: Literal["mediapipe_primary"] | None = None


class MissingEntry(_Base):
    sample_id: str | None = None
    video_path: Path
    subset: SubsetName
    reason: Literal[
        "not_found", "unreadable", "status_not_ok", "unlabeled", "unsupported_format"
    ]


class DatasetInventory(_Base):
    lexical_level: list[SampleRef] = Field(default_factory=list)
    fruits_subset: list[SampleRef] = Field(default_factory=list)
    missing: list[MissingEntry] = Field(default_factory=list)
    manifest_found: Path | None = None


class SummaryMetrics(_Base):
    frames_processed: int = Field(ge=0)
    keyframes_selected: int = Field(ge=0)
    elapsed_ms: float = Field(ge=0.0)
    group_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    group_coverage_by_group: dict[str, float] = Field(default_factory=dict)
    coverage_threshold: float = Field(default=COVERAGE_THRESHOLD, ge=0.0, le=1.0)


class SubsetSummary(_Base):
    samples_processed: int = Field(ge=0)
    samples_failed: int = Field(ge=0)
    samples_missing: int = Field(default=0, ge=0)
    samples_unlabeled: int = Field(default=0, ge=0)
    missing_reasons: dict[str, int] = Field(default_factory=dict)
    failure_reasons: dict[str, int] = Field(default_factory=dict)


class DatasetSummary(_Base):
    lexical_videos: int = Field(ge=0)
    fruits_videos: int = Field(ge=0)
    missing_videos: int = Field(ge=0)
    samples: int = Field(ge=0)
    variants_ok: int = Field(ge=0)
    variants_partial: int = Field(ge=0)
    variants_failed: int = Field(ge=0)
    metrics: SummaryMetrics
    by_subset: dict[str, SubsetSummary] | None = None


class IndexEntry(_Base):
    sample_id: str
    subset: SubsetName
    class_label: str
    variant: VariantName
    status: Status
    frames_count: int | None = Field(default=None, ge=0)
    keypoints_path: str | None = None
    metadata_path: str | None = None
    processed_video_path: str | None = None
    error: str | None = None
