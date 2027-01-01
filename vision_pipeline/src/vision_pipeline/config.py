"""Configuración tipada del pipeline.

Todos los paths del JSON se resuelven relativos al directorio desde el que se
ejecuta el comando (CWD), igual que hace OpenCV con los archivos de video.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["file", "camera"] = "file"
    path: str | None = None
    index: int = 0
    target_fps: float | None = None
    max_frames: int | None = None

    @model_validator(mode="after")
    def _validate_source(self) -> SourceConfig:
        if self.type == "file" and not self.path:
            raise ValueError("source.path es obligatorio cuando source.type='file'")
        if self.target_fps is not None and self.target_fps <= 0:
            raise ValueError("source.target_fps debe ser > 0")
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("source.max_frames debe ser > 0")
        return self


class CropConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["center", "rect"] = "center"
    rect: tuple[int, int, int, int] | None = None
    aspect: str | None = None
    output_size: tuple[int, int] = (640, 640)
    letterbox: bool = True
    adaptive_margin: float = 0.15
    adaptive_smoothing: float = 0.25
    vertical_pad_max_px: int = 30

    @model_validator(mode="after")
    def _validate_crop(self) -> CropConfig:
        width, height = self.output_size
        if width <= 0 or height <= 0:
            raise ValueError("crop.output_size debe ser [ancho>0, alto>0]")
        if self.mode == "rect":
            if self.rect is None:
                raise ValueError("crop.rect es obligatorio cuando crop.mode='rect'")
            _, _, w, h = self.rect
            if w <= 0 or h <= 0:
                raise ValueError("crop.rect debe tener ancho y alto > 0")
        if not 0.0 <= self.adaptive_margin <= 1.0:
            raise ValueError("crop.adaptive_margin debe estar en [0, 1]")
        if not 0.0 < self.adaptive_smoothing <= 1.0:
            raise ValueError("crop.adaptive_smoothing debe estar en (0, 1]")
        if self.vertical_pad_max_px < 0:
            raise ValueError("crop.vertical_pad_max_px debe ser >= 0")
        return self


class MaskConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["ellipse", "pose_bbox", "selfie_segmenter"] = "ellipse"
    model_path: str = "models/selfie_segmenter.tflite"
    auto_download: bool = True
    every_n: int = 2
    smoothing: float = 0.5
    feather: int = 7
    ellipse: tuple[float, float, float, float] = (0.5, 0.5, 0.35, 0.45)
    expand: float = 0.15

    @model_validator(mode="after")
    def _validate_mask(self) -> MaskConfig:
        if self.every_n < 1:
            raise ValueError("mask.every_n debe ser >= 1")
        if not 0.0 <= self.smoothing < 1.0:
            raise ValueError("mask.smoothing debe estar en [0, 1)")
        if self.feather < 0:
            raise ValueError("mask.feather debe ser >= 0")
        if len(self.ellipse) != 4:
            raise ValueError("mask.ellipse debe ser [cx, cy, rx, ry]")
        if not 0.0 <= self.expand <= 2.0:
            raise ValueError("mask.expand debe estar en [0, 2]")
        return self


class LandmarksConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    model: Literal["pose", "holistic"] = "pose"
    analysis_size: tuple[int, int] = (256, 256)
    smoothing: float = 0.5
    model_path: str = "models/pose_landmarker_lite.task"
    auto_download: bool = True
    min_face_detection_confidence: float = 0.5
    min_face_landmarks_confidence: float = 0.5
    min_pose_detection_confidence: float = 0.5
    min_pose_landmarks_confidence: float = 0.5
    min_hand_landmarks_confidence: float = 0.5

    @model_validator(mode="after")
    def _validate_landmarks(self) -> LandmarksConfig:
        width, height = self.analysis_size
        if width <= 0 or height <= 0:
            raise ValueError("landmarks.analysis_size debe ser [ancho>0, alto>0]")
        if not 0.0 <= self.smoothing < 1.0:
            raise ValueError("landmarks.smoothing debe estar en [0, 1)")
        for name in (
            "min_face_detection_confidence",
            "min_face_landmarks_confidence",
            "min_pose_detection_confidence",
            "min_pose_landmarks_confidence",
            "min_hand_landmarks_confidence",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"landmarks.{name} debe estar en [0, 1]")
        return self


class FilterConfig(BaseModel):
    """Configuración genérica de un filtro.

    Cada filtro declara sus propios parámetros; los campos desconocidos se
    conservan en ``model_extra`` para que añadir un filtro no obligue a tocar
    el esquema global.
    """

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    name: str
    enabled: bool = True

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})

