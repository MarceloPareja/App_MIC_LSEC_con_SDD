"""Configuración tipada de la construcción del dataset (``config/dataset.json``)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..config import CropConfig, FilterConfig, LandmarksConfig, MaskConfig

VariantName = Literal["uniform", "motion", "quality", "histogram"]
VARIANTS: tuple[VariantName, ...] = ("uniform", "motion", "quality", "histogram")
VARIANT_CRITERIA: dict[VariantName, list[str]] = {
    "uniform": ["temporal_coverage"],
    "motion": ["max_mean_absolute_difference"],
    "quality": ["max_laplacian_variance"],
    "histogram": ["max_luminance_histogram_distance"],
}


class DatasetPathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: Path = Path("../dataset")
    output_root: Path = Path("../dataset_out")
    manifest_glob: str = (
        "lsec_lexical_level_1.0.0/lexical_level/manifests/lexical_level_manifest.csv"
    )
    fruits_root: str = "LSecFruits_subset/raw"
    video_extensions: list[str] = Field(default_factory=lambda: [".mp4", ".MP4"])
    resume: bool = True

    @model_validator(mode="after")
    def _validate(self) -> DatasetPathsConfig:
        if not str(self.manifest_glob).strip():
            raise ValueError("dataset.manifest_glob no puede estar vacío")
        if not str(self.fruits_root).strip():
            raise ValueError("dataset.fruits_root no puede estar vacío")
        if not self.video_extensions:
            raise ValueError("dataset.video_extensions no puede estar vacío")
        return self


class SamplingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_frames: int = Field(default=15, ge=10, le=15)
    strategies: list[VariantName] = Field(default_factory=lambda: list(VARIANTS))
    min_gap_frames: int = Field(default=2, ge=0)
    analysis_target_fps: float = Field(default=15.0, gt=0)
    analysis_max_frames: int = Field(default=40, ge=10)
    histogram_bins: int = Field(default=32, ge=2)

    @model_validator(mode="after")
    def _validate(self) -> SamplingConfig:
        if not self.strategies:
            raise ValueError("sampling.strategies no puede estar vacío")
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("sampling.strategies no puede contener repetidos")
        if self.analysis_max_frames < self.target_frames:
            raise ValueError(
                "sampling.analysis_max_frames debe ser >= sampling.target_frames"
            )
        return self


class FaceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True


class DebugConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    save_skeleton_video: bool = False


class DatasetLandmarksConfig(LandmarksConfig):
    """Configuración de landmarks para el dataset con análisis predeterminado en 480×480."""

    model: Literal["pose", "holistic"] = "holistic"
    analysis_size: tuple[int, int] = (480, 480)
    model_path: str = "models/holistic_landmarker.task"


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: DatasetPathsConfig = Field(default_factory=DatasetPathsConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    crop: CropConfig = Field(default_factory=CropConfig)
    mask: MaskConfig = Field(default_factory=MaskConfig)
    mirror: bool = False
    landmarks: DatasetLandmarksConfig = Field(default_factory=DatasetLandmarksConfig)
    filters: list[FilterConfig] = Field(default_factory=list)
    face: FaceConfig = Field(default_factory=FaceConfig)
    debug: DebugConfig = Field(default_factory=DebugConfig)

    @model_validator(mode="after")
    def _validate(self) -> DatasetConfig:
        if self.landmarks.model != "holistic":
            raise ValueError("landmarks.model debe ser 'holistic' para el dataset")
        for filter_config in self.filters:
            if not filter_config.name.strip():
                raise ValueError("filters[].name no puede estar vacío")
        width, height = self.crop.output_size
        if width <= 0 or height <= 0:
            raise ValueError("crop.output_size debe ser positivo")
        return self

    @property
    def filter_names(self) -> list[str]:
        return [item.name for item in self.filters if item.enabled]


def load_dataset_config(path: str | Path) -> DatasetConfig:
    """Carga y valida ``config/dataset.json``."""

    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"No existe el archivo de configuración: {config_path}")
    return DatasetConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
