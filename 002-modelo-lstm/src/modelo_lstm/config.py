"""Configuración validada con Pydantic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Subset = Literal["lexical_level", "fruits_subset"]
Variant = str
ALL_VARIANTS_TOKENS = frozenset({"all", "*"})


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetConfig(_Base):
    """Configuración de descubrimiento y splits."""

    dataset_root: Path = Path("../dataset_augmented")
    variant: Variant = "all"
    subsets: list[Subset] = Field(default_factory=lambda: ["lexical_level", "fruits_subset"])
    max_frames: int = Field(default=15, ge=10, le=15)
    image_size: tuple[int, int] = (128, 128)
    split_ratios: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.7, "val": 0.15, "test": 0.15}
    )
    seed: int = Field(default=42, ge=0)
    contexts_path: Path | None = None

    @field_validator("variant")
    @classmethod
    def _validate_variant(cls, value: str) -> str:
        items = [part.strip() for part in str(value).split(",") if part.strip()]
        if not items:
            raise ValueError("variant no puede estar vacío")
        if any(item.lower() in ALL_VARIANTS_TOKENS for item in items):
            return "all"
        return ",".join(dict.fromkeys(items))

    def selected_variants(self) -> list[str] | None:
        """Devuelve la lista de variantes solicitadas o ``None`` para aceptar todas."""

        if self.variant.lower() in ALL_VARIANTS_TOKENS:
            return None
        return [part.strip() for part in self.variant.split(",") if part.strip()]

    @field_validator("image_size")
    @classmethod
    def _validate_image_size(cls, value: tuple[int, int]) -> tuple[int, int]:
        if len(value) != 2 or any(int(v) < 64 for v in value):
            raise ValueError("image_size debe tener dos valores >= 64")
        return (int(value[0]), int(value[1]))

    @field_validator("subsets")
    @classmethod
    def _validate_subsets(cls, value: list[Subset]) -> list[Subset]:
        if not value:
            raise ValueError("subsets no puede estar vacío")
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def _validate_ratios(self) -> DatasetConfig:
        if set(self.split_ratios) != {"train", "val", "test"}:
            raise ValueError("split_ratios debe contener train, val y test")
        if any(v < 0 for v in self.split_ratios.values()):
            raise ValueError("split_ratios no puede tener valores negativos")
        total = sum(self.split_ratios.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split_ratios debe sumar 1.0 (actual: {total})")
        return self


class TrainConfig(DatasetConfig):
    """Configuración completa de entrenamiento."""

    batch_size: int = Field(default=8, ge=1)
    epochs: int = Field(default=30, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0)
    class_weight: bool = True
    glossary_snapshots: bool = False
    output_dir: Path = Path("artifacts")
    run_name: str = "lstm_cnn"

    @field_validator("run_name")
    @classmethod
    def _validate_run_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("run_name no puede estar vacío")
        return value.strip()

    @classmethod
    def from_file(cls, path: Path | str) -> TrainConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(payload)

    @classmethod
    def from_dataset_config(cls, config: DatasetConfig, **overrides: object) -> TrainConfig:
        payload = config.model_dump()
        payload.update(overrides)
        return cls.model_validate(payload)
