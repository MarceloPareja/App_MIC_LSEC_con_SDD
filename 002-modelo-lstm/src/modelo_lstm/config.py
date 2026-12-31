"""Configuración validada con Pydantic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Subset = Literal["lexical_level", "fruits_subset"]
Variant = str
ALL_VARIANTS_TOKENS = frozenset({"all", "*"})

TECNICAS_PERMITIDAS: tuple[str, ...] = (
    "rotacion_ligera",
    "traslacion",
    "escala",
    "ruido_gaussiano",
    "cambio_contraste",
)
TECNICAS_PROHIBIDAS: frozenset[str] = frozenset({"espejado_horizontal"})


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConfiguracionAumentacion(_Base):
    """Configuración del pool aleatorio de aumentación dirigida on-the-fly."""

    activa: bool = True
    objetivo_por_clase: int = Field(default=4, ge=2)
    max_transformaciones: int = Field(default=2, ge=1, le=5)
    tecnicas: list[str] = Field(default_factory=lambda: list(TECNICAS_PERMITIDAS))
    angulo_max_grados: float = Field(default=14.0, gt=0.0, lt=15.0)
    max_px_x: float = Field(default=15.0, gt=0.0, le=15.0)
    max_px_y: float = Field(default=15.0, gt=0.0, le=15.0)
    escala_min: float = Field(default=0.85, ge=0.85, le=1.0)
    escala_max: float = Field(default=1.15, ge=1.0, le=1.15)
    ruido_imagen_sigma_max: float = Field(default=0.05, gt=0.0, le=0.2)
    ruido_keypoints_sigma_max: float = Field(default=0.01, gt=0.0, le=0.05)
    contraste_min: float = Field(default=0.8, ge=0.1, le=1.0)
    contraste_max: float = Field(default=1.2, ge=1.0, le=2.0)

    @field_validator("tecnicas")
    @classmethod
    def _validar_tecnicas(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("tecnicas no puede estar vacío")
        normalizadas = [str(item).strip() for item in value if str(item).strip()]
        if len(normalizadas) != len(set(normalizadas)):
            raise ValueError("Las técnicas de aumentación no pueden repetirse")
        permitidas_dinamicas: set[str] = set(TECNICAS_PERMITIDAS)
        try:
            from . import aumentacion as _mod_aumentacion

            permitidas_dinamicas.update(_mod_aumentacion.REGISTRO_TECNICAS.keys())
        except Exception:
            pass
        for tecnica in normalizadas:
            if tecnica in TECNICAS_PROHIBIDAS:
                raise ValueError(
                    f"La técnica '{tecnica}' está excluida del pool de aumentación"
                )
            if tecnica not in permitidas_dinamicas:
                permitidas = ", ".join(sorted(permitidas_dinamicas))
                raise ValueError(
                    f"Técnica de aumentación no admitida: '{tecnica}'. Permitidas: {permitidas}"
                )
        return normalizadas

    @model_validator(mode="after")
    def _validar_rangos(self) -> ConfiguracionAumentacion:
        if self.escala_min > self.escala_max:
            raise ValueError("escala_min no puede ser mayor que escala_max")
        if self.contraste_min > self.contraste_max:
            raise ValueError("contraste_min no puede ser mayor que contraste_max")
        return self


class ConfiguracionCache(_Base):
    """Configuración de la caché en memoria para datos base."""

    activa: bool = True
    limite_memoria_mb: int = Field(default=1024, ge=16)


class ConfiguracionModelo(_Base):
    """Configuración de la arquitectura bi-stream MobileNetV3Small + Keypoints + LSTM."""

    backbone: Literal["mobilenet_v3_small"] = "mobilenet_v3_small"
    backbone_weights: Literal["imagenet"] | None = "imagenet"
    backbone_trainable_layers: int = Field(default=0, ge=0)
    visual_lstm_units: int = Field(default=128, ge=8)
    keypoints_projection_units: int = Field(default=128, ge=8)
    fusion_lstm_units: tuple[int, int] = (128, 128)
    fusion_dropout: float = Field(default=0.3, ge=0.0, lt=1.0)
    classifier_units: int = Field(default=128, ge=8)
    classifier_dropout: float = Field(default=0.4, ge=0.0, lt=1.0)

    @field_validator("fusion_lstm_units")
    @classmethod
    def _validar_fusion_lstm_units(cls, value: tuple[int, int]) -> tuple[int, int]:
        if len(value) != 2 or any(int(v) < 8 for v in value):
            raise ValueError("fusion_lstm_units debe tener dos valores >= 8")
        return (int(value[0]), int(value[1]))


class ConfiguracionKeypoints(_Base):
    """Configuración de relleno temporal y filtrado de keypoints en 002-modelo-lstm."""

    forward_fill: bool = True
    umbral_confianza: float = Field(default=0.20, ge=0.0, le=1.0)


class ConfiguracionExportacion(_Base):
    """Configuración de exportación dual (.keras para nube y .tflite para móvil)."""

    exportar_tflite_al_finalizar: bool = False
    tflite_cuantizacion: Literal["fp16", "fp32", "dynamic"] = "fp16"
    tolerancia_probabilidad: float = Field(default=0.02, gt=0.0, le=1.0)


class ConfiguracionEvaluacion(_Base):
    """Configuración de estadísticas extendidas y gráficos PNG de evaluación."""

    generar_graficos: bool = True
    umbral_indeterminado: float = Field(default=0.0, ge=0.0, le=1.0)


class DatasetConfig(_Base):
    """Configuración de descubrimiento, particionado k-fold y splits."""

    dataset_root: Path = Path("../dataset_out")
    variant: Variant = "all"
    subsets: list[Subset] = Field(default_factory=lambda: ["lexical_level", "fruits_subset"])
    max_frames: int = Field(default=15, ge=10, le=15)
    image_size: tuple[int, int] = (224, 224)
    k_folds: int = 3
    min_videos_por_clase: int = Field(default=2, ge=2)
    split_ratios: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.7, "val": 0.15, "test": 0.15}
    )
    seed: int = Field(default=42, ge=0)
    contexts_path: Path | None = None

    @field_validator("k_folds")
    @classmethod
    def _validar_k_folds(cls, value: int) -> int:
        if value not in (3, 4):
            raise ValueError("k_folds debe ser 3 o 4")
        return int(value)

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

    batch_size: int = Field(default=4, ge=1)
    epochs: int = Field(default=30, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0)
    class_weight: bool = True
    glossary_snapshots: bool = False
    solo_pliegue: int | None = None
    modelo: ConfiguracionModelo = Field(default_factory=ConfiguracionModelo)
    keypoints: ConfiguracionKeypoints = Field(default_factory=ConfiguracionKeypoints)
    exportacion: ConfiguracionExportacion = Field(default_factory=ConfiguracionExportacion)
    evaluacion: ConfiguracionEvaluacion = Field(default_factory=ConfiguracionEvaluacion)
    aumentacion: ConfiguracionAumentacion = Field(default_factory=ConfiguracionAumentacion)
    cache: ConfiguracionCache = Field(default_factory=ConfiguracionCache)
    output_dir: Path = Path("artifacts")
    run_name: str = "bistream_mobilenet_lstm"

    @field_validator("run_name")
    @classmethod
    def _validate_run_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("run_name no puede estar vacío")
        return value.strip()

    @model_validator(mode="after")
    def _validar_solo_pliegue(self) -> TrainConfig:
        if self.solo_pliegue is not None and not (0 <= self.solo_pliegue < self.k_folds):
            raise ValueError(
                f"solo_pliegue debe estar entre 0 y {self.k_folds - 1} (recibido: {self.solo_pliegue})"
            )
        return self

    @classmethod
    def from_file(cls, path: Path | str) -> TrainConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(payload)

    @classmethod
    def from_dataset_config(cls, config: DatasetConfig, **overrides: object) -> TrainConfig:
        payload = config.model_dump()
        payload.update(overrides)
        return cls.model_validate(payload)
