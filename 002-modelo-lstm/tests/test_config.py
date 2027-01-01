"""Pruebas de la configuración Pydantic."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from modelo_lstm.config import (
    ConfiguracionAumentacion,
    ConfiguracionCache,
    ConfiguracionEvaluacion,
    ConfiguracionExportacion,
    ConfiguracionKeypoints,
    ConfiguracionModelo,
    DatasetConfig,
    TrainConfig,
)


def test_dataset_config_defaults() -> None:
    config = DatasetConfig()
    assert config.dataset_root == Path("../dataset_out")
    assert config.variant == "all"
    assert config.selected_variants() is None
    assert config.max_frames == 15
    assert config.image_size == (224, 224)
    assert config.k_folds == 3
    assert config.min_videos_por_clase == 2
    assert set(config.split_ratios) == {"train", "val", "test"}


def test_dataset_config_accepts_any_variant() -> None:
    assert DatasetConfig(variant="motion").selected_variants() == ["motion"]
    assert DatasetConfig(variant="uniform, motion , quality").selected_variants() == [
        "uniform",
        "motion",
        "quality",
    ]
    assert DatasetConfig(variant="*").variant == "all"
    assert DatasetConfig(variant="espejado_horizontal+rotacion_ligera").selected_variants() == [
        "espejado_horizontal+rotacion_ligera"
    ]


def test_blank_variant_rejected() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(variant="   ")


def test_invalid_max_frames() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(max_frames=5)


def test_invalid_image_size() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(image_size=(32, 32))


def test_empty_subsets_rejected() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(subsets=[])


def test_ratios_must_sum_one() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(split_ratios={"train": 0.5, "val": 0.2, "test": 0.2})


def test_train_config_from_file(tmp_path: Path) -> None:
    path = tmp_path / "train.json"
    path.write_text(
        '{"dataset_root": "data", "epochs": 3, "batch_size": 4, "image_size": [64, 64],'
        ' "max_frames": 10}',
        encoding="utf-8",
    )
    config = TrainConfig.from_file(path)
    assert config.epochs == 3
    assert config.batch_size == 4
    assert config.max_frames == 10


def test_train_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({"unknown": True})


def test_blank_run_name_rejected() -> None:
    with pytest.raises(ValidationError):
        TrainConfig(run_name="  ")


def test_k_folds_validation() -> None:
    assert DatasetConfig(k_folds=3).k_folds == 3
    assert DatasetConfig(k_folds=4).k_folds == 4
    with pytest.raises(ValidationError, match="3 o 4"):
        DatasetConfig(k_folds=2)
    with pytest.raises(ValidationError, match="3 o 4"):
        DatasetConfig(k_folds=5)


def test_min_videos_por_clase_validation() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(min_videos_por_clase=1)


def test_configuracion_aumentacion_defaults_and_rejects_espejado() -> None:
    cfg = ConfiguracionAumentacion()
    assert cfg.activa is True
    assert cfg.objetivo_por_clase == 4
    assert cfg.max_transformaciones == 2
    assert "espejado_horizontal" not in cfg.tecnicas
    assert len(cfg.tecnicas) == 5

    with pytest.raises(ValidationError, match="espejado_horizontal"):
        ConfiguracionAumentacion(tecnicas=["rotacion_ligera", "espejado_horizontal"])

    with pytest.raises(ValidationError):
        ConfiguracionAumentacion(objetivo_por_clase=1)

    with pytest.raises(ValidationError):
        ConfiguracionAumentacion(max_transformaciones=6)

    with pytest.raises(ValidationError):
        ConfiguracionAumentacion(angulo_max_grados=15.0)

    with pytest.raises(ValidationError):
        ConfiguracionAumentacion(ruido_imagen_sigma_max=0.3)

    with pytest.raises(ValidationError):
        ConfiguracionAumentacion(contraste_min=1.1, contraste_max=1.2)


def test_configuracion_cache_validation() -> None:
    cache = ConfiguracionCache()
    assert cache.activa is True
    assert cache.limite_memoria_mb == 1024
    with pytest.raises(ValidationError):
        ConfiguracionCache(limite_memoria_mb=8)


def test_configuracion_bistream_defaults_y_validaciones() -> None:
    cfg = TrainConfig()
    assert cfg.image_size == (224, 224)
    assert cfg.batch_size == 4
    assert cfg.modelo.backbone == "mobilenet_v3_small"
    assert cfg.modelo.backbone_weights == "imagenet"
    assert cfg.modelo.backbone_trainable_layers == 0
    assert cfg.modelo.visual_lstm_units == 128
    assert cfg.modelo.keypoints_projection_units == 128
    assert cfg.modelo.fusion_lstm_units == (128, 128)
    assert cfg.modelo.fusion_dropout == pytest.approx(0.3)
    assert cfg.modelo.classifier_units == 128
    assert cfg.modelo.classifier_dropout == pytest.approx(0.4)
    assert cfg.keypoints.forward_fill is True
    assert cfg.keypoints.umbral_confianza == pytest.approx(0.20)
    assert cfg.exportacion.tflite_cuantizacion == "fp16"
    assert cfg.exportacion.tolerancia_probabilidad == pytest.approx(0.02)
    assert cfg.evaluacion.generar_graficos is True
    assert cfg.evaluacion.umbral_indeterminado == pytest.approx(0.0)

    assert ConfiguracionModelo(backbone_weights=None, backbone_trainable_layers=5).backbone_weights is None
    with pytest.raises(ValidationError):
        ConfiguracionModelo(backbone_trainable_layers=-1)
    with pytest.raises(ValidationError):
        ConfiguracionKeypoints(umbral_confianza=1.5)
    with pytest.raises(ValidationError):
        ConfiguracionExportacion(tflite_cuantizacion="int4")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ConfiguracionEvaluacion(umbral_indeterminado=-0.1)


def test_train_config_repo_default_json_valido() -> None:
    repo_cfg = Path(__file__).resolve().parents[1] / "configs" / "train.json"
    cfg = TrainConfig.from_file(repo_cfg)
    assert cfg.image_size == (224, 224)
    assert cfg.batch_size == 8
    assert cfg.modelo.backbone_weights == "imagenet"
    assert cfg.keypoints.forward_fill is True
    assert cfg.keypoints.umbral_confianza == pytest.approx(0.20)
