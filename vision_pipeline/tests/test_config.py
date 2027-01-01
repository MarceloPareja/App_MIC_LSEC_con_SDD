from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from vision_pipeline.config import CropConfig, FilterConfig, SourceConfig
from vision_pipeline.dataset.config import load_dataset_config
from vision_pipeline.render import load_skeleton_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_load_dataset_config_compartida() -> None:
    config = load_dataset_config(PROJECT_ROOT / "config" / "dataset.json")
    assert config.crop.output_size == (640, 640)
    assert config.crop.vertical_pad_max_px == 30
    assert config.landmarks.analysis_size == (480, 480)
    assert config.landmarks.model == "holistic"
    assert config.filters[0].name == "gaussian"


def test_crop_config_vertical_pad_max_px_validacion() -> None:
    por_defecto = CropConfig()
    assert por_defecto.vertical_pad_max_px == 30
    cero = CropConfig(vertical_pad_max_px=0)
    assert cero.vertical_pad_max_px == 0
    with pytest.raises(ValidationError):
        CropConfig(vertical_pad_max_px=-1)


def test_dataset_config_analysis_size_predeterminado_480() -> None:
    from vision_pipeline.dataset.config import DatasetConfig

    omitido = DatasetConfig()
    assert omitido.landmarks.analysis_size == (480, 480)
    assert omitido.landmarks.model == "holistic"

    parcial = DatasetConfig.model_validate(
        {"landmarks": {"model": "holistic", "smoothing": 0.25}}
    )
    assert parcial.landmarks.analysis_size == (480, 480)
    assert parcial.landmarks.smoothing == 0.25

    explicito = DatasetConfig.model_validate(
        {"landmarks": {"model": "holistic", "analysis_size": [320, 320]}}
    )
    assert explicito.landmarks.analysis_size == (320, 320)


def test_filter_extra_params() -> None:
    config = FilterConfig(name="custom", sigma=4, target="person")
    assert config.params == {"sigma": 4, "target": "person"}


def test_source_file_requires_path() -> None:
    with pytest.raises(ValidationError):
        SourceConfig(type="file")


def test_load_skeleton_configs() -> None:
    pose = load_skeleton_config(PROJECT_ROOT / "config" / "skeleton" / "pose_default.json")
    assert "nose" in pose.all_points()
    hands = load_skeleton_config(PROJECT_ROOT / "config" / "skeleton" / "hands_lsec.json")
    assert "left_hand_20" in hands.all_points()


def test_skeleton_rejects_unknown_names(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        '{"version": 1, "source": "pose", "points": {"base": ["not_a_landmark"]}}',
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_skeleton_config(path)
