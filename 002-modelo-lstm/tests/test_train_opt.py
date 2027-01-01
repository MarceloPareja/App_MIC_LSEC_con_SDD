"""Pruebas de optimización de entrenamiento: caché sin relecturas y validación única."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("tensorflow")

from conftest import create_dataset_out_fixture  # noqa: E402
from modelo_lstm.config import ConfiguracionAumentacion, ConfiguracionModelo, TrainConfig  # noqa: E402
from modelo_lstm.train import train  # noqa: E402


def test_entrenamiento_valida_una_vez_por_epoca_y_no_relee_disco(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = create_dataset_out_fixture(
        tmp_path / "dataset_out",
        class_counts={
            ("lexical_level", "clase_a"): 2,
            ("lexical_level", "clase_b"): 3,
            ("fruits_subset", "clase_c"): 4,
        },
        include_failed=False,
    )
    archivos_antes = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))

    import cv2

    lecturas_imread = 0
    imread_real = cv2.imread

    def imread_contado(*args, **kwargs):
        nonlocal lecturas_imread
        lecturas_imread += 1
        return imread_real(*args, **kwargs)

    monkeypatch.setattr(cv2, "imread", imread_contado)

    config = TrainConfig(
        dataset_root=root,
        image_size=(64, 64),
        max_frames=10,
        k_folds=3,
        solo_pliegue=0,
        batch_size=4,
        epochs=2,
        modelo=ConfiguracionModelo(backbone_weights=None),
        aumentacion=ConfiguracionAumentacion(objetivo_por_clase=4, max_transformaciones=2),
        output_dir=tmp_path / "artifacts",
        run_name="opt",
    )
    summary = train(config)
    run_dir = Path(summary["run_dir"])

    # 9 muestras * 10 frames = 90 lecturas totales en la primera pasada; 0 relecturas en época 2
    assert lecturas_imread == 90

    # dataset_out no debe haber sido modificado (SC-003)
    archivos_despues = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
    assert archivos_antes == archivos_despues

    # history.csv del pliegue 0 debe tener val_loss, val_macro_f1 y duracion_seg en ambas épocas
    history_text = (run_dir / "pliegue_0" / "history.csv").read_text(encoding="utf-8")
    lineas = [line for line in history_text.strip().splitlines() if line]
    assert len(lineas) == 3  # encabezado + 2 épocas
    assert "val_loss" in lineas[0]
    assert "val_macro_f1" in lineas[0]
    assert "duracion_seg" in lineas[0]

    # reporte_kfold.json debe registrar duracion_epocas_seg y pico_ram_mb
    reporte = json.loads((run_dir / "reporte_kfold.json").read_text(encoding="utf-8"))
    assert len(reporte["pliegues"]) == 1
    assert reporte["pliegues"][0]["estado"] == "completado"
    assert len(reporte["pliegues"][0]["duracion_epocas_seg"]) == 2
    assert reporte["pico_ram_mb"] is None or reporte["pico_ram_mb"] >= 0.0
    assert summary["validaciones_por_epoca"][0] == 1


def test_reproducibilidad_misma_semilla_en_kfold(tmp_path: Path) -> None:
    root = create_dataset_out_fixture(
        tmp_path / "dataset_out",
        class_counts={
            ("lexical_level", "clase_a"): 2,
            ("lexical_level", "clase_b"): 3,
            ("fruits_subset", "clase_c"): 3,
        },
        include_failed=False,
    )
    cfg_a = TrainConfig(
        dataset_root=root,
        image_size=(64, 64),
        max_frames=10,
        k_folds=3,
        solo_pliegue=0,
        batch_size=4,
        epochs=1,
        seed=42,
        modelo=ConfiguracionModelo(backbone_weights=None),
        aumentacion=ConfiguracionAumentacion(objetivo_por_clase=4, max_transformaciones=2),
        output_dir=tmp_path / "artifacts_a",
        run_name="repro_a",
    )
    cfg_b = cfg_a.model_copy(update={"output_dir": tmp_path / "artifacts_b", "run_name": "repro_b"})

    res_a = train(cfg_a)
    res_b = train(cfg_b)

    pliegues_a = json.loads((Path(res_a["run_dir"]) / "pliegues.json").read_text(encoding="utf-8"))
    pliegues_b = json.loads((Path(res_b["run_dir"]) / "pliegues.json").read_text(encoding="utf-8"))
    assert pliegues_a["pliegues"] == pliegues_b["pliegues"]
    assert abs(res_a["oof_macro_f1"] - res_b["oof_macro_f1"]) < 0.01


def test_class_weight_se_desactiva_cuando_aumentacion_esta_activa(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from modelo_lstm.dataset import SampleRecord
    from modelo_lstm.train import _resolver_class_weights

    muestras = [
        SampleRecord(
            sample_id="s1",
            source_sample_id="s1",
            subset="lexical_level",
            variant="uniform",
            class_label="a",
            class_slug="a",
            frames_dir=tmp_path,
            keypoints_path=tmp_path / "k.json",
        ),
        SampleRecord(
            sample_id="s2",
            source_sample_id="s2",
            subset="lexical_level",
            variant="uniform",
            class_label="b",
            class_slug="b",
            frames_dir=tmp_path,
            keypoints_path=tmp_path / "k.json",
        ),
        SampleRecord(
            sample_id="s3",
            source_sample_id="s3",
            subset="lexical_level",
            variant="uniform",
            class_label="b",
            class_slug="b",
            frames_dir=tmp_path,
            keypoints_path=tmp_path / "k.json",
        ),
    ]
    class_to_index = {"a": 0, "b": 1}

    cfg_con_aug = TrainConfig(
        dataset_root=tmp_path,
        class_weight=True,
        aumentacion=ConfiguracionAumentacion(activa=True, objetivo_por_clase=4),
    )
    with caplog.at_level("WARNING"):
        assert _resolver_class_weights(muestras, class_to_index, cfg_con_aug) is None
    assert "Se desactiva class_weight" in caplog.text

    cfg_sin_aug = TrainConfig(
        dataset_root=tmp_path,
        class_weight=True,
        aumentacion=ConfiguracionAumentacion(activa=False),
    )
    pesos = _resolver_class_weights(muestras, class_to_index, cfg_sin_aug)
    assert pesos is not None
    assert pesos[0] > pesos[1]

    cfg_sin_cw = TrainConfig(
        dataset_root=tmp_path,
        class_weight=False,
        aumentacion=ConfiguracionAumentacion(activa=False),
    )
    assert _resolver_class_weights(muestras, class_to_index, cfg_sin_cw) is None
