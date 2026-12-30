"""Prueba smoke de punta a punta con TensorFlow sobre el fixture k-fold."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

pytest.importorskip("tensorflow")

from conftest import create_dataset_out_fixture  # noqa: E402
from modelo_lstm.cli import main  # noqa: E402
from modelo_lstm.config import (  # noqa: E402
    ConfiguracionAumentacion,
    ConfiguracionModelo,
    TrainConfig,
)
from modelo_lstm.evaluate import evaluate  # noqa: E402
from modelo_lstm.export import exportar_tflite  # noqa: E402
from modelo_lstm.graficos import NOMBRES_GRAFICOS  # noqa: E402
from modelo_lstm.predict import predict_sample  # noqa: E402
from modelo_lstm.train import train  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_012 = REPO_ROOT / "specs" / "012-optimizacion-lstm-kfold" / "contracts"


@pytest.fixture
def train_config(tmp_path: Path) -> TrainConfig:
    root = create_dataset_out_fixture(
        tmp_path / "dataset_out",
        class_counts={
            ("lexical_level", "clase_unica"): 1,
            ("lexical_level", "comprar_comida"): 2,
            ("lexical_level", "pedir_ayuda"): 3,
            ("fruits_subset", "manzana_roja"): 3,
        },
        frames=10,
        include_failed=True,
    )
    return TrainConfig(
        dataset_root=root,
        image_size=(64, 64),
        max_frames=10,
        k_folds=3,
        batch_size=4,
        epochs=1,
        learning_rate=5e-4,
        modelo=ConfiguracionModelo(backbone_weights=None),
        aumentacion=ConfiguracionAumentacion(objetivo_por_clase=4, max_transformaciones=2),
        output_dir=tmp_path / "artifacts",
        run_name="smoke_kfold",
        class_weight=True,
        glossary_snapshots=False,
    )


def test_train_kfold_evaluate_oof_predict_validate(
    train_config: TrainConfig, capsys
) -> None:
    summary = train(train_config)
    run_dir = Path(summary["run_dir"])

    for artifact in (
        "best_model.keras",
        "glosario.json",
        "pliegues.json",
        "reporte_kfold.json",
        "predicciones_oof.json",
        "run_config.json",
    ):
        assert (run_dir / artifact).is_file(), artifact

    for fold_idx in range(3):
        fold_dir = run_dir / f"pliegue_{fold_idx}"
        for artifact in (
            "best_model.keras",
            "glosario.json",
            "history.csv",
            "split.json",
            "metricas_val.json",
            "estadisticas_aumentacion.json",
        ):
            assert (fold_dir / artifact).is_file(), f"pliegue_{fold_idx}/{artifact}"

    # Validar JSONs reales contra contratos de 012
    for file_name, schema_name in (
        ("pliegues.json", "pliegues.schema.json"),
        ("reporte_kfold.json", "reporte-kfold.schema.json"),
        ("run_config.json", "run-config-kfold.schema.json"),
    ):
        payload = json.loads((run_dir / file_name).read_text(encoding="utf-8"))
        schema = json.loads((CONTRACTS_012 / schema_name).read_text(encoding="utf-8"))
        jsonschema.validate(payload, schema)

    reporte = json.loads((run_dir / "reporte_kfold.json").read_text(encoding="utf-8"))
    assert reporte["clases_activas"] == 3
    assert len(reporte["clases_excluidas"]) == 1
    assert reporte["pliegue_modelo_final"] in {0, 1, 2}

    oof = json.loads((run_dir / "predicciones_oof.json").read_text(encoding="utf-8"))
    # 2 + 3 + 3 = 8 videos originales elegibles, exactamente 1 predicción OOF cada uno
    assert len(oof["predicciones"]) == 8

    glossary = json.loads((run_dir / "glosario.json").read_text(encoding="utf-8"))
    assert len(glossary["words"]) == 3

    metrics = evaluate(
        model_path=run_dir / "best_model.keras",
        run_dir=run_dir,
        config=train_config,
        split="auto",
    )
    assert 0.0 <= metrics["classification"]["accuracy"] <= 1.0
    assert "bleu" in metrics
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "confusion_matrix.png").is_file()
    for grafico in NOMBRES_GRAFICOS:
        assert (run_dir / "graficos" / grafico).is_file()

    # Exportación dual a TFLite FP16 y predicción con ambos artefactos
    tflite_path = run_dir / "best_model_fp16.tflite"
    exp = exportar_tflite(
        run_dir / "best_model.keras",
        tflite_path,
        cuantizacion="fp16",
        tolerancia_probabilidad=0.02,
        repeticiones_latencia=1,
        config=train_config,
    )
    assert tflite_path.is_file()
    assert exp["validacion"]["coincidencia_top1"] is True

    sample_dir = next((Path(train_config.dataset_root) / "lexical_level" / "comprar_comida").glob("vid_*"))
    prediction = predict_sample(
        model_path=run_dir / "best_model.keras",
        glossary_path=run_dir / "glosario.json",
        sample_path=sample_dir,
        config=train_config,
        dataset_root=Path(train_config.dataset_root),
    )
    prediction_tflite = predict_sample(
        model_path=tflite_path,
        glossary_path=run_dir / "glosario.json",
        sample_path=sample_dir,
        config=train_config,
        dataset_root=Path(train_config.dataset_root),
    )
    assert prediction["schema_version"] == "1.0"
    assert len(prediction["top3"]) == 3
    assert prediction["predicted"]["name"] in {word["name"] for word in glossary["words"]}
    assert prediction_tflite["predicted"]["name"] == prediction["predicted"]["name"]

    code = main(
        [
            "validate-glossary",
            "--model",
            str(run_dir / "best_model.keras"),
            "--glossary",
            str(run_dir / "glosario.json"),
        ]
    )
    assert code == 0
    assert "Glosario válido" in capsys.readouterr().out


def test_train_kfold_preserva_artefactos_ante_interrupcion(
    train_config: TrainConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    import modelo_lstm.train as train_mod

    build_real = train_mod.build_model
    llamadas = 0

    def build_con_interrupcion(*args, **kwargs):
        nonlocal llamadas
        llamadas += 1
        if llamadas == 2:
            raise RuntimeError("Interrupción simulada en pliegue 1")
        return build_real(*args, **kwargs)

    monkeypatch.setattr(train_mod, "build_model", build_con_interrupcion)

    with pytest.raises(RuntimeError, match="Interrupción simulada"):
        train(train_config)

    run_dirs = sorted(Path(train_config.output_dir).iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    # El pliegue 0 terminó antes de la interrupción y conserva sus artefactos
    assert (run_dir / "pliegue_0" / "best_model.keras").is_file()
    assert (run_dir / "pliegue_0" / "glosario.json").is_file()
    assert (run_dir / "pliegue_0" / "history.csv").is_file()

    reporte = json.loads((run_dir / "reporte_kfold.json").read_text(encoding="utf-8"))
    estados = {item["pliegue"]: item["estado"] for item in reporte["pliegues"]}
    assert estados == {0: "completado", 1: "incompleto", 2: "incompleto"}
    assert reporte["pliegue_modelo_final"] is None
