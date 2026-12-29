"""Pruebas de particionado k-fold estratificado y agrupado sin fuga."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from conftest import create_dataset_out_fixture
from modelo_lstm.config import DatasetConfig
from modelo_lstm.dataset import construir_pliegues, discover_samples, guardar_pliegues


@pytest.mark.parametrize("k_folds", [3, 4])
def test_kfold_sin_fuga_y_cobertura_exacta(tmp_path: Path, k_folds: int) -> None:
    root = create_dataset_out_fixture(
        tmp_path / "dataset_out",
        class_counts={
            ("lexical_level", "clase_unica"): 1,
            ("lexical_level", "clase_dos"): 2,
            ("lexical_level", "clase_tres"): 3,
            ("fruits_subset", "clase_cuatro"): 4,
        },
        variants=("motion", "uniform"),
    )
    config = DatasetConfig(
        dataset_root=root,
        image_size=(64, 64),
        max_frames=10,
        k_folds=k_folds,
        seed=42,
    )
    discovery = discover_samples(config)
    doc = construir_pliegues(discovery.samples, config)

    assert doc.k_folds == k_folds
    assert len(doc.pliegues) == k_folds
    assert doc.clases_activas == ["clase_cuatro", "clase_dos", "clase_tres"]
    assert len(doc.clases_excluidas) == 1
    assert doc.clases_excluidas[0].class_label == "clase_unica"
    assert doc.clases_excluidas[0].videos_originales == 1

    # Cero fuga por video original en cada pliegue y cobertura exacta 1x en validación
    apariciones_val: Counter[str] = Counter()
    val_por_clase_dos: list[int] = []
    for pliegue in doc.pliegues:
        assert set(pliegue.videos_entrenamiento).isdisjoint(set(pliegue.videos_validacion))
        assert set(pliegue.entrenamiento).isdisjoint(set(pliegue.validacion))
        for vid in pliegue.videos_validacion:
            apariciones_val[vid] += 1
        muestras_val_dos = [
            s.source_sample_id
            for s in discovery.samples
            if s.class_label == "clase_dos" and s.sample_id in set(pliegue.validacion)
        ]
        if muestras_val_dos:
            assert len(set(muestras_val_dos)) == 1
            val_por_clase_dos.append(pliegue.pliegue)

    # 2 + 3 + 4 = 9 videos originales elegibles
    assert len(apariciones_val) == 9
    assert all(count == 1 for count in apariciones_val.values())
    # Los 2 videos de clase_dos deben caer en 2 pliegues distintos
    assert len(val_por_clase_dos) == 2


def test_kfold_determinista_por_semilla(tmp_path: Path) -> None:
    root = create_dataset_out_fixture(tmp_path / "dataset_out")
    config = DatasetConfig(dataset_root=root, image_size=(64, 64), max_frames=10, k_folds=3, seed=7)
    discovery = discover_samples(config)
    doc_a = construir_pliegues(discovery.samples, config)
    doc_b = construir_pliegues(discovery.samples, config)
    assert [p.model_dump() for p in doc_a.pliegues] == [p.model_dump() for p in doc_b.pliegues]


def test_kfold_falla_si_hay_menos_de_dos_clases_activas(tmp_path: Path) -> None:
    root = create_dataset_out_fixture(
        tmp_path / "dataset_out",
        class_counts={
            ("lexical_level", "clase_a"): 1,
            ("lexical_level", "clase_b"): 2,
        },
        include_failed=False,
    )
    config = DatasetConfig(dataset_root=root, image_size=(64, 64), max_frames=10, k_folds=3)
    discovery = discover_samples(config)
    with pytest.raises(ValueError, match="al menos 2 clases"):
        construir_pliegues(discovery.samples, config)


def test_guardar_pliegues_roundtrip(tmp_path: Path) -> None:
    root = create_dataset_out_fixture(tmp_path / "dataset_out")
    config = DatasetConfig(dataset_root=root, image_size=(64, 64), max_frames=10, k_folds=3)
    discovery = discover_samples(config)
    doc = construir_pliegues(discovery.samples, config)
    destino = tmp_path / "out" / "pliegues.json"
    guardar_pliegues(destino, doc)
    assert destino.is_file()
    assert '"k_folds": 3' in destino.read_text(encoding="utf-8")
