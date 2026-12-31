"""Pruebas unitarias de la caché base en memoria con política LRU."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from conftest import create_dataset_out_fixture
from modelo_lstm.cache import CacheMuestrasBase
from modelo_lstm.config import ConfiguracionCache, DatasetConfig
from modelo_lstm.dataset import discover_samples


def test_cache_base_almacena_uint8_y_evita_relecturas(tmp_path: Path) -> None:
    root = create_dataset_out_fixture(
        tmp_path / "dataset_out",
        class_counts={("lexical_level", "hola"): 2, ("fruits_subset", "badea"): 2},
        include_failed=False,
    )
    config = DatasetConfig(dataset_root=root, image_size=(64, 64), max_frames=10)
    muestras = discover_samples(config).samples

    cache = CacheMuestrasBase(
        image_size=(64, 64),
        max_frames=10,
        config=ConfiguracionCache(activa=True, limite_memoria_mb=64),
    )

    # Primera pasada (época 1): lee cada muestra una sola vez desde disco
    for muestra in muestras:
        entrada = cache.obtener(muestra)
        assert entrada is not None
        assert entrada.imagenes_gris.dtype == np.uint8
        assert entrada.imagenes_gris.shape == (10, 64, 64)
    assert cache.lecturas_disco == len(muestras)
    assert cache.aciertos_cache == 0

    # Segunda pasada (época 2): 0 lecturas adicionales de disco
    for muestra in muestras:
        entrada = cache.obtener(muestra)
        assert entrada is not None
    assert cache.lecturas_disco == len(muestras)
    assert cache.aciertos_cache == len(muestras)


def test_cache_base_respeta_limite_memoria_con_lru_y_advertencia(tmp_path: Path, caplog) -> None:
    root = create_dataset_out_fixture(
        tmp_path / "dataset_out",
        class_counts={("lexical_level", "hola"): 3, ("fruits_subset", "badea"): 3},
        include_failed=False,
    )
    config = DatasetConfig(dataset_root=root, image_size=(64, 64), max_frames=10)
    muestras = discover_samples(config).samples

    # Límite artificial en bytes (suficiente solo para ~2 muestras) para probar LRU
    cache = CacheMuestrasBase(
        image_size=(64, 64),
        max_frames=10,
        config=ConfiguracionCache(activa=True, limite_memoria_mb=16),
        limite_bytes_override=100_000,
    )

    with caplog.at_level(logging.WARNING):
        for muestra in muestras:
            assert cache.obtener(muestra) is not None

    assert cache.advertencia_limite_emitida is True
    assert cache.desalojos > 0
    assert cache.bytes_actuales <= 100_000
    assert any("límite" in rec.message.lower() for rec in caplog.records)


def test_cache_base_omite_imagen_ilegible_con_advertencia(tmp_path: Path, caplog) -> None:
    root = create_dataset_out_fixture(
        tmp_path / "dataset_out",
        class_counts={("lexical_level", "hola"): 2, ("fruits_subset", "badea"): 2},
        include_failed=False,
    )
    config = DatasetConfig(dataset_root=root, image_size=(64, 64), max_frames=10)
    muestras = discover_samples(config).samples
    # Corromper/borrar el primer frame de la primera muestra
    muestras[0].frames[0].image_path.unlink()

    cache = CacheMuestrasBase(
        image_size=(64, 64),
        max_frames=10,
        config=ConfiguracionCache(activa=True, limite_memoria_mb=64),
    )
    with caplog.at_level(logging.WARNING):
        resultado = cache.obtener(muestras[0])

    assert resultado is None
    assert muestras[0].sample_id in cache.muestras_omitidas
    assert cache.obtener(muestras[1]) is not None


def test_cache_base_soporta_resolucion_224_un_canal_uint8(tmp_path: Path) -> None:
    root = create_dataset_out_fixture(
        tmp_path / "dataset_out",
        class_counts={("lexical_level", "hola"): 2},
        include_failed=False,
    )
    config = DatasetConfig(dataset_root=root, image_size=(224, 224), max_frames=10)
    muestras = discover_samples(config).samples
    cache = CacheMuestrasBase(image_size=(224, 224), max_frames=10)
    entrada = cache.obtener(muestras[0])
    assert entrada is not None
    assert entrada.imagenes_gris.dtype == np.uint8
    assert entrada.imagenes_gris.shape == (10, 224, 224)
    assert entrada.keypoints_crudos.dtype == np.float32
    assert entrada.keypoints_crudos.shape == (10, 57, 5)
