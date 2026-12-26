"""Pruebas de probabilidades de inferencia y del flujo de procesamiento."""

from __future__ import annotations

import numpy as np
import pytest

from clasificacion_helpers import (
    CONFIG,
    InterpreteFalso,
    crear_paquete_sintetico,
    crear_secuencia,
)
from vision_pipeline.clasificacion.inferencia import ClasificadorLocal


def _clasificador(
    tmp_path,
    *,
    vocabulario: list[str],
    salida: list[float] | None = None,
    umbral_confianza: float = 0.6,
):
    paquete = crear_paquete_sintetico(
        tmp_path / "paquete",
        vocabulario=vocabulario,
        umbral_confianza=umbral_confianza,
    )
    interprete = InterpreteFalso(
        vocabulario=vocabulario,
        salida=np.asarray([salida], dtype=np.float32) if salida else None,
    )
    return ClasificadorLocal(
        paquete,
        config=CONFIG,
        fabrica_interprete=lambda _ruta: interprete,
    )


def test_inferencia_expone_confianza_y_probabilidades_completas(tmp_path):
    clasificador = _clasificador(
        tmp_path,
        vocabulario=["A", "B", "C"],
        salida=[0.7, 0.2, 0.1],
    )
    resultado, probabilidades = clasificador.clasificar_detallado(
        crear_secuencia(12, nombre="seq-p")
    )
    assert resultado.estado == "reconocido"
    assert resultado.glosa == "A"
    assert resultado.confianza == pytest.approx(0.7, abs=1e-5)
    assert probabilidades is not None
    assert set(probabilidades) == {"A", "B", "C"}
    assert sum(probabilidades.values()) == pytest.approx(1.0, abs=1e-5)
    assert probabilidades["A"] == pytest.approx(0.7, abs=1e-5)

    # clasificar() conserva el contrato 006 (solo Resultado).
    simple = clasificador.clasificar(crear_secuencia(12, nombre="seq-p"))
    assert simple == resultado


def test_inferencia_indeterminada_por_confianza_conserva_probabilidades(tmp_path):
    clasificador = _clasificador(
        tmp_path,
        vocabulario=["A", "B", "C"],
        salida=[0.4, 0.35, 0.25],
        umbral_confianza=0.6,
    )
    resultado, probabilidades = clasificador.clasificar_detallado(
        crear_secuencia(12, nombre="seq-baja")
    )
    assert resultado.estado == "indeterminado"
    assert resultado.glosa is None
    assert resultado.motivo
    assert probabilidades is not None
    assert set(probabilidades) == {"A", "B", "C"}
    assert resultado.confianza == pytest.approx(0.4, abs=1e-5)


def test_inferencia_invalida_no_expone_probabilidades(tmp_path):
    clasificador = _clasificador(tmp_path, vocabulario=["A", "B"])
    secuencia_vacia = crear_secuencia(3, nombre="corta")
    resultado, probabilidades = clasificador.clasificar_detallado(secuencia_vacia)
    assert resultado.estado == "invalido"
    assert probabilidades is None
