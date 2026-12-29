"""Pruebas de adaptación multi-contrato JSON/JSONL de respuestas del modelo (T006)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from generador_oraciones.adaptadores import adaptar_archivo, adaptar_entrada
from generador_oraciones.modelos import ErrorEntradaInvalida


def test_adaptar_formato_modelo_lstm_002(ejemplo_lstm_002: list[dict]) -> None:
    glosas = adaptar_entrada(ejemplo_lstm_002)
    assert len(glosas) == 3
    assert [g.glosa_canonica for g in glosas] == ["comprar", "cinco", "manzana"]
    assert all(g.formato_origen == "modelo_lstm_002" for g in glosas)
    assert glosas[0].confianza == pytest.approx(0.92)
    assert len(glosas[0].alternativas) == 3
    assert glosas[0].muestra_id == "vb_000101"


def test_adaptar_objeto_individual_lstm_002(ejemplo_lstm_002: list[dict]) -> None:
    glosas = adaptar_entrada(ejemplo_lstm_002[0])
    assert len(glosas) == 1
    assert glosas[0].glosa_canonica == "comprar"
    assert glosas[0].estado == "reconocido"


def test_adaptar_vision_pipeline_y_ordenar_por_tiempo(ejemplo_vision_pipeline: list[dict]) -> None:
    desordenado = list(reversed(ejemplo_vision_pipeline))
    glosas = adaptar_entrada(desordenado)
    assert [g.glosa_canonica for g in glosas] == [
        "el_ano_pasado",
        "hermano",
        "comprar",
        "casa",
    ]
    assert [g.timestamp_ms for g in glosas] == [0.0, 1000.0, 2000.0, 3000.0]
    assert all(g.formato_origen == "vision_pipeline" for g in glosas)


def test_adaptar_lote_vision_pipeline(ejemplo_lote_vision_pipeline: dict) -> None:
    glosas = adaptar_entrada(ejemplo_lote_vision_pipeline)
    assert len(glosas) == 3
    assert glosas[0].glosa_canonica == "comprar"
    assert glosas[1].estado == "indeterminado"
    assert glosas[1].glosa_canonica is None
    assert glosas[1].motivo_modelo == "cobertura_insuficiente"
    assert glosas[2].glosa_canonica == "tomate_de_arbol"
    assert all(g.formato_origen == "vision_pipeline_lote" for g in glosas)


def test_adaptar_archivo_jsonl_streaming(tmp_path: Path, ejemplo_vision_pipeline: list[dict]) -> None:
    ruta = tmp_path / "stream.jsonl"
    ruta.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in ejemplo_vision_pipeline) + "\n",
        encoding="utf-8",
    )
    glosas = adaptar_archivo(ruta)
    assert len(glosas) == 4
    assert [g.glosa_canonica for g in glosas] == [
        "el_ano_pasado",
        "hermano",
        "comprar",
        "casa",
    ]


@pytest.mark.parametrize(
    "carga_invalida",
    [
        {"campo_desconocido": 123},
        [{"predicted": {"name": "casa"}, "probability": 1.5}],
        [{"estado": "reconocido", "glosa": "casa", "confianza": -0.2}],
        "texto_no_valido",
    ],
)
def test_rechaza_entradas_invalidas(carga_invalida: object) -> None:
    with pytest.raises(ErrorEntradaInvalida):
        adaptar_entrada(carga_invalida)
