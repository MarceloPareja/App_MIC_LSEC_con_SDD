"""Pruebas de contrato JSON Schema para diccionario, entradas y salidas (T003)."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema

from generador_oraciones.diccionario import RUTA_DICCIONARIO_DEFECTO
from generador_oraciones.motor import GeneradorOraciones


def test_diccionario_cumple_esquema(esquema_diccionario: dict) -> None:
    datos = json.loads(Path(RUTA_DICCIONARIO_DEFECTO).read_text(encoding="utf-8"))
    jsonschema.validate(instance=datos, schema=esquema_diccionario)
    assert datos["total_glosas"] == len(datos["glosas"]) == 324


def test_entradas_cumplen_esquema(
    esquema_entrada: dict,
    ejemplo_lstm_002: list[dict],
    ejemplo_vision_pipeline: list[dict],
    ejemplo_lote_vision_pipeline: dict,
) -> None:
    jsonschema.validate(instance=ejemplo_lstm_002, schema=esquema_entrada)
    jsonschema.validate(instance=ejemplo_vision_pipeline, schema=esquema_entrada)
    jsonschema.validate(instance=ejemplo_lote_vision_pipeline, schema=esquema_entrada)
    jsonschema.validate(
        instance=[{"glosa": "badea", "confianza": 0.91, "timestamp_ms": 500}],
        schema=esquema_entrada,
    )


def test_salida_generada_cumple_esquema(
    esquema_salida: dict,
    ejemplo_lstm_002: list[dict],
    ejemplo_vision_pipeline: list[dict],
) -> None:
    generador = GeneradorOraciones()
    for carga in (ejemplo_lstm_002, ejemplo_vision_pipeline, []):
        resultado = generador.generar(carga)
        payload = resultado.model_dump(mode="json")
        jsonschema.validate(instance=payload, schema=esquema_salida)
