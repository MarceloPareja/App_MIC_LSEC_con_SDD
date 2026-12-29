"""Pruebas de compatibilidad con el contrato móvil inference-api.md (T014)."""

from __future__ import annotations

from generador_oraciones.formato_salida import a_respuesta_movil
from generador_oraciones.motor import GeneradorOraciones


def test_formato_movil_cumple_contrato_inference_api(ejemplo_lstm_002: list[dict]) -> None:
    generador = GeneradorOraciones()
    oracion = generador.generar(ejemplo_lstm_002)
    movil = a_respuesta_movil(oracion)

    assert movil["request_id"] == oracion.solicitud_id
    assert movil["status"] == "completed"
    assert movil["outcome"] == "ok"
    assert movil["translation"]["text"] == oracion.oracion
    assert 0.0 <= movil["translation"]["confidence"] <= 1.0
    assert movil["translation"]["source_language"] == "ecs"
    assert movil["translation"]["target_language"] == "es"
    assert "name" in movil["model"] and "version" in movil["model"]
    assert "received_at" in movil["timing"] and "completed_at" in movil["timing"]
    assert isinstance(movil["timing"]["server_processing_ms"], int)
    assert isinstance(movil["warnings"], list)


def test_formato_movil_marca_low_confidence() -> None:
    generador = GeneradorOraciones()
    oracion = generador.generar([{"glosa": "mango", "confianza": 0.48}])
    movil = a_respuesta_movil(oracion)

    assert movil["outcome"] == "low_confidence"
    assert "LOW_CONFIDENCE" in movil["warnings"]
    assert movil["translation"]["text"] != ""
