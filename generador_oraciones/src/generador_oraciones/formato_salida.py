"""Serializadores de salida JSON canónica (RQF 3) y móvil (inference-api.md)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from .modelos import OracionGenerada

NOMBRE_MODELO_ORACIONES = "lsec-generador-oraciones-determinista"
VERSION_MODELO_ORACIONES = "0.1.0"
VERSION_PIPELINE_ORACIONES = "1"


def a_diccionario_canonico(oracion: OracionGenerada) -> dict[str, Any]:
    """Devuelve el payload JSON conforme a oracion-salida.schema.json."""
    return oracion.model_dump(mode="json")


def a_respuesta_movil(
    oracion: OracionGenerada,
    *,
    nombre_modelo: str = NOMBRE_MODELO_ORACIONES,
    version_modelo: str = VERSION_MODELO_ORACIONES,
    version_pipeline: str = VERSION_PIPELINE_ORACIONES,
) -> dict[str, Any]:
    """Proyecta OracionGenerada al sobre 200 OK de specs/001-app-movil-lsec/contracts/inference-api.md."""
    ahora = datetime.now(timezone.utc)
    recibido = ahora - timedelta(milliseconds=oracion.latencia_ms)

    outcome = "ok" if oracion.estado == "ok" else "low_confidence"
    advertencias = list(oracion.advertencias)
    if outcome == "low_confidence" and "LOW_CONFIDENCE" not in advertencias:
        advertencias.append("LOW_CONFIDENCE")

    return {
        "request_id": oracion.solicitud_id,
        "status": "completed",
        "outcome": outcome,
        "translation": {
            "text": oracion.oracion,
            "confidence": oracion.confianza,
            "source_language": oracion.idioma_origen,
            "target_language": oracion.idioma_destino,
        },
        "model": {
            "name": nombre_modelo,
            "version": version_modelo,
            "pipeline_version": version_pipeline,
        },
        "timing": {
            "received_at": recibido.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "completed_at": ahora.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "server_processing_ms": max(0, int(round(oracion.latencia_ms))),
        },
        "warnings": advertencias,
    }
