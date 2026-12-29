"""Fixtures compartidos para la suite de pruebas de generador_oraciones."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

RAIZ_PAQUETE = Path(__file__).resolve().parents[1]
RAIZ_REPO = RAIZ_PAQUETE.parent
RUTA_SRC = RAIZ_PAQUETE / "src"
RUTA_CONTRATOS = RAIZ_REPO / "specs" / "010-glosario" / "contracts"

if str(RUTA_SRC) not in sys.path:
    sys.path.insert(0, str(RUTA_SRC))


@pytest.fixture(scope="session")
def ruta_contratos() -> Path:
    return RUTA_CONTRATOS


@pytest.fixture(scope="session")
def esquema_diccionario(ruta_contratos: Path) -> dict:
    return json.loads((ruta_contratos / "diccionario-glosas.schema.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def esquema_entrada(ruta_contratos: Path) -> dict:
    return json.loads((ruta_contratos / "entrada-modelo.schema.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def esquema_salida(ruta_contratos: Path) -> dict:
    return json.loads((ruta_contratos / "oracion-salida.schema.json").read_text(encoding="utf-8"))


@pytest.fixture
def ejemplo_lstm_002() -> list[dict]:
    """Secuencia de respuestas JSON con el contrato prediction.schema.json de 002-modelo-lstm."""
    return [
        {
            "schema_version": "1.0",
            "sample_id": "vb_000101",
            "timestamp_ms": 1000.0,
            "predicted": {"index": 64, "name": "comprar", "value": 0.41},
            "probability": 0.92,
            "top3": [
                {"index": 64, "name": "comprar", "probability": 0.92},
                {"index": 11, "name": "agarrar", "probability": 0.05},
                {"index": 190, "name": "llevar", "probability": 0.03},
            ],
            "model": "best_model.keras",
            "glossary": "glosario.json",
        },
        {
            "schema_version": "1.0",
            "sample_id": "vb_000102",
            "timestamp_ms": 2200.0,
            "predicted": {"index": 58, "name": "cinco", "value": 0.19},
            "probability": 0.88,
            "top3": [
                {"index": 58, "name": "cinco", "probability": 0.88},
                {"index": 57, "name": "ciento", "probability": 0.07},
                {"index": 182, "name": "mil", "probability": 0.05},
            ],
            "model": "best_model.keras",
            "glossary": "glosario.json",
        },
        {
            "schema_version": "1.0",
            "sample_id": "vb_000103",
            "timestamp_ms": 3400.0,
            "predicted": {"index": 176, "name": "manzana", "value": 0.63},
            "probability": 0.95,
            "top3": [
                {"index": 176, "name": "manzana", "probability": 0.95},
                {"index": 212, "name": "pina", "probability": 0.03},
                {"index": 137, "name": "galleta", "probability": 0.02},
            ],
            "model": "best_model.keras",
            "glossary": "glosario.json",
        },
    ]


@pytest.fixture
def ejemplo_vision_pipeline() -> list[dict]:
    """Secuencia de resultados individuales / stream de vision_pipeline."""
    return [
        {
            "solicitud_id": "proc_001",
            "secuencia_id": "stream:v0",
            "estado": "reconocido",
            "glosa": "EL AÑO PASADO",
            "confianza": 0.89,
            "probabilidades": {"EL AÑO PASADO": 0.89, "SIEMPRE": 0.06},
            "cobertura": 0.91,
            "motivo": None,
            "version_modelo": "glosas-1",
            "indice_ventana": 0,
            "inicio_s": 0.0,
            "fin_s": 1.0,
        },
        {
            "solicitud_id": "proc_002",
            "secuencia_id": "stream:v1",
            "estado": "reconocido",
            "glosa": "HERMANO",
            "confianza": 0.93,
            "probabilidades": {"HERMANO": 0.93, "HIJA": 0.04},
            "cobertura": 0.94,
            "motivo": None,
            "version_modelo": "glosas-1",
            "indice_ventana": 1,
            "inicio_s": 1.0,
            "fin_s": 2.0,
        },
        {
            "solicitud_id": "proc_003",
            "secuencia_id": "stream:v2",
            "estado": "reconocido",
            "glosa": "COMPRAR",
            "confianza": 0.91,
            "probabilidades": {"COMPRAR": 0.91, "AHORRAR": 0.05},
            "cobertura": 0.90,
            "motivo": None,
            "version_modelo": "glosas-1",
            "indice_ventana": 2,
            "inicio_s": 2.0,
            "fin_s": 3.0,
        },
        {
            "solicitud_id": "proc_004",
            "secuencia_id": "stream:v3",
            "estado": "reconocido",
            "glosa": "CASA",
            "confianza": 0.96,
            "probabilidades": {"CASA": 0.96, "HOGAR": 0.03},
            "cobertura": 0.95,
            "motivo": None,
            "version_modelo": "glosas-1",
            "indice_ventana": 3,
            "inicio_s": 3.0,
            "fin_s": 4.0,
        },
    ]


@pytest.fixture
def ejemplo_lote_vision_pipeline() -> dict:
    """Formato resultados.json generado por etapas/inferencia.py."""
    return {
        "total": 3,
        "resultados": [
            {
                "sample_id": "video_0000",
                "video": "clip_01.mp4",
                "inferencia": {
                    "estado": "reconocido",
                    "glosa": "COMPRAR",
                    "confianza": 0.88,
                    "cobertura": 0.9,
                    "motivo": None,
                    "version_modelo": "glosas-1",
                },
            },
            {
                "sample_id": "video_0001",
                "video": "clip_02.mp4",
                "inferencia": {
                    "estado": "indeterminado",
                    "glosa": None,
                    "confianza": 0.21,
                    "cobertura": 0.35,
                    "motivo": "cobertura_insuficiente",
                    "version_modelo": "glosas-1",
                },
            },
            {
                "sample_id": "video_0002",
                "video": "clip_03.mp4",
                "inferencia": {
                    "estado": "reconocido",
                    "glosa": "TOMATE_DE_ÁRBOL",
                    "confianza": 0.91,
                    "cobertura": 0.89,
                    "motivo": None,
                    "version_modelo": "glosas-1",
                },
            },
        ],
    }
