"""Flujos separados de entrenamiento y procesamiento sobre un núcleo común.

El paquete se puede importar sin TensorFlow, scikit-learn ni matplotlib; las
dependencias pesadas se cargan bajo demanda dentro de cada orquestador.
"""

from __future__ import annotations

from .comun import (
    ESQUEMA_FLUJO_ENTRENAMIENTO,
    VERSION_ESQUEMA_FLUJO,
    ErrorFlujo,
    hash_canonico,
)

__all__ = [
    "ESQUEMA_FLUJO_ENTRENAMIENTO",
    "VERSION_ESQUEMA_FLUJO",
    "ErrorFlujo",
    "hash_canonico",
]
