"""Etapas aisladas del pipeline local de cuatro fases (008).

Cada módulo de etapa expone una función ``ejecutar_*`` que valida la
configuración, adquiere un bloqueo exclusivo sobre la salida configurada,
genera el resultado en un directorio temporal hermano, valida la pasada y
solo entonces sustituye la salida anterior. Los comandos de usuario se
registran en :mod:`vision_pipeline.cli` bajo ``etapa {extraer,aumentar,
entrenar,inferir}``.
"""

from __future__ import annotations

from .comun import ErrorEtapa
from .manifests import (
    ESQUEMA_VERSION,
    ESTADOS,
    ETAPAS,
    TIPOS_RECURSO,
    crear_manifest,
    escribir_manifest_atomico,
    leer_manifest,
    validar_manifest,
    validar_manifest_etapa_anterior,
)

__all__ = [
    "ESQUEMA_VERSION",
    "ESTADOS",
    "ETAPAS",
    "TIPOS_RECURSO",
    "ErrorEtapa",
    "crear_manifest",
    "escribir_manifest_atomico",
    "leer_manifest",
    "validar_manifest",
    "validar_manifest_etapa_anterior",
]
