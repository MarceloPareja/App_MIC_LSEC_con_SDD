"""Generador determinista offline de oraciones coherentes en español desde glosas LSEC."""

from .adaptadores import adaptar_archivo, adaptar_entrada
from .diccionario import DiccionarioGlosas, cargar_diccionario, normalizar_glosa
from .formato_salida import a_diccionario_canonico, a_respuesta_movil
from .modelos import (
    ConfiguracionGenerador,
    EntradaDiccionario,
    ErrorDiccionarioInvalido,
    ErrorEntradaInvalida,
    ErrorGeneradorOraciones,
    ErrorRecuperableGeneracion,
    GlosaDetectada,
    OracionGenerada,
)
from .motor import GeneradorOraciones, VentanaOracion, evaluar_rendimiento
from .refinador import RefinadorNulo, RefinadorOracion

__all__ = [
    "ConfiguracionGenerador",
    "DiccionarioGlosas",
    "EntradaDiccionario",
    "ErrorDiccionarioInvalido",
    "ErrorEntradaInvalida",
    "ErrorGeneradorOraciones",
    "ErrorRecuperableGeneracion",
    "GeneradorOraciones",
    "GlosaDetectada",
    "OracionGenerada",
    "RefinadorNulo",
    "RefinadorOracion",
    "VentanaOracion",
    "a_diccionario_canonico",
    "a_respuesta_movil",
    "adaptar_archivo",
    "adaptar_entrada",
    "cargar_diccionario",
    "evaluar_rendimiento",
    "normalizar_glosa",
]
