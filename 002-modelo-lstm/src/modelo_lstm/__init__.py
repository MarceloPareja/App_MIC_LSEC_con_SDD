"""Modelo LSTM-CNN para interpretación LSEC."""

import os

# En Windows, la ruta oneDNN de ConvLSTM2D es ~30x más lenta que la ruta estándar
# (339 s vs 11 s por muestra en la prueba de referencia). Debe fijarse antes de
# importar TensorFlow, por eso se define aquí, al cargar el paquete.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

__version__ = "0.1.0"

from .aumentacion import (  # noqa: E402
    REGISTRO_TECNICAS,
    AlcanceTecnica,
    DefinicionTecnica,
    aplicar_tecnica,
    listar_tecnicas_registradas,
    obtener_definicion_tecnica,
    registrar_tecnica,
)
from .augmentation_tester import (  # noqa: E402
    ConfiguracionPruebaAumentacion,
    EvaluacionConfianzaFrame,
    ResultadoVariante,
    ResumenPruebaAumentacion,
    calcular_confianza_frame,
    cargar_muestra_entrada,
    ejecutar_prueba_aumentacion,
    seleccionar_mejor_frame,
)

__all__ = [
    "__version__",
    "AlcanceTecnica",
    "DefinicionTecnica",
    "REGISTRO_TECNICAS",
    "aplicar_tecnica",
    "listar_tecnicas_registradas",
    "obtener_definicion_tecnica",
    "registrar_tecnica",
    "ConfiguracionPruebaAumentacion",
    "EvaluacionConfianzaFrame",
    "ResultadoVariante",
    "ResumenPruebaAumentacion",
    "calcular_confianza_frame",
    "cargar_muestra_entrada",
    "ejecutar_prueba_aumentacion",
    "seleccionar_mejor_frame",
]
