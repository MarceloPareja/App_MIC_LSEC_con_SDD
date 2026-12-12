"""Modelo LSTM-CNN para interpretación LSEC."""

import os

# En Windows, la ruta oneDNN de ConvLSTM2D es ~30x más lenta que la ruta estándar
# (339 s vs 11 s por muestra en la prueba de referencia). Debe fijarse antes de
# importar TensorFlow, por eso se define aquí, al cargar el paquete.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

__version__ = "0.1.0"
