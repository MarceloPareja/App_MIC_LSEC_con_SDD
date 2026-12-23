"""Clasificador local de glosas individuales a partir de MediaPipe.

API pública inicial
-------------------

- ``datos``: modelos ``Secuencia``, ``Cuadro``, ``Punto``, ``Resultado`` y ``Paquete``.
- ``importacion``: adaptación de ``index.csv``, keypoints 1.0, metadatos 1.0/1.1
  y ``FrameRecord`` 1.0 con resolución segura de rutas.
- ``preparacion``: selección temporal determinista, normalización por hombros,
  máscaras y cobertura por grupo.
- ``regiones``: recortes de manos y cara sin esqueletos renderizados.
- ``inferencia``: validación del paquete antes de cargar TFLite y decisión de estado.
- ``auditoria`` y ``particiones``: revisión de etiquetas, hashes y separación por video.
- ``red``, ``entrenamiento`` y ``exportacion``: LSTM ReLU 7/3 y paquetes float32.
- ``evaluacion``: métricas con indeterminados y trazabilidad del informe.
- ``cli``: comandos locales de auditoría, partición, entrenamiento, exportación,
  evaluación, inferencia y consulta de multiplicadores.

El prototipo se ejecuta localmente y no se conecta con la app móvil ni con un
backend en la nube.
"""

from .datos import (
    Cuadro,
    ErrorClasificacion,
    ErrorEsquema,
    ErrorModoRegiones,
    ErrorPaquete,
    ErrorRutaNoAutorizada,
    ErrorSecuenciaInvalida,
    Muestra,
    Paquete,
    Punto,
    Resultado,
    Secuencia,
    cargar_configuracion,
    orden_puntos_estandar,
)
from .importacion import (
    adaptar_frame_record,
    cargar_indice,
    cargar_keypoints,
    cargar_metadatos,
    cargar_secuencia_desde_indice,
    secuencia_desde_frame_records,
)
from .preparacion import SecuenciaPreparada, preparar_secuencia, seleccionar_indices

__all__ = [
    "Cuadro",
    "ErrorClasificacion",
    "ErrorEsquema",
    "ErrorModoRegiones",
    "ErrorPaquete",
    "ErrorRutaNoAutorizada",
    "ErrorSecuenciaInvalida",
    "Muestra",
    "Paquete",
    "Punto",
    "Resultado",
    "Secuencia",
    "SecuenciaPreparada",
    "adaptar_frame_record",
    "cargar_configuracion",
    "cargar_indice",
    "cargar_keypoints",
    "cargar_metadatos",
    "cargar_secuencia_desde_indice",
    "orden_puntos_estandar",
    "preparar_secuencia",
    "seleccionar_indices",
    "secuencia_desde_frame_records",
]
