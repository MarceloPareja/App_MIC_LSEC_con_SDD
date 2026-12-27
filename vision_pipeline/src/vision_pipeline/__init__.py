"""Pipeline de video con blur gaussiano, MediaPipe y esqueleto configurable."""

from __future__ import annotations

__version__ = "0.1.0"

from .config import AppConfig, load_config

__all__ = ["AppConfig", "PipelineResult", "VideoPipeline", "__version__", "load_config"]


def __getattr__(nombre: str):
    """Carga el pipeline de video solo cuando se solicita su API pública.

    Las etapas de aumentación y entrenamiento no instalan OpenCV; importar el
    paquete para iniciar su CLI no debe cargar dependencias de captura de video.
    """

    if nombre in {"PipelineResult", "VideoPipeline"}:
        from .pipeline import PipelineResult, VideoPipeline

        return {"PipelineResult": PipelineResult, "VideoPipeline": VideoPipeline}[nombre]
    raise AttributeError(f"module {__name__!r} has no attribute {nombre!r}")
