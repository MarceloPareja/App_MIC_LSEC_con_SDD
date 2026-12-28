"""Pipeline de visión LSEC: extracción de keypoints, dataset, entrenamiento e inferencia."""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "EjecutorMediapipeTester",
    "ResultadoPruebaMediapipe",
    "SolicitudPruebaMediapipe",
    "__version__",
    "ejecutar_mediapipe_tester",
]


def __getattr__(nombre: str):
    """Carga Mediapipe tester bajo demanda para no acoplar OpenCV/MediaPipe a otras etapas."""

    if nombre in {
        "EjecutorMediapipeTester",
        "ResultadoPruebaMediapipe",
        "SolicitudPruebaMediapipe",
        "ejecutar_mediapipe_tester",
    }:
        from .mediapipe_tester import (
            EjecutorMediapipeTester,
            ResultadoPruebaMediapipe,
            SolicitudPruebaMediapipe,
            ejecutar_mediapipe_tester,
        )

        return {
            "EjecutorMediapipeTester": EjecutorMediapipeTester,
            "ResultadoPruebaMediapipe": ResultadoPruebaMediapipe,
            "SolicitudPruebaMediapipe": SolicitudPruebaMediapipe,
            "ejecutar_mediapipe_tester": ejecutar_mediapipe_tester,
        }[nombre]
    raise AttributeError(f"module {__name__!r} has no attribute {nombre!r}")
