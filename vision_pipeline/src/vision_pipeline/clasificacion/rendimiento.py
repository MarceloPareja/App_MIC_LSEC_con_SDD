"""Medición reproducible de latencias del clasificador con reloj monotónico.

La medición de extremo a extremo comienza cuando la secuencia completa (último
keyframe con sus keypoints MediaPipe) está disponible y termina cuando
``ClasificadorLocal.clasificar`` emite el resultado. Se mide preparación e
inferencia por separado con el mismo reloj monotónico.
"""

from __future__ import annotations

import os
import platform
import sys
import time
from typing import Any, Callable

import numpy as np

from .datos import Secuencia, cargar_configuracion
from .inferencia import ClasificadorLocal
from .preparacion import preparar_secuencia
from .regiones import recortar_regiones

UMBRAL_SC004_MS = 1000.0
PROPORCION_SC004 = 0.95


def _version_tensorflow() -> str | None:
    try:
        import tensorflow as tf

        return str(tf.__version__)
    except Exception:
        return None


def describir_equipo() -> dict[str, Any]:
    """Describe el entorno de ejecución sin incluir datos personales."""

    return {
        "sistema": platform.system(),
        "version_sistema": platform.release(),
        "arquitectura": platform.machine(),
        "procesador": platform.processor() or None,
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
        "implementacion_python": platform.python_implementation(),
        "tensorflow": _version_tensorflow(),
        "numpy": np.__version__,
    }


def percentil(valores: list[float] | np.ndarray, p: float) -> float:
    """Percentil con interpolación lineal; exige valores finitos."""

    arreglo = np.asarray(valores, dtype=np.float64)
    if arreglo.size == 0:
        raise ValueError("No hay latencias para calcular percentiles")
    if not np.all(np.isfinite(arreglo)):
        raise ValueError("Las latencias deben ser finitas")
    if any(v < 0 for v in arreglo):
        raise ValueError("Las latencias no pueden ser negativas")
    return float(np.percentile(arreglo, p, method="linear"))


def resumir_latencias(
    valores_ms: list[float] | np.ndarray,
    *,
    umbral_ms: float = UMBRAL_SC004_MS,
) -> dict[str, Any]:
    """Calcula p50/p95, tasa menor al umbral y proporción SC-004."""

    arreglo = np.asarray(valores_ms, dtype=np.float64)
    if arreglo.size == 0:
        raise ValueError("No hay latencias para resumir")
    if not np.all(np.isfinite(arreglo)):
        raise ValueError("Las latencias deben ser finitas")
    if np.any(arreglo < 0):
        raise ValueError("Las latencias no pueden ser negativas")
    if not np.isfinite(umbral_ms) or umbral_ms <= 0:
        raise ValueError("umbral_ms debe ser positivo")
    proporcion = float(np.mean(arreglo < float(umbral_ms)))
    return {
        "n": int(arreglo.size),
        "p50_ms": percentil(arreglo, 50.0),
        "p95_ms": percentil(arreglo, 95.0),
        "min_ms": float(np.min(arreglo)),
        "max_ms": float(np.max(arreglo)),
        "media_ms": float(np.mean(arreglo)),
        "umbral_ms": float(umbral_ms),
        "proporcion_menor_umbral": proporcion,
        "proporcion_menor_1s": proporcion,
        "tasa_menor_1s": proporcion,
        "cumple_sc004": bool(proporcion >= PROPORCION_SC004),
    }


def medir_latencias(
    funcion: Callable[[], Any],
    *,
    calentamiento: int = 3,
    repeticiones: int = 20,
    reloj_ns: Callable[[], int] = time.perf_counter_ns,
) -> list[float]:
    """Ejecuta calentamiento y mide ``repeticiones`` con reloj monotónico."""

    if calentamiento < 0:
        raise ValueError("calentamiento no puede ser negativo")
    if repeticiones < 1:
        raise ValueError("repeticiones debe ser al menos 1")
    for _ in range(calentamiento):
        funcion()
    latencias: list[float] = []
    for _ in range(repeticiones):
        inicio = reloj_ns()
        funcion()
        fin = reloj_ns()
        latencias.append((fin - inicio) / 1_000_000.0)
    return latencias


def _entradas_regiones(
    secuencia: Secuencia, clasificador: ClasificadorLocal
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if clasificador.paquete.modo != "regiones":
        return None, None
    return recortar_regiones(secuencia, config=clasificador.config)


def medir_clasificacion(
    clasificador: ClasificadorLocal,
    secuencia: Secuencia,
    *,
    calentamiento: int = 3,
    repeticiones: int = 20,
    reloj_ns: Callable[[], int] = time.perf_counter_ns,
) -> dict[str, Any]:
    """Mide extremo a extremo, preparación e inferencia por separado."""

    if repeticiones < 1:
        raise ValueError("repeticiones debe ser al menos 1")
    config = clasificador.config

    # Calentamiento explícito de cada etapa antes de medir.
    for _ in range(calentamiento):
        preparada = preparar_secuencia(
            secuencia, config=config, orden_puntos=clasificador.paquete.orden_puntos
        )
        regiones, mascara = _entradas_regiones(secuencia, clasificador)
        clasificador._ejecutar_modelo(preparada.tensor_lote(), regiones, mascara)
        clasificador.clasificar(secuencia)

    preparada = preparar_secuencia(
        secuencia, config=config, orden_puntos=clasificador.paquete.orden_puntos
    )
    regiones, mascara = _entradas_regiones(secuencia, clasificador)
    tensor = preparada.tensor_lote()

    completo: list[float] = []
    preparacion: list[float] = []
    inferencia: list[float] = []
    for _ in range(repeticiones):
        # El reloj parte al estar disponibles los keyframes y sus keypoints.
        inicio = reloj_ns()
        resultado = clasificador.clasificar(secuencia)
        fin = reloj_ns()
        completo.append((fin - inicio) / 1_000_000.0)
        # Se conserva el resultado para que la emisión sea parte de la medida.
        assert resultado.secuencia_id == secuencia.secuencia_id

        inicio = reloj_ns()
        preparar_secuencia(
            secuencia, config=config, orden_puntos=clasificador.paquete.orden_puntos
        )
        fin = reloj_ns()
        preparacion.append((fin - inicio) / 1_000_000.0)

        inicio = reloj_ns()
        clasificador._ejecutar_modelo(tensor, regiones, mascara)
        fin = reloj_ns()
        inferencia.append((fin - inicio) / 1_000_000.0)

    resumen_completo = resumir_latencias(completo)
    resumen_preparacion = resumir_latencias(preparacion)
    resumen_inferencia = resumir_latencias(inferencia)
    return {
        "esquema": "clasificacion.rendimiento/1.0",
        "modo": clasificador.paquete.modo,
        "version_modelo": clasificador.paquete.version_modelo,
        "condiciones": {
            "reloj": "time.perf_counter_ns (monotónico)",
            "calentamiento": int(calentamiento),
            "repeticiones": int(repeticiones),
            "inicio_medicion_extremo_a_extremo": (
                "disponibilidad de la secuencia completa: último keyframe con "
                "sus keypoints MediaPipe"
            ),
            "fin_medicion_extremo_a_extremo": "emisión del Resultado del clasificador",
            "equipo": describir_equipo(),
            "configuracion": {
                "version": config.get("version"),
                "pasos_temporales": config.get("pasos_temporales"),
                "valores_por_punto": config.get("valores_por_punto"),
                "regiones": config.get("regiones"),
            },
        },
        "pipeline_completo": resumen_completo,
        "preparacion": resumen_preparacion,
        "inferencia": resumen_inferencia,
        "objetivo_sc004": {
            "proporcion_requerida": PROPORCION_SC004,
            "umbral_ms": UMBRAL_SC004_MS,
            "proporcion_observada": resumen_completo["proporcion_menor_1s"],
            "cumple": resumen_completo["cumple_sc004"],
        },
        "latencias_ms": {
            "pipeline_completo": [float(v) for v in completo],
            "preparacion": [float(v) for v in preparacion],
            "inferencia": [float(v) for v in inferencia],
        },
        "limitacion": (
            "La medición local no sustituye una validación en el entorno de "
            "referencia con el pipeline Holistic en vivo ni demuestra "
            "generalización entre intérpretes."
        ),
    }
