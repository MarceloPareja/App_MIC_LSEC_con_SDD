"""Utilidades transversales de las etapas: errores, tiempos, versiones y rendimiento."""

from __future__ import annotations

import importlib.metadata
import math
import os
import platform
import sys
from datetime import datetime, timezone
from typing import Any, Iterable

import numpy as np

DESCRIPCION_CARGA_POR_DEFECTO = (
    "ejecución local en serie sobre fixture sintético sin procesos concurrentes"
)


class ErrorEtapa(RuntimeError):
    """Error recuperable de una etapa con código estable para la CLI."""

    def __init__(self, mensaje: str, *, codigo: str = "error_etapa") -> None:
        super().__init__(f"{codigo}: {mensaje}" if not mensaje.startswith(f"{codigo}:") else mensaje)
        self.codigo = codigo
        self.mensaje = mensaje
        self.manifest: dict[str, Any] | None = None


class ErrorRendimiento(ErrorEtapa):
    """La medición de rendimiento falta o supera la regresión permitida."""

    def __init__(self, mensaje: str) -> None:
        super().__init__(mensaje, codigo="regresion_rendimiento")


def ahora_iso() -> str:
    """Marca temporal ISO-8601 en UTC con sufijo Z."""

    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def nuevo_run_id(etapa: str) -> str:
    from uuid import uuid4

    return f"{etapa}-{ahora_iso().replace(':', '').replace('-', '').replace('.', '')}-{uuid4().hex[:8]}"


def version_paquete(nombre: str) -> str | None:
    """Devuelve la versión instalada de una distribución, si existe."""

    try:
        return importlib.metadata.version(nombre)
    except importlib.metadata.PackageNotFoundError:
        return None


def dependencias_relevantes(nombres: Iterable[str]) -> dict[str, str]:
    """Versiones efectivas de Python y de los paquetes instalados solicitados."""

    datos: dict[str, str] = {"python": platform.python_version()}
    for nombre in nombres:
        version = version_paquete(nombre)
        if version is not None:
            datos[nombre] = version
    return datos


def resumir_rendimiento(
    latencias_ms: Iterable[float],
    *,
    unidad: str,
    descripcion_carga: str = DESCRIPCION_CARGA_POR_DEFECTO,
    duracion_total_ms: float | None = None,
    condiciones_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construye el bloque ``rendimiento`` del manifest con latencias finitas."""

    if unidad not in ("muestra", "video", "frame"):
        raise ValueError("unidad de rendimiento inválida")
    valores = np.asarray([float(v) for v in latencias_ms], dtype=np.float64)
    valores = valores[np.isfinite(valores) & (valores >= 0.0)]
    cantidad_unidades = int(valores.size)
    if valores.size == 0:
        valores = np.asarray([0.0], dtype=np.float64)
    media = float(np.mean(valores))
    p95 = float(np.percentile(valores, 95.0, method="linear"))
    if (
        duracion_total_ms is not None
        and math.isfinite(float(duracion_total_ms))
        and float(duracion_total_ms) > 0.0
        and cantidad_unidades > 0
    ):
        tasa = float(cantidad_unidades) / (float(duracion_total_ms) / 1000.0)
    elif media <= 0.0:
        # Evita división por cero en mediciones ideales de reloj de alta resolución.
        tasa = 1.0
    else:
        tasa = 1000.0 / media
    if not math.isfinite(tasa) or tasa <= 0.0:
        tasa = 1e-9
    condiciones: dict[str, str] = {
        "equipo": platform.node() or platform.machine() or "desconocido",
        "sistema_operativo": f"{platform.system()} {platform.release()}".strip(),
        "descripcion_carga": str(descripcion_carga),
        "arquitectura": platform.machine() or "desconocida",
        "python": platform.python_version(),
    }
    if (
        duracion_total_ms is not None
        and math.isfinite(float(duracion_total_ms))
        and float(duracion_total_ms) >= 0.0
    ):
        condiciones["duracion_total_ms"] = str(round(float(duracion_total_ms), 3))
    if condiciones_extra:
        for clave, valor in condiciones_extra.items():
            if valor is not None:
                condiciones[str(clave)] = str(valor)
    return {
        "unidad": unidad,
        "latencia_ms_media": round(media, 6),
        "latencia_ms_p95": round(p95, 6),
        "tasa_unidad_s": round(tasa, 6) if tasa >= 1e-6 else tasa,
        "condiciones": condiciones,
    }


def comprobar_regresion_p95(
    latencia_p95_actual: float,
    latencia_p95_linea_base: float,
    *,
    max_regresion: float = 0.20,
) -> float:
    """Valida que la latencia p95 actual no supere la línea base en más del 20 %."""

    if not (
        math.isfinite(latencia_p95_actual)
        and math.isfinite(latencia_p95_linea_base)
        and latencia_p95_actual >= 0.0
        and latencia_p95_linea_base > 0.0
    ):
        raise ErrorRendimiento("Latencias p95 inválidas para comparar con la línea base")
    if not (0.0 <= max_regresion < 1.0):
        raise ValueError("max_regresion debe estar en [0, 1)")
    limite = latencia_p95_linea_base * (1.0 + max_regresion)
    if latencia_p95_actual > limite:
        raise ErrorRendimiento(
            f"La latencia p95 actual ({latencia_p95_actual:.3f} ms) supera en más del "
            f"{max_regresion * 100:.0f} % la línea base ({latencia_p95_linea_base:.3f} ms)"
        )
    return latencia_p95_actual / latencia_p95_linea_base


def variables_entorno_seguras() -> dict[str, str]:
    """Subconjunto mínimo de variables de entorno para subprocesos controlados."""

    return {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    }


def plataforma_actual() -> str:
    return sys.platform
