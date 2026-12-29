"""Cálculo seguro de recursos (CPU y RAM) para paralelización del preprocesamiento."""

from __future__ import annotations

import ctypes
import logging
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PlanRecursosPreprocesamiento:
    """Resultado trazable del cálculo de concurrencia segura en preprocesamiento."""

    cpus_detectados: int
    ram_disponible_mb: int | None
    limite_cpu: int
    limite_ram: int | None
    workers_solicitados: int | None
    workers_efectivos: int
    motivo_limite: str

    def a_diccionario(self) -> dict[str, Any]:
        return {
            "cpus_detectados": self.cpus_detectados,
            "ram_disponible_mb": self.ram_disponible_mb,
            "limite_cpu": self.limite_cpu,
            "limite_ram": self.limite_ram,
            "workers_solicitados": self.workers_solicitados,
            "workers_efectivos": self.workers_efectivos,
            "motivo_limite": self.motivo_limite,
        }


def consultar_ram_disponible_mb() -> int | None:
    """Consulta la RAM física disponible en MB usando solo biblioteca estándar."""

    try:
        if sys.platform == "win32":
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            estado = _MemoryStatusEx()
            estado.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(estado)):
                return int(estado.ullAvailPhys // (1024 * 1024))
            return None

        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for linea in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if linea.startswith("MemAvailable:"):
                    partes = linea.split()
                    if len(partes) >= 2 and partes[1].isdigit():
                        return int(partes[1]) // 1024
    except Exception:  # noqa: BLE001 - fallback seguro si la plataforma restringe la consulta
        return None
    return None


def limitar_hilos_worker() -> None:
    """Evita sobre-suscripción de hilos nativos dentro de cada worker multiproceso."""

    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001 - OpenCV puede no estar disponible en pruebas puras
        pass


def resolver_plan_recursos(
    *,
    workers_solicitados: int | None,
    total_tareas: int,
    recursos: Any,
    cpus_disponibles: int | None = None,
    ram_disponible_mb: int | None = None,
    detectar_ram: bool = True,
) -> PlanRecursosPreprocesamiento:
    """Calcula la cantidad segura de workers respetando umbrales de CPU y RAM."""

    cpus = max(1, int(cpus_disponibles if cpus_disponibles is not None else (os.cpu_count() or 1)))
    max_uso_cpu = float(getattr(recursos, "max_uso_cpu", 0.75))
    max_workers_auto = max(1, int(getattr(recursos, "max_workers_auto", 4)))
    ram_por_worker_mb = max(128, int(getattr(recursos, "ram_por_worker_mb", 768)))
    ram_libre_reserva_mb = max(0, int(getattr(recursos, "ram_libre_reserva_mb", 2048)))

    if ram_disponible_mb is None and detectar_ram:
        ram_disponible_mb = consultar_ram_disponible_mb()

    # Deja al menos 1 núcleo libre cuando el equipo tiene >= 2 núcleos.
    limite_cpu_por_fraccion = max(1, int(math.floor(cpus * max_uso_cpu)))
    limite_cpu = (
        min(limite_cpu_por_fraccion, cpus - 1) if cpus >= 2 else 1
    )
    limite_cpu = max(1, limite_cpu)

    limite_ram: int | None = None
    if ram_disponible_mb is not None:
        ram_usable = max(0, int(ram_disponible_mb) - ram_libre_reserva_mb)
        limite_ram = max(1, int(ram_usable // ram_por_worker_mb))

    if total_tareas <= 1:
        return PlanRecursosPreprocesamiento(
            cpus_detectados=cpus,
            ram_disponible_mb=ram_disponible_mb,
            limite_cpu=limite_cpu,
            limite_ram=limite_ram,
            workers_solicitados=workers_solicitados,
            workers_efectivos=1,
            motivo_limite="tareas",
        )

    if workers_solicitados == 1:
        return PlanRecursosPreprocesamiento(
            cpus_detectados=cpus,
            ram_disponible_mb=ram_disponible_mb,
            limite_cpu=limite_cpu,
            limite_ram=limite_ram,
            workers_solicitados=1,
            workers_efectivos=1,
            motivo_limite="serie",
        )

    candidatos: list[tuple[int, str]] = [(total_tareas, "tareas"), (limite_cpu, "limite_cpu")]
    if limite_ram is not None:
        candidatos.append((limite_ram, "limite_ram"))

    if workers_solicitados is None:
        candidatos.append((max_workers_auto, "auto_max_workers"))
        prioridad = {
            "tareas": 0,
            "limite_ram": 1,
            "limite_cpu": 2,
            "auto_max_workers": 3,
        }
    else:
        candidatos.append((int(workers_solicitados), "solicitado"))
        prioridad = {
            "tareas": 0,
            "solicitado": 1,
            "limite_ram": 2,
            "limite_cpu": 3,
        }

    # Escoge el mínimo valor; en empates usa la prioridad determinista.
    valor_minimo = min(valor for valor, _ in candidatos)
    motivos_minimos = [motivo for valor, motivo in candidatos if valor == valor_minimo]
    motivo = min(motivos_minimos, key=lambda item: prioridad[item])
    workers_efectivos = max(1, valor_minimo)

    if (
        workers_solicitados is not None
        and workers_solicitados > workers_efectivos
        and motivo in ("limite_cpu", "limite_ram")
    ):
        logger.warning(
            "workers solicitados (%d) acotado a %d por %s "
            "(cpus=%d, limite_cpu=%d, ram_disponible_mb=%s, limite_ram=%s)",
            workers_solicitados,
            workers_efectivos,
            motivo,
            cpus,
            limite_cpu,
            ram_disponible_mb,
            limite_ram,
        )

    return PlanRecursosPreprocesamiento(
        cpus_detectados=cpus,
        ram_disponible_mb=ram_disponible_mb,
        limite_cpu=limite_cpu,
        limite_ram=limite_ram,
        workers_solicitados=workers_solicitados,
        workers_efectivos=workers_efectivos,
        motivo_limite=motivo,
    )
