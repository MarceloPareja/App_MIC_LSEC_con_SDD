"""Regenera las salidas de encuadre con procesos aislados y límites de recursos."""

from __future__ import annotations

import argparse
import json
from statistics import median
import time
from types import SimpleNamespace

from vision_pipeline.dataset.builder import DatasetBuilder
from vision_pipeline.dataset.config import load_dataset_config
from vision_pipeline.dataset.discovery import discover_inventory
from vision_pipeline.dataset.recursos import resolver_plan_recursos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/dataset.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--strategies",
        default=None,
        help="Lista separada por comas; por defecto usa config.sampling.strategies",
    )
    parser.add_argument("--force", action="store_true", help="Sobrescribe las salidas existentes")
    argumentos = parser.parse_args()
    if argumentos.workers < 1:
        parser.error("--workers debe ser mayor que cero")
    config = load_dataset_config(argumentos.config)
    estrategias = (
        [item.strip() for item in argumentos.strategies.split(",") if item.strip()]
        if argumentos.strategies
        else None
    )
    inventario = discover_inventory(config, dataset_root=config.dataset.root)
    plan = resolver_plan_recursos(
        total_tareas=len(inventario.lexical_level) + len(inventario.fruits_subset),
        workers_solicitados=argumentos.workers,
        recursos=SimpleNamespace(),
    )
    print(plan.a_diccionario(), flush=True)
    inicio = time.perf_counter()
    resultado = DatasetBuilder(config).build(
        strategies=estrategias,
        force=argumentos.force,
        workers=plan.workers_efectivos,
        inventory=inventario,
    )
    duracion_total_s = time.perf_counter() - inicio
    latencias_s = sorted(valor / 1000.0 for valor in resultado.latencias_ms)
    resumen_tiempos = {
        "estrategias": estrategias or list(config.sampling.strategies),
        "workers_efectivos": plan.workers_efectivos,
        "muestras_medidas": len(latencias_s),
        "duracion_total_s": round(duracion_total_s, 3),
        "mediana_completa_s": round(median(latencias_s), 4) if latencias_s else None,
        "p95_completa_s": (
            round(latencias_s[int(0.95 * (len(latencias_s) - 1))], 4)
            if latencias_s
            else None
        ),
        "rendimiento_muestras_por_min": (
            round(len(latencias_s) / (duracion_total_s / 60.0), 2)
            if duracion_total_s > 0
            else None
        ),
    }
    print(json.dumps(resumen_tiempos, ensure_ascii=False, indent=2), flush=True)
    print(resultado.summary.model_dump_json(indent=2), flush=True)


if __name__ == "__main__":
    main()
