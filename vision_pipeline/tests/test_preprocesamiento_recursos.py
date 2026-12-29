"""Pruebas TDD de configuración, contrato y límites seguros de CPU/RAM para preprocesamiento."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from vision_pipeline.etapas.comun import resumir_rendimiento
from vision_pipeline.etapas.configuracion import (
    ForwardFillConfig,
    PreprocesamientoConfig,
    RecursosPreprocesamientoConfig,
)
from vision_pipeline.etapas.manifests import _validar_rendimiento

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_CONFIG_PATH = (
    REPO_ROOT
    / "specs"
    / "011-preprocesamiento-paralelo-forward-fill"
    / "contracts"
    / "preprocesamiento-config.schema.json"
)
ETAPAS_JSON_PATH = REPO_ROOT / "vision_pipeline" / "config" / "etapas.json"


# --- T003: Contrato y validación de configuración ---


def test_preprocesamiento_config_defaults_retrocompatibles() -> None:
    cfg = PreprocesamientoConfig()
    assert cfg.workers is None
    assert cfg.recursos == RecursosPreprocesamientoConfig(
        max_uso_cpu=0.75,
        max_workers_auto=4,
        ram_por_worker_mb=768,
        ram_libre_reserva_mb=2048,
    )
    assert cfg.forward_fill == ForwardFillConfig(habilitado=False, umbral_confianza=0.5)


def test_forward_fill_acepta_atajo_booleano_y_objeto() -> None:
    cfg_true = PreprocesamientoConfig(forward_fill=True)
    assert cfg_true.forward_fill.habilitado is True
    assert cfg_true.forward_fill.umbral_confianza == 0.5

    cfg_false = PreprocesamientoConfig(forward_fill=False)
    assert cfg_false.forward_fill.habilitado is False

    cfg_obj = PreprocesamientoConfig(
        forward_fill={"habilitado": True, "umbral_confianza": 0.65}
    )
    assert cfg_obj.forward_fill.habilitado is True
    assert cfg_obj.forward_fill.umbral_confianza == pytest.approx(0.65)


@pytest.mark.parametrize("workers_invalido", [0, -2, True, 1.5, "4"])
def test_preprocesamiento_rechaza_workers_invalidos(workers_invalido: object) -> None:
    with pytest.raises(ValidationError):
        PreprocesamientoConfig(workers=workers_invalido)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_uso_cpu": 0.0},
        {"max_uso_cpu": -0.5},
        {"max_uso_cpu": 1.2},
        {"max_uso_cpu": float("nan")},
        {"max_uso_cpu": float("inf")},
        {"max_workers_auto": 0},
        {"ram_por_worker_mb": 64},
        {"ram_libre_reserva_mb": -1},
        {"campo_extra": 1},
    ],
)
def test_recursos_config_rechaza_valores_fuera_de_rango(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        RecursosPreprocesamientoConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"umbral_confianza": -0.01},
        {"umbral_confianza": 1.01},
        {"umbral_confianza": float("nan")},
        {"umbral_confianza": float("inf")},
        {"habilitado": "si"},
        {"campo_extra": True},
    ],
)
def test_forward_fill_config_rechaza_valores_invalidos(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        ForwardFillConfig(**kwargs)


def test_resumir_rendimiento_con_duracion_total_y_condiciones_estrictas() -> None:
    bloque = resumir_rendimiento(
        [400.0, 420.0, 380.0, 400.0],
        unidad="muestra",
        descripcion_carga="ejecución paralela controlada",
        duracion_total_ms=500.0,
        condiciones_extra={"workers_efectivos": 4, "motivo_limite": "auto_max_workers"},
    )
    # _validar_rendimiento exige exactamente 5 claves y solo str en condiciones
    _validar_rendimiento(bloque)
    assert set(bloque) == {
        "unidad",
        "latencia_ms_media",
        "latencia_ms_p95",
        "tasa_unidad_s",
        "condiciones",
    }
    assert bloque["tasa_unidad_s"] == pytest.approx(8.0, rel=1e-3)
    assert bloque["condiciones"]["workers_efectivos"] == "4"
    assert bloque["condiciones"]["duracion_total_ms"] == "500.0"
    assert bloque["condiciones"]["motivo_limite"] == "auto_max_workers"


# --- T006: Plan de recursos seguro (CPU y RAM) ---


def test_resolver_plan_recursos_serie_con_una_tarea_o_worker_uno() -> None:
    from vision_pipeline.dataset.recursos import resolver_plan_recursos

    recursos = RecursosPreprocesamientoConfig()

    plan_una = resolver_plan_recursos(
        workers_solicitados=None,
        total_tareas=1,
        recursos=recursos,
        cpus_disponibles=16,
        ram_disponible_mb=16384,
    )
    assert plan_una.workers_efectivos == 1
    assert plan_una.motivo_limite == "tareas"

    plan_serie = resolver_plan_recursos(
        workers_solicitados=1,
        total_tareas=10,
        recursos=recursos,
        cpus_disponibles=16,
        ram_disponible_mb=16384,
    )
    assert plan_serie.workers_efectivos == 1
    assert plan_serie.motivo_limite == "serie"


def test_resolver_plan_recursos_respeta_limite_cpu_y_deja_nucleo_libre() -> None:
    from vision_pipeline.dataset.recursos import resolver_plan_recursos

    # 4 CPUs, max_uso_cpu=0.75 -> floor(3.0)=3, cpus-1=3 -> limite_cpu=3
    plan = resolver_plan_recursos(
        workers_solicitados=None,
        total_tareas=12,
        recursos=RecursosPreprocesamientoConfig(
            max_uso_cpu=0.75,
            max_workers_auto=8,
            ram_por_worker_mb=512,
            ram_libre_reserva_mb=1024,
        ),
        cpus_disponibles=4,
        ram_disponible_mb=16384,
    )
    assert plan.limite_cpu == 3
    assert plan.workers_efectivos == 3
    assert plan.motivo_limite == "limite_cpu"

    # 2 CPUs con max_uso_cpu=1.0 sigue reservando al menos 1 núcleo libre
    plan_dos = resolver_plan_recursos(
        workers_solicitados=None,
        total_tareas=10,
        recursos=RecursosPreprocesamientoConfig(max_uso_cpu=1.0, max_workers_auto=4),
        cpus_disponibles=2,
        ram_disponible_mb=16384,
    )
    assert plan_dos.limite_cpu == 1
    assert plan_dos.workers_efectivos == 1


def test_resolver_plan_recursos_respeta_umbral_ram_disponible() -> None:
    from vision_pipeline.dataset.recursos import resolver_plan_recursos

    # RAM disponible 3600 MB - reserva 2048 MB = 1552 MB // 768 MB = 2 workers
    plan = resolver_plan_recursos(
        workers_solicitados=None,
        total_tareas=20,
        recursos=RecursosPreprocesamientoConfig(
            max_uso_cpu=0.75,
            max_workers_auto=6,
            ram_por_worker_mb=768,
            ram_libre_reserva_mb=2048,
        ),
        cpus_disponibles=12,
        ram_disponible_mb=3600,
    )
    assert plan.limite_ram == 2
    assert plan.workers_efectivos == 2
    assert plan.motivo_limite == "limite_ram"

    # RAM por debajo de la reserva -> mínimo 1 worker (serie seguro)
    plan_baja = resolver_plan_recursos(
        workers_solicitados=None,
        total_tareas=20,
        recursos=RecursosPreprocesamientoConfig(ram_libre_reserva_mb=2048),
        cpus_disponibles=12,
        ram_disponible_mb=1500,
    )
    assert plan_baja.limite_ram == 1
    assert plan_baja.workers_efectivos == 1


def test_resolver_plan_recursos_tope_auto_y_acotado_de_workers_explicitos() -> None:
    from vision_pipeline.dataset.recursos import resolver_plan_recursos

    recursos = RecursosPreprocesamientoConfig(
        max_uso_cpu=0.75,
        max_workers_auto=4,
        ram_por_worker_mb=768,
        ram_libre_reserva_mb=2048,
    )
    plan_auto = resolver_plan_recursos(
        workers_solicitados=None,
        total_tareas=50,
        recursos=recursos,
        cpus_disponibles=16,
        ram_disponible_mb=32768,
    )
    assert plan_auto.workers_efectivos == 4
    assert plan_auto.motivo_limite == "auto_max_workers"

    # Usuario pide 10 workers en equipo con 8 CPUs (limite_cpu=6) y RAM para 3 -> acota a 3
    plan_acotado = resolver_plan_recursos(
        workers_solicitados=10,
        total_tareas=50,
        recursos=recursos,
        cpus_disponibles=8,
        ram_disponible_mb=2048 + 3 * 768,
    )
    assert plan_acotado.workers_solicitados == 10
    assert plan_acotado.workers_efectivos == 3
    assert plan_acotado.motivo_limite == "limite_ram"

    # Usuario pide 6 workers con recursos suficientes -> respeta 6 aunque max_workers_auto sea 4
    plan_explicito = resolver_plan_recursos(
        workers_solicitados=6,
        total_tareas=50,
        recursos=recursos,
        cpus_disponibles=16,
        ram_disponible_mb=32768,
    )
    assert plan_explicito.workers_efectivos == 6
    assert plan_explicito.motivo_limite == "solicitado"


def test_resolver_plan_recursos_fallback_sin_ram_consultable() -> None:
    from vision_pipeline.dataset.recursos import resolver_plan_recursos

    plan = resolver_plan_recursos(
        workers_solicitados=None,
        total_tareas=10,
        recursos=RecursosPreprocesamientoConfig(max_uso_cpu=0.75, max_workers_auto=4),
        cpus_disponibles=8,
        ram_disponible_mb=None,
        detectar_ram=False,
    )
    assert plan.ram_disponible_mb is None
    assert plan.limite_ram is None
    assert plan.workers_efectivos == 4
    assert plan.motivo_limite == "auto_max_workers"


# --- T019: Contrato JSON Schema ---


def test_etapas_json_cumple_esquema_preprocesamiento_011() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    esquema = json.loads(SCHEMA_CONFIG_PATH.read_text(encoding="utf-8"))
    datos_etapas = json.loads(ETAPAS_JSON_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=datos_etapas["preprocesamiento"], schema=esquema)
