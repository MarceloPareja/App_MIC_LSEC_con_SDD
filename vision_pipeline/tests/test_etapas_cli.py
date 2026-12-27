"""Pruebas de configuración de etapas, perfiles, CLI y reglas de .gitignore."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vision_pipeline.cli import build_parser
from vision_pipeline.etapas.configuracion import (
    ErrorConfiguracionEtapa,
    cargar_config_etapas,
    confirmar_salida_configurada,
    resolver_rutas,
    validar_configuracion_etapas,
)
from vision_pipeline.etapas.manifests import ErrorSalidaNoAutorizada

RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
RAIZ_REPO = RAIZ_PROYECTO.parent


def test_configuracion_por_defecto_valida_etapas_y_perfil_cpu() -> None:
    config = cargar_config_etapas(RAIZ_PROYECTO / "config" / "etapas.json")
    assert config.schema_version == "1.0"
    assert config.preprocesamiento.estrategia == "uniform"
    assert config.entrenamiento.perfil == "cpu"
    assert config.entrenamiento.epocas > 0
    assert config.entrenamiento.tasa_aprendizaje > 0
    assert config.aumentacion.particiones.regla == "proporciones"
    assert set(config.aumentacion.particiones.proporciones or {}) == {
        "entrenamiento",
        "validacion",
        "prueba",
    }


def test_estrategia_unica_y_perfil_gpu_se_validan(tmp_path: Path) -> None:
    base = json.loads(
        (RAIZ_PROYECTO / "config" / "etapas.json").read_text(encoding="utf-8")
    )
    base["preprocesamiento"]["estrategia"] = "motion"
    base["entrenamiento"]["perfil"] = "gpu"
    config = validar_configuracion_etapas(base)
    assert config.preprocesamiento.estrategia == "motion"
    assert config.entrenamiento.perfil == "gpu"

    invalida = json.loads(json.dumps(base))
    invalida["preprocesamiento"]["estrategia"] = "inventada"
    with pytest.raises(ErrorConfiguracionEtapa):
        validar_configuracion_etapas(invalida)

    invalida = json.loads(json.dumps(base))
    invalida["entrenamiento"]["perfil"] = "tpu"
    with pytest.raises(ErrorConfiguracionEtapa):
        validar_configuracion_etapas(invalida)

    invalida = json.loads(json.dumps(base))
    invalida["preprocesamiento"]["estrategia"] = ["uniform", "motion"]
    with pytest.raises(ErrorConfiguracionEtapa):
        validar_configuracion_etapas(invalida)


def test_salida_configurada_restringe_reemplazo(tmp_path: Path) -> None:
    config = cargar_config_etapas(RAIZ_PROYECTO / "config" / "etapas.json")
    rutas = resolver_rutas(config, base_dir=tmp_path)
    assert rutas.preprocesamiento_salida == (tmp_path / ".." / "dataset_out").resolve()
    confirmar_salida_configurada(
        rutas.preprocesamiento_salida,
        etapa="preprocesamiento",
        config=config,
        base_dir=tmp_path,
    )
    with pytest.raises(ErrorSalidaNoAutorizada):
        confirmar_salida_configurada(
            tmp_path / "otra_salida",
            etapa="preprocesamiento",
            config=config,
            base_dir=tmp_path,
        )


def test_gitignore_cubre_salidas_y_entornos() -> None:
    contenido = (RAIZ_REPO / ".gitignore").read_text(encoding="utf-8")
    for patron in ("dataset_augmented/", "dataset_augmented_*/", ".venv-*/"):
        assert patron in contenido


def test_cli_registra_etapa_con_cuatro_comandos() -> None:
    parser = build_parser()
    for comando in ("extraer", "aumentar", "entrenar", "inferir"):
        args = parser.parse_args(["etapa", comando, "--config", "config/etapas.json"])
        assert args.command == "etapa"
        assert args.etapa == comando
    args = parser.parse_args(
        ["etapa", "inferir", "--config", "config/etapas.json", "--video", "video.mp4"]
    )
    assert args.video == "video.mp4"
