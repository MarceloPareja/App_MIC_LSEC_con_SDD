"""Pruebas de perfiles CPU/GPU, locks y trazabilidad de versiones (US3)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from vision_pipeline.etapas.comun import ErrorEtapa
from vision_pipeline.etapas.entrenamiento import validar_entorno_entrenamiento

RAIZ = Path(__file__).resolve().parents[1]
REQUISITOS = RAIZ / "requirements"


def _entorno_cpu() -> dict:
    return {
        "plataforma": "win32",
        "distribuciones": {
            "tensorflow": "2.22.0",
            "keras": "3.11.0",
            "numpy": "2.1.3",
        },
        "gpu_disponible": False,
    }


def test_perfil_cpu_valida_y_registra_versiones() -> None:
    resultado = validar_entorno_entrenamiento("cpu", **_entorno_cpu())
    assert resultado["perfil"] == "cpu"
    assert resultado["perfil_efectivo"] == "cpu"
    dependencias = resultado["dependencias"]
    assert dependencias["tensorflow"] == "2.22.0"
    assert dependencias["keras"] == "3.11.0"
    assert dependencias["numpy"] == "2.1.3"
    assert dependencias["python"]
    assert "cuda" not in dependencias


def test_perfil_gpu_rechaza_windows_sin_fallback() -> None:
    entorno = {
        "plataforma": "win32",
        "distribuciones": {
            "tensorflow-cuda13": "2.22.1",
            "keras": "3.11.0",
            "numpy": "2.1.3",
        },
        "gpu_disponible": True,
    }
    with pytest.raises(ErrorEtapa) as excinfo:
        validar_entorno_entrenamiento("gpu", **entorno)
    assert excinfo.value.codigo == "perfil_incompatible"
    assert "Linux" in str(excinfo.value)


def test_perfil_gpu_linux_requiere_distribucion_cuda13_gpu_y_registra_cuda() -> None:
    entorno = {
        "plataforma": "linux",
        "distribuciones": {
            "tensorflow-cuda13": "2.22.1",
            "keras": "3.11.0",
            "numpy": "2.1.3",
            "nvidia-cuda-runtime-cu13": "13.0.48",
        },
        "gpu_disponible": True,
    }
    resultado = validar_entorno_entrenamiento("gpu", **entorno)
    assert resultado["perfil_efectivo"] == "gpu"
    dependencias = resultado["dependencias"]
    assert dependencias["tensorflow-cuda13"] == "2.22.1"
    assert dependencias["cuda"] == "13.0.48"
    assert dependencias["keras"] == "3.11.0"
    assert dependencias["numpy"] == "2.1.3"

    sin_gpu = dict(entorno, gpu_disponible=False)
    with pytest.raises(ErrorEtapa) as excinfo:
        validar_entorno_entrenamiento("gpu", **sin_gpu)
    assert excinfo.value.codigo == "gpu_no_disponible"

    sin_dist = dict(entorno)
    sin_dist["distribuciones"] = {
        "tensorflow": "2.22.1",
        "keras": "3.11.0",
        "numpy": "2.1.3",
    }
    with pytest.raises(ErrorEtapa) as excinfo:
        validar_entorno_entrenamiento("gpu", **sin_dist)
    assert excinfo.value.codigo == "dependencia_ausente"


def test_perfiles_combinados_se_rechazan() -> None:
    entorno = {
        "plataforma": "linux",
        "distribuciones": {
            "tensorflow": "2.22.0",
            "tensorflow-cuda13": "2.22.1",
            "keras": "3.11.0",
            "numpy": "2.1.3",
        },
        "gpu_disponible": True,
    }
    with pytest.raises(ErrorEtapa) as excinfo:
        validar_entorno_entrenamiento("cpu", **entorno)
    assert excinfo.value.codigo == "perfiles_combinados"
    with pytest.raises(ErrorEtapa) as excinfo:
        validar_entorno_entrenamiento("gpu", **entorno)
    assert excinfo.value.codigo == "perfiles_combinados"


def test_cpu_sin_tensorflow_falla_con_dependencia_ausente() -> None:
    entorno = {
        "plataforma": "win32",
        "distribuciones": {"keras": "3.11.0", "numpy": "2.1.3"},
        "gpu_disponible": False,
    }
    with pytest.raises(ErrorEtapa) as excinfo:
        validar_entorno_entrenamiento("cpu", **entorno)
    assert excinfo.value.codigo == "dependencia_ausente"
    assert "entrenamiento-cpu" in str(excinfo.value)


def test_perfil_invalido_se_rechaza() -> None:
    with pytest.raises(ErrorEtapa):
        validar_entorno_entrenamiento("tpu", **_entorno_cpu())


def test_extras_y_requisitos_cpu_gpu_coherentes() -> None:
    datos = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))
    extras = datos["project"]["optional-dependencies"]
    cpu = " ".join(extras["entrenamiento-cpu"]).lower()
    gpu = " ".join(extras["entrenamiento-gpu"]).lower()
    assert "tensorflow>=2.22,<2.23" in cpu
    assert "keras" in cpu and "numpy" in cpu
    assert "tensorflow-cuda13[and-cuda]>=2.22.1,<2.23" in gpu
    assert "linux" in gpu and "keras" in gpu and "numpy" in gpu
    assert "clasificacion" in extras
    assert "tensorflow==2.16.1" in " ".join(extras["clasificacion"]).lower()

    texto_cpu_in = (REQUISITOS / "entrenamiento-cpu.in").read_text(encoding="utf-8")
    texto_gpu_in = (REQUISITOS / "entrenamiento-gpu.in").read_text(encoding="utf-8")
    assert "tensorflow>=2.22,<2.23" in texto_cpu_in
    assert "tensorflow-cuda13" in texto_gpu_in and "linux" in texto_gpu_in
    assert "keras" in texto_cpu_in and "numpy" in texto_cpu_in
    assert "keras" in texto_gpu_in and "numpy" in texto_gpu_in

    lock_cpu = (REQUISITOS / "entrenamiento-cpu.lock").read_text(encoding="utf-8")
    lock_gpu = (REQUISITOS / "entrenamiento-gpu.lock").read_text(encoding="utf-8")
    assert "tensorflow==2.22" in lock_cpu
    assert "--hash=sha256:" in lock_cpu
    assert "tensorflow-cuda13" in lock_gpu
    assert "--hash=sha256:" in lock_gpu


def test_manifest_entrenamiento_registra_perfil_y_versiones(
    tmp_path: Path,
) -> None:
    # Se valida aquí la forma del bloque que la etapa incorpora al manifest.
    from vision_pipeline.etapas.configuracion import validar_configuracion_etapas
    from vision_pipeline.etapas.manifests import crear_manifest, marcar_completado

    datos = json.loads((RAIZ / "config" / "etapas.json").read_text(encoding="utf-8"))
    config = validar_configuracion_etapas(datos)
    entorno = validar_entorno_entrenamiento("cpu", **_entorno_cpu())
    manifest = crear_manifest(
        "entrenamiento",
        {
            "entrenamiento": {
                "perfil": config.entrenamiento.perfil,
                "perfil_efectivo": entorno["perfil_efectivo"],
                "epocas": config.entrenamiento.epocas,
                "tasa_aprendizaje": config.entrenamiento.tasa_aprendizaje,
            }
        },
        dependencias={**entorno["dependencias"]},
    )
    marcar_completado(manifest, salidas=[])
    assert manifest["configuration"]["entrenamiento"]["perfil_efectivo"] == "cpu"
    assert manifest["dependencies"]["tensorflow"] == "2.22.0"
    assert manifest["dependencies"]["keras"] == "3.11.0"
    assert manifest["dependencies"]["numpy"] == "2.1.3"
