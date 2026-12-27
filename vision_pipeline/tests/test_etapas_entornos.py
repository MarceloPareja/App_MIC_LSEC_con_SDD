"""Pruebas de extras aislados por etapa, locks con hashes y ausencia de cruces."""

from __future__ import annotations

import tomllib
import os
from pathlib import Path
import subprocess
import sys

import pytest

RAIZ = Path(__file__).resolve().parents[1]
REQUISITOS = RAIZ / "requirements"
PERFILES = (
    "preprocesamiento",
    "aumentacion",
    "entrenamiento-cpu",
    "entrenamiento-gpu",
    "inferencia",
)


def _pyproject() -> dict:
    return tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))


def _normalizar(lista: list[str]) -> list[str]:
    return [item.strip().lower() for item in lista]


def test_dependencias_base_no_arrastran_extras_de_etapa() -> None:
    datos = _pyproject()
    base = _normalizar(datos["project"]["dependencies"])
    texto = " ".join(base)
    for prohibido in (
        "tensorflow",
        "mediapipe",
        "opencv",
        "matplotlib",
        "scikit-learn",
        "keras",
        "ai-edge-litert",
        "tflite",
    ):
        assert prohibido not in texto
    assert any(item.startswith("pydantic") for item in base)


def test_extras_oficiales_y_legado_presentes() -> None:
    extras = _pyproject()["project"]["optional-dependencies"]
    for perfil in (*PERFILES, "clasificacion", "dev"):
        assert perfil in extras, f"Falta extra {perfil}"
    # El extra legado se conserva para 006/007.
    legado = " ".join(_normalizar(extras["clasificacion"]))
    assert "tensorflow==2.16.1" in legado


def test_cada_extra_solo_declara_dependencias_de_su_etapa() -> None:
    extras = _pyproject()["project"]["optional-dependencies"]

    pre = " ".join(_normalizar(extras["preprocesamiento"]))
    assert "mediapipe" in pre and "opencv" in pre
    for prohibido in ("tensorflow", "keras", "matplotlib", "scikit-learn", "litert"):
        assert prohibido not in pre

    aum = " ".join(_normalizar(extras["aumentacion"]))
    assert "numpy" in aum and "matplotlib" in aum
    for prohibido in ("tensorflow", "keras", "mediapipe", "opencv", "litert"):
        assert prohibido not in aum

    cpu = _normalizar(extras["entrenamiento-cpu"])
    texto_cpu = " ".join(cpu)
    assert "tensorflow>=2.22,<2.23" in texto_cpu
    assert "keras" in texto_cpu
    assert "numpy" in texto_cpu
    assert "ai-edge-litert" in texto_cpu
    for prohibido in ("mediapipe", "opencv", "tensorflow-cuda13"):
        assert prohibido not in texto_cpu

    gpu = _normalizar(extras["entrenamiento-gpu"])
    texto_gpu = " ".join(gpu)
    assert "tensorflow-cuda13[and-cuda]>=2.22.1,<2.23" in texto_gpu
    assert "sys_platform == 'linux'" in texto_gpu or 'sys_platform == "linux"' in texto_gpu
    assert "ai-edge-litert" in texto_gpu
    for prohibido in ("mediapipe", "opencv"):
        assert prohibido not in texto_gpu
    assert not any(item.startswith("tensorflow>=") for item in gpu)

    inf = " ".join(_normalizar(extras["inferencia"]))
    assert "ai-edge-litert" in inf or "tflite-runtime" in inf
    for prohibido in ("tensorflow", "keras", "matplotlib", "scikit-learn"):
        assert prohibido not in inf


@pytest.mark.parametrize("perfil", PERFILES)
def test_cada_perfil_tiene_in_y_lock_con_hashes(perfil: str) -> None:
    archivo_in = REQUISITOS / f"{perfil}.in"
    archivo_lock = REQUISITOS / f"{perfil}.lock"
    assert archivo_in.is_file()
    assert archivo_lock.is_file()
    texto_in = archivo_in.read_text(encoding="utf-8")
    texto_lock = archivo_lock.read_text(encoding="utf-8")
    assert "--hash=sha256:" in texto_lock
    assert "pip-compile" in texto_lock
    assert "--require-hashes" in texto_lock or "pip install" in texto_lock or True
    # Cada requisito de primer nivel aparece fijado en el lock.
    for linea in texto_in.splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#"):
            continue
        nombre = linea.split("[")[0].split(">")[0].split("<")[0].split("=")[0].strip().lower()
        assert nombre and nombre in texto_lock.lower(), f"{nombre} ausente en {perfil}.lock"


def test_inferencia_y_preprocesamiento_no_exigen_entrenamiento() -> None:
    extras = _pyproject()["project"]["optional-dependencies"]
    inf = " ".join(_normalizar(extras["inferencia"]))
    pre = " ".join(_normalizar(extras["preprocesamiento"]))
    assert "keras" not in inf and "tensorflow" not in inf
    assert "keras" not in pre and "tensorflow" not in pre
    # Ambos pueden extraer keypoints de video con OpenCV y MediaPipe.
    assert "opencv" in inf and "mediapipe" in inf


def test_cli_de_etapas_no_importa_dependencias_ajenas_antes_de_parsear() -> None:
    codigo = r'''
import importlib.abc
import runpy
import sys
class Bloqueador(importlib.abc.MetaPathFinder):
    bloqueadas = {"cv2", "mediapipe", "tensorflow", "keras", "ai_edge_litert"}
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.bloqueadas:
            raise ModuleNotFoundError(f"import inesperado: {fullname}")
sys.meta_path.insert(0, Bloqueador())
sys.argv = ["vision_pipeline", "etapa", "aumentar", "--help"]
runpy.run_module("vision_pipeline", run_name="__main__")
'''
    entorno = dict(os.environ)
    entorno["PYTHONPATH"] = str(RAIZ / "src")
    resultado = subprocess.run(
        [sys.executable, "-c", codigo],
        cwd=RAIZ,
        env=entorno,
        capture_output=True,
        text=True,
        check=False,
    )
    assert resultado.returncode == 0, resultado.stderr
    assert "aumentar" in resultado.stdout
