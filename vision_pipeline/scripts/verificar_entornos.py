"""Instala locks en entornos temporales y comprueba el aislamiento de cada etapa."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
PERFILES = ("preprocesamiento", "aumentacion", "entrenamiento-cpu", "entrenamiento-gpu", "inferencia")
DEPENDENCIAS_PROHIBIDAS = {
    # MediaPipe declara Matplotlib como dependencia transitiva; ese solapamiento
    # es upstream y no incorpora la etapa de gráficas como dependencia directa.
    "preprocesamiento": ("tensorflow", "keras", "ai_edge_litert"),
    "aumentacion": ("tensorflow", "keras", "mediapipe", "cv2", "ai_edge_litert"),
    "entrenamiento-cpu": ("mediapipe", "cv2", "ai_edge_litert"),
    "entrenamiento-gpu": ("mediapipe", "cv2", "ai_edge_litert"),
    "inferencia": ("tensorflow", "keras", "sklearn"),
}


def ejecutar(comando: list[str], *, entorno: str) -> None:
    print("$ " + " ".join(comando), flush=True)
    subprocess.run(
        comando,
        cwd=RAIZ,
        check=True,
        text=True,
        env={**os.environ, "VIRTUAL_ENV": entorno},
    )


def validar_perfil(perfil: str, directorio_temporal: Path) -> Path:
    if perfil == "entrenamiento-gpu" and not sys.platform.startswith("linux"):
        raise RuntimeError("entrenamiento-gpu requiere Linux con CUDA 13")
    carpeta = directorio_temporal / perfil
    venv.EnvBuilder(with_pip=True, clear=True).create(carpeta)
    python = carpeta / ("Scripts/python.exe" if platform.system() == "Windows" else "bin/python")
    ejecutar(
        [str(python), "-m", "pip", "install", "--require-hashes", "-r", f"requirements/{perfil}.lock"],
        entorno=str(carpeta),
    )
    ejecutar([str(python), "-m", "pip", "install", "-e", ".", "--no-deps"], entorno=str(carpeta))
    prohibidas = ",".join(DEPENDENCIAS_PROHIBIDAS[perfil])
    codigo = (
        "import importlib.util; "
        f"prohibidas={prohibidas!r}.split(','); "
        "presentes=[nombre for nombre in prohibidas if importlib.util.find_spec(nombre)]; "
        "assert not presentes, f'dependencias cruzadas: {presentes}'"
    )
    ejecutar([str(python), "-c", codigo], entorno=str(carpeta))
    if perfil == "entrenamiento-gpu":
        codigo_gpu = (
            "import tensorflow as tf; "
            "gpus=tf.config.list_physical_devices('GPU'); "
            "assert gpus, 'TensorFlow no detecta una GPU CUDA 13'"
        )
        ejecutar([str(python), "-c", codigo_gpu], entorno=str(carpeta))
    ejecutar([str(python), "-m", "vision_pipeline", "etapa", "--help"], entorno=str(carpeta))
    print(f"OK: {perfil}", flush=True)
    return python


def validar_exportacion_y_runtime(
    python_entrenamiento: Path,
    python_inferencia: Path | None,
    directorio_temporal: Path,
) -> None:
    paquetes = directorio_temporal / "paquetes-tflite"
    codigo_exportar = r'''
from pathlib import Path
import sys
from vision_pipeline.clasificacion.datos import cargar_configuracion
from vision_pipeline.clasificacion.exportacion import exportar_paquete
from vision_pipeline.clasificacion.red import crear_modelo
raiz = Path(sys.argv[1])
config = cargar_configuracion()
for modo in ("puntos", "regiones"):
    modelo = crear_modelo(2, config, modo=modo)
    exportar_paquete(modelo, ["A", "B"], raiz / modo, modo=modo, config=config)
    print(f"Paquete exportado: {modo}", flush=True)
'''
    ejecutar(
        [str(python_entrenamiento), "-c", codigo_exportar, str(paquetes)],
        entorno=str(python_entrenamiento.parent.parent),
    )
    if python_inferencia is None:
        print("AVISO: no se carga el modelo; incluye --perfil inferencia para probar LiteRT.")
        return
    codigo_cargar = r'''
import sys
from vision_pipeline.clasificacion.inferencia import InterpreteTFLite, validar_paquete
paquete = validar_paquete(sys.argv[1])
interprete = InterpreteTFLite(paquete.ruta_modelo)
assert interprete.runtime == "ai-edge-litert", interprete.runtime
print(f"Paquete validado con {interprete.runtime}: {paquete.paquete.modo}", flush=True)
'''
    for modo in ("puntos", "regiones"):
        ejecutar(
            [str(python_inferencia), "-c", codigo_cargar, str(paquetes / modo)],
            entorno=str(python_inferencia.parent.parent),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--perfil",
        action="append",
        choices=PERFILES,
        help="Perfil que se verifica; puede repetirse. Por defecto, perfiles compatibles con esta plataforma.",
    )
    argumentos = parser.parse_args()
    if sys.version_info[:2] not in {(3, 11), (3, 12), (3, 13)}:
        print("ERROR: usa Python 3.11, 3.12 o 3.13", file=sys.stderr)
        return 1
    perfiles = argumentos.perfil or [
        "preprocesamiento",
        "aumentacion",
        "entrenamiento-cpu",
        "inferencia",
        *(["entrenamiento-gpu"] if sys.platform.startswith("linux") else []),
    ]
    try:
        with tempfile.TemporaryDirectory(prefix="vision-pipeline-entornos-") as temporal:
            directorio_temporal = Path(temporal)
            interpretes: dict[str, Path] = {}
            for perfil in perfiles:
                interpretes[perfil] = validar_perfil(perfil, directorio_temporal)
            perfiles_entrenamiento = [
                nombre for nombre in ("entrenamiento-cpu", "entrenamiento-gpu")
                if nombre in interpretes
            ]
            if perfiles_entrenamiento:
                validar_exportacion_y_runtime(
                    interpretes[perfiles_entrenamiento[0]],
                    interpretes.get("inferencia"),
                    directorio_temporal,
                )
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Verificación completa: {len(perfiles)} perfil(es)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
