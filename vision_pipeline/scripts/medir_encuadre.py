"""Mide el análisis y la inferencia de encuadre sobre videos locales sin exportarlos."""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import time
from pathlib import Path

import cv2
import mediapipe
import numpy

from vision_pipeline.dataset.analyzer import VideoAnalyzer
from vision_pipeline.dataset.config import load_dataset_config
from vision_pipeline.dataset.models import SampleRef
from vision_pipeline.landmarks import MediaPipeLandmarker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/dataset.json"))
    parser.add_argument("--videos", type=Path, default=Path("../test_videos"))
    args = parser.parse_args()
    config = load_dataset_config(args.config)
    config.landmarks.auto_download = False
    latencias: list[float] = []

    class DetectorMedido:
        def __init__(self, configuracion):
            self.detector = MediaPipeLandmarker(configuracion)

        def detect(self, cuadro, tiempo):
            inicio = time.perf_counter()
            try:
                return self.detector.detect(cuadro, tiempo)
            finally:
                latencias.append(time.perf_counter() - inicio)

        def close(self):
            self.detector.close()

    tiempos = []
    cuadros = 0
    videos = sorted(args.videos.rglob("*.mp4"))
    if not videos:
        parser.error("No se encontraron videos MP4")
    for indice, video in enumerate(videos, 1):
        captura = cv2.VideoCapture(str(video))
        try:
            duracion = max(
                1,
                captura.get(cv2.CAP_PROP_FRAME_COUNT)
                / max(1, captura.get(cv2.CAP_PROP_FPS)) * 1000,
            )
        finally:
            captura.release()
        muestra = SampleRef(
            sample_id=f"prueba_{indice}",
            subset="lexical_level",
            class_label="prueba",
            class_slug="prueba",
            video_path=video,
            label_source="manifest",
            duration_ms=duracion,
        )
        resultado = VideoAnalyzer(config, landmarker_factory=DetectorMedido).analyze(muestra)
        tiempos.append(resultado.elapsed_ms / 1000)
        cuadros += resultado.frames_processed

    print(f"Sistema: {platform.platform()}, CPU: {platform.processor()}, "
          f"núcleos lógicos: {os.cpu_count()}")
    print(f"Python {platform.python_version()}, OpenCV {cv2.__version__}, "
          f"MediaPipe {mediapipe.__version__}, NumPy {numpy.__version__}")
    print(f"Videos: {len(tiempos)}, cuadros: {cuadros}, "
          f"mediana s/video: {statistics.median(tiempos):.3f}")
    print(f"Pipeline: {cuadros / sum(tiempos):.3f} cuadros/s")
    if latencias:
        print(f"Inferencia: {len(latencias)} llamadas, "
              f"latencia mediana {statistics.median(latencias) * 1000:.3f} ms, "
              f"{len(latencias) / sum(latencias):.3f} llamadas/s")


if __name__ == "__main__":
    main()
