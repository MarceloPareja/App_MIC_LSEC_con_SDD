"""Benchmark reproducible de la construcción de dataset sobre un video.

Uso (desde ``vision_pipeline/``):

    python benchmarks/benchmark_dataset.py --video ruta/al/video_10s.mp4

El script monta un dataset temporal mínimo con un único video, ejecuta
``DatasetBuilder`` (análisis + cuatro variantes + ``processed.mp4``) y reporta
el tiempo total. Sirve para verificar SC-005 (< 30 s para un video de 10 s en
el CPU de referencia) sin depender de la estructura completa del dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vision_pipeline.dataset.analyzer import VideoAnalyzer  # noqa: E402
from vision_pipeline.dataset.builder import DatasetBuilder  # noqa: E402
from vision_pipeline.dataset.conditioning import VideoConditioner  # noqa: E402
from vision_pipeline.dataset.config import DatasetConfig  # noqa: E402
from vision_pipeline.landmarks.mediapipe_source import MediaPipeLandmarker  # noqa: E402


def _percentil(valores: list[float], p: float) -> float | None:
    if not valores:
        return None
    ordenados = sorted(valores)
    indice = min(len(ordenados) - 1, max(0, int(round((p / 100.0) * (len(ordenados) - 1)))))
    return round(ordenados[indice], 3)


def _resumen_latencias(valores: list[float]) -> dict[str, float | None]:
    if not valores:
        return {"p50_ms": None, "p95_ms": None, "media_ms": None}
    return {
        "p50_ms": _percentil(valores, 50),
        "p95_ms": _percentil(valores, 95),
        "media_ms": round(statistics.fmean(valores), 3),
    }


def _build_temp_dataset(root: Path, video: Path, sample_id: str) -> None:
    package = root / "lsec_lexical_level_1.0.0"
    target = package / "lexical_level" / "videos" / f"{sample_id}.mp4"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(video, target)
    manifest = package / "lexical_level" / "manifests" / "lexical_level_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "video_path",
                "label_clean",
                "status",
                "duration_seconds",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": sample_id,
                "video_path": f"lexical_level/videos/{sample_id}.mp4",
                "label_clean": "BENCHMARK",
                "status": "ok",
                "duration_seconds": "10.0",
            }
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--sample-id", default="vb_999999")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/dataset.json")
    parser.add_argument("--keep", action="store_true", help="Conserva las salidas")
    args = parser.parse_args()

    if not args.video.is_file():
        parser.error(f"No existe el video: {args.video}")

    raw = json.loads(args.config.read_text(encoding="utf-8"))
    video_capture = cv2.VideoCapture(str(args.video))
    video_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    video_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    video_fps = float(video_capture.get(cv2.CAP_PROP_FPS) or 0.0)
    video_capture.release()

    latencias_cuadro: list[float] = []
    latencias_inferencia: list[float] = []
    estado = {"inicio_cuadro": None}
    detectar_original = MediaPipeLandmarker.detect
    aplicar_original = VideoConditioner.apply

    def detectar_cronometrado(self, frame, timestamp_ms):
        inicio = time.perf_counter()
        try:
            return detectar_original(self, frame, timestamp_ms)
        finally:
            fin = time.perf_counter()
            latencias_inferencia.append((fin - inicio) * 1000.0)
            if estado["inicio_cuadro"] is not None:
                latencias_cuadro.append((fin - estado["inicio_cuadro"]) * 1000.0)
                estado["inicio_cuadro"] = None

    def aplicar_cronometrado(self, frame, index, timestamp_ms):
        estado["inicio_cuadro"] = time.perf_counter()
        return aplicar_original(self, frame, index, timestamp_ms)

    MediaPipeLandmarker.detect = detectar_cronometrado
    VideoConditioner.apply = aplicar_cronometrado
    try:
        with tempfile.TemporaryDirectory(prefix="lsec_bench_") as temporary:
            root = Path(temporary) / "dataset"
            out = Path(temporary) / "dataset_out"
            _build_temp_dataset(root, args.video, args.sample_id)
            raw["dataset"]["root"] = str(root)
            raw["dataset"]["output_root"] = str(out)
            raw["dataset"]["fruits_root"] = "LSECFruits_subset/raw"
            config = DatasetConfig.model_validate(raw)
            started = time.perf_counter()
            result = DatasetBuilder(config).build(
                dataset_root=root, output_root=out, force=True, ignore_audio=True
            )
            elapsed = time.perf_counter() - started
            analysis_ms = float(result.summary.metrics.elapsed_ms)
            frames_processed = result.summary.metrics.frames_processed
            frame_stats = _resumen_latencias(latencias_cuadro)
            inference_stats = _resumen_latencias(latencias_inferencia)
            report = {
                "video": str(args.video),
                "elapsed_seconds": round(elapsed, 3),
                "under_30_seconds": elapsed < 30.0,
                "frames_processed": frames_processed,
                "variants_partial": result.summary.variants_partial,
                "variants_failed": result.summary.variants_failed,
                "group_coverage": result.summary.metrics.group_coverage,
                "analysis_ms": round(analysis_ms, 3),
                "frame_latency": frame_stats,
                "inference_latency": inference_stats,
                "pipeline_fps": (
                    round(frames_processed / elapsed, 3) if elapsed > 0 else None
                ),
                "analysis_fps": (
                    round(frames_processed / (analysis_ms / 1000.0), 3)
                    if analysis_ms > 0
                    else None
                ),
                "inference_fps": (
                    round(1000.0 / inference_stats["media_ms"], 3)
                    if inference_stats["media_ms"]
                    else None
                ),
                "video_metadata": {
                    "width": video_width,
                    "height": video_height,
                    "fps": video_fps,
                },
                "config_path": str(args.config),
                "environment": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "opencv": cv2.__version__,
                },
            }
            print(json.dumps(report, indent=2, ensure_ascii=False))
            if args.keep:
                kept = PROJECT_ROOT / "out" / "benchmark_dataset"
                if kept.exists():
                    shutil.rmtree(kept)
                shutil.copytree(out, kept)
                print(f"Salida conservada en {kept}")
    finally:
        MediaPipeLandmarker.detect = detectar_original
        VideoConditioner.apply = aplicar_original
    return 0 if report["under_30_seconds"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
