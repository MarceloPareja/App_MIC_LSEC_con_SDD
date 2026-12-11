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
import shutil
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vision_pipeline.dataset.builder import DatasetBuilder
from vision_pipeline.dataset.config import DatasetConfig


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
        report = {
            "video": str(args.video),
            "elapsed_seconds": round(elapsed, 3),
            "under_30_seconds": elapsed < 30.0,
            "frames_processed": result.summary.metrics.frames_processed,
            "variants_partial": result.summary.variants_partial,
            "variants_failed": result.summary.variants_failed,
            "group_coverage": result.summary.metrics.group_coverage,
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if args.keep:
            kept = PROJECT_ROOT / "out" / "benchmark_dataset"
            if kept.exists():
                shutil.rmtree(kept)
            shutil.copytree(out, kept)
            print(f"Salida conservada en {kept}")
    return 0 if report["under_30_seconds"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
