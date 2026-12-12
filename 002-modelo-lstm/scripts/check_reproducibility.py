"""Comprobación manual de reproducibilidad: dos entrenamientos con la misma semilla."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from conftest import create_synthetic_dataset  # noqa: E402

from modelo_lstm.config import TrainConfig  # noqa: E402
from modelo_lstm.train import train  # noqa: E402


def main() -> int:
    root = create_synthetic_dataset(Path("artifacts") / "_repro_dataset", samples_per_class=2, frames=10)
    scores = []
    for run in ("run_a", "run_b"):
        config = TrainConfig(
            dataset_root=root,
            image_size=(64, 64),
            max_frames=10,
            batch_size=2,
            epochs=1,
            output_dir=Path("artifacts") / "_repro",
            run_name=run,
            seed=42,
            glossary_snapshots=False,
        )
        summary = train(config)
        glossary = json.loads(
            (Path(summary["run_dir"]) / "glosario.json").read_text(encoding="utf-8")
        )
        scores.append((summary["best_macro_f1"], [word["value"] for word in glossary["words"]]))
        print(run, summary["best_macro_f1"], [round(value, 6) for value in scores[-1][1]])

    delta = abs(scores[0][0] - scores[1][0])
    max_diff = max(abs(a - b) for a, b in zip(scores[0][1], scores[1][1]))
    print(f"delta_macro_f1={delta:.6f}")
    print(f"glosario_max_abs_diff={max_diff:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
