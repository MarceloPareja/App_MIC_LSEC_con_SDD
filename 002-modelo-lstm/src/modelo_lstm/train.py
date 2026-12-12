"""Entrenamiento del modelo y artefactos de la corrida."""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import TrainConfig
from .dataset import (
    SampleRecord,
    assign_splits,
    class_labels,
    discover_samples,
    save_split,
)
from .glossary import (
    build_glossary,
    save_glossary,
    update_values,
    validate_against_classes,
    values_from_model,
)
from .model import build_model
from .sequences import build_sequence

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.random.set_seed(seed)


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _class_weights(samples: Iterable[SampleRecord], class_to_index: dict[str, int]) -> dict[int, float]:
    counts = Counter(class_to_index[sample.class_label] for sample in samples)
    total = sum(counts.values())
    n_classes = len(class_to_index)
    return {
        index: float(total / (n_classes * count)) if count else 1.0
        for index, count in counts.items()
    }


def _generator(samples: list[SampleRecord], config: TrainConfig, class_to_index: dict[str, int]):
    for sample in samples:
        try:
            sequence = build_sequence(sample, config.max_frames, config.image_size)
        except (OSError, ValueError) as exc:
            logger.warning("Muestra omitida %s: %s", sample.sample_id, exc)
            continue
        yield sequence.tensor, np.int64(class_to_index[sample.class_label])


def make_dataset(samples: list[SampleRecord], config: TrainConfig, class_to_index: dict[str, int], shuffle: bool):
    import tensorflow as tf

    height, width = config.image_size
    signature = (
        tf.TensorSpec(shape=(config.max_frames, height, width, 4), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int64),
    )
    dataset = tf.data.Dataset.from_generator(
        lambda: _generator(samples, config, class_to_index),
        output_signature=signature,
    )
    if shuffle:
        dataset = dataset.shuffle(buffer_size=max(1, len(samples)), seed=config.seed)
    return dataset.batch(config.batch_size).prefetch(tf.data.AUTOTUNE)


def _write_history(path: Path, history: object) -> None:
    payload = getattr(history, "history", {})
    keys = list(payload.keys())
    rows = len(next(iter(payload.values()))) if payload else 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", *keys])
        for index in range(rows):
            writer.writerow([index + 1, *[payload[key][index] for key in keys]])


def _write_run_config(path: Path, config: TrainConfig, run_id: str) -> None:
    import numpy
    import tensorflow as tf

    payload = {
        "schema_version": "1.0",
        "run_id": run_id,
        "commit": _git_commit(),
        "seed": config.seed,
        "dataset_root": str(Path(config.dataset_root).expanduser().resolve()),
        "variant": config.variant,
        "subsets": config.subsets,
        "max_frames": config.max_frames,
        "image_size": list(config.image_size),
        "batch_size": config.batch_size,
        "epochs": config.epochs,
        "learning_rate": config.learning_rate,
        "class_weight": config.class_weight,
        "glossary_snapshots": config.glossary_snapshots,
        "tensorflow_version": tf.__version__,
        "numpy_version": numpy.__version__,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_best_macro_f1_callback(
    val_dataset,
    glossary,
    model_path: Path,
    glossary_path: Path,
    run_dir: Path,
    snapshots: bool,
):
    import tensorflow as tf
    from sklearn.metrics import f1_score

    class BestMacroF1(tf.keras.callbacks.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.best = -1.0
            self.saved = False

        def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
            y_true: list[int] = []
            y_pred: list[int] = []
            for features, labels in val_dataset:
                probabilities = self.model.predict(features, verbose=0)
                y_true.extend(np.asarray(labels).reshape(-1).tolist())
                y_pred.extend(np.argmax(probabilities, axis=1).tolist())
            if not y_true:
                return
            score = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
            if logs is not None:
                logs["val_macro_f1"] = score
            if snapshots:
                current = update_values(glossary, values_from_model(self.model), "epoch")
                save_glossary(run_dir / f"glosario_epoch_{epoch + 1:03d}.json", current)
            if score > self.best:
                self.best = score
                self.saved = True
                self.model.save(model_path)
                save_glossary(
                    glossary_path,
                    update_values(glossary, values_from_model(self.model), model_path.name),
                )
                logger.info("Nuevo mejor macro-F1=%.4f (epoch %d)", score, epoch + 1)

    return BestMacroF1()


def train(config: TrainConfig, dry_run: bool = False) -> dict:
    discovery = discover_samples(config)
    if not discovery.samples:
        raise ValueError("No se descubrieron muestras válidas en el dataset")

    split_document = assign_splits(discovery.samples, config)
    labels = class_labels(discovery.samples)
    class_to_index = {label: index for index, label in enumerate(labels)}
    train_samples = [s for s in discovery.samples if s.split == "train"]
    val_samples = [s for s in discovery.samples if s.split == "val"]
    if not val_samples:
        logger.warning("Sin muestras de validación; se usará el split de train")
        val_samples = train_samples

    summary = {
        "dataset_root": str(config.dataset_root),
        "samples": len(discovery.samples),
        "errors": len(discovery.errors),
        "classes": len(labels),
        "train": len(train_samples),
        "val": len(val_samples),
        "test": sum(1 for s in discovery.samples if s.split == "test"),
        "split_source": split_document.source,
    }
    if dry_run:
        return summary

    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("TensorFlow no está instalado. Use Python 3.11/3.12.") from exc

    set_seed(config.seed)
    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{config.run_name}"
    run_dir = Path(config.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    split_path = run_dir / "split.json"
    save_split(split_path, split_document)
    glossary = build_glossary(labels, checkpoint="best_model.keras")
    validate_against_classes(glossary, labels)
    glossary_path = run_dir / "glosario.json"
    save_glossary(glossary_path, glossary)
    _write_run_config(run_dir / "run_config.json", config, run_id)

    model = build_model(len(labels), config.max_frames, config.image_size)
    train_dataset = make_dataset(train_samples, config, class_to_index, shuffle=True)
    val_dataset = make_dataset(val_samples, config, class_to_index, shuffle=False)

    weights = _class_weights(train_samples, class_to_index) if config.class_weight else None
    model_path = run_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
        _make_best_macro_f1_callback(
            val_dataset, glossary, model_path, glossary_path, run_dir, config.glossary_snapshots
        ),
    ]

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=config.epochs,
        class_weight=weights,
        callbacks=callbacks,
        verbose=2,
    )
    _write_history(run_dir / "history.csv", history)

    if not model_path.exists():
        model.save(model_path)
        save_glossary(
            glossary_path,
            update_values(glossary, values_from_model(model), model_path.name),
        )

    summary["run_dir"] = str(run_dir)
    summary["model"] = str(model_path)
    summary["glossary"] = str(glossary_path)
    summary["best_macro_f1"] = float(max(history.history.get("val_macro_f1", [0.0])))
    return summary
