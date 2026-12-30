"""Evaluación bi-stream: clasificación extendida (estilo vision_pipeline), BLEU y gráficos."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .bleu import build_bleu_metrics
from .config import TrainConfig
from .dataset import SampleRecord, assign_splits, discover_samples
from .export import describir_equipo, resumir_latencias
from .glossary import load_glossary, validate_against_classes
from .graficos import generar_graficos_evaluacion
from .model import model_output_dim
from .sequences import build_sequence
from .train import _git_commit

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _load_contexts(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(key): str(value) for key, value in payload.items()}


def _apply_saved_split(samples: list[SampleRecord], run_dir: Path, config: TrainConfig) -> None:
    split_path = run_dir / "split.json"
    if split_path.is_file():
        payload = json.loads(split_path.read_text(encoding="utf-8"))
        mapping = {item["sample_id"]: item["split"] for item in payload.get("samples", [])}
        for sample in samples:
            sample.split = mapping.get(sample.sample_id)
        if any(sample.split is None for sample in samples):
            assign_splits(samples, config)
    else:
        assign_splits(samples, config)


def _predict(
    model: object,
    samples: list[SampleRecord],
    config: TrainConfig,
    class_to_index: dict[str, int],
) -> tuple[list[SampleRecord], np.ndarray, np.ndarray, list[float]]:
    evaluated: list[SampleRecord] = []
    y_true: list[int] = []
    probabilities: list[np.ndarray] = []
    latencias_ms: list[float] = []

    for start in range(0, len(samples), config.batch_size):
        batch = samples[start : start + config.batch_size]
        frames_list: list[np.ndarray] = []
        kp_list: list[np.ndarray] = []
        labels: list[int] = []
        valid_samples: list[SampleRecord] = []
        for sample in batch:
            try:
                seq = build_sequence(
                    sample,
                    config.max_frames,
                    config.image_size,
                    forward_fill=config.keypoints.forward_fill,
                    umbral_confianza=config.keypoints.umbral_confianza,
                )
                frames_list.append(seq.frames)
                kp_list.append(seq.keypoints)
                labels.append(class_to_index[sample.class_label])
                valid_samples.append(sample)
            except (OSError, ValueError) as exc:
                logger.warning("Muestra omitida %s: %s", sample.sample_id, exc)
        if not frames_list:
            continue
        entrada = {
            "frames": np.stack(frames_list, axis=0),
            "keypoints": np.stack(kp_list, axis=0),
        }
        t0 = time.perf_counter_ns()
        probs = np.asarray(model.predict(entrada, verbose=0), dtype=np.float32)
        dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        latencias_ms.append(dt_ms / max(1, len(valid_samples)))
        probabilities.extend(probs)
        y_true.extend(labels)
        evaluated.extend(valid_samples)

    return evaluated, np.asarray(y_true), np.asarray(probabilities), latencias_ms


def _classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: list[str],
    *,
    umbral_indeterminado: float = 0.0,
) -> dict[str, Any]:
    from sklearn.metrics import precision_recall_fscore_support

    total = int(len(y_true))
    confianzas = np.max(probabilities, axis=1) if total else np.asarray([], dtype=np.float32)
    y_pred_raw = np.argmax(probabilities, axis=1) if total else np.asarray([], dtype=np.int64)

    # Indeterminados cuando la probabilidad máxima cae por debajo del umbral configurado
    if umbral_indeterminado > 0.0 and total:
        es_indet = confianzas < float(umbral_indeterminado)
        indeterminados = int(np.sum(es_indet))
        y_pred_eval = np.where(es_indet, -1, y_pred_raw)
    else:
        indeterminados = 0
        y_pred_eval = y_pred_raw

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred_eval,
        labels=list(range(len(labels))),
        average=None,
        zero_division=0,
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred_eval, labels=list(range(len(labels))), average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred_eval, labels=list(range(len(labels))), average="weighted", zero_division=0
    )

    k_top = min(3, probabilities.shape[1]) if probabilities.ndim == 2 and probabilities.size else 1
    top3 = np.argsort(probabilities, axis=1)[:, -k_top:] if total else np.empty((0, k_top))
    top3_accuracy = (
        float(np.mean([yt in row for yt, row in zip(y_true, top3, strict=False)]))
        if total
        else 0.0
    )
    accuracy = float(np.mean(y_true == y_pred_eval)) if total else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    for index, label in enumerate(labels):
        tp = int(np.sum((y_true == index) & (y_pred_eval == index))) if total else 0
        fp = int(np.sum((y_true != index) & (y_pred_eval == index))) if total else 0
        fn = int(np.sum((y_true == index) & (y_pred_eval != index))) if total else 0
        per_class[label] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    predichas_unicas = int(len({int(p) for p in y_pred_eval.tolist() if p >= 0})) if total else 0
    resumen_confianza = (
        {
            "min": float(np.min(confianzas)),
            "mediana": float(np.median(confianzas)),
            "media": float(np.mean(confianzas)),
            "p95": float(np.percentile(confianzas, 95.0)),
            "max": float(np.max(confianzas)),
        }
        if total
        else {"min": 0.0, "mediana": 0.0, "media": 0.0, "p95": 0.0, "max": 0.0}
    )

    return {
        "total": total,
        "accuracy": accuracy,
        "exactitud": accuracy,
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "top3_accuracy": top3_accuracy,
        "macro": {
            "precision": float(precision_macro),
            "recall": float(recall_macro),
            "f1": float(f1_macro),
        },
        "ponderado": {
            "precision": float(precision_weighted),
            "recall": float(recall_weighted),
            "f1": float(f1_weighted),
        },
        "indeterminados": indeterminados,
        "cobertura_predicciones": float((total - indeterminados) / total) if total else 0.0,
        "clases_predichas_unicas": predichas_unicas,
        "confianza": resumen_confianza,
        "per_class": per_class,
    }


def _confusion(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: list[str],
    path: Path,
) -> tuple[dict[str, Any], np.ndarray]:
    from sklearn.metrics import confusion_matrix

    y_pred = np.argmax(probabilities, axis=1)
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lado = min(max(6.0, len(labels) * 0.4), 20.0)
    figure, axes = plt.subplots(figsize=(lado, lado))
    image = axes.imshow(matrix, cmap="Blues")
    axes.set_xlabel("Predicción")
    axes.set_ylabel("Referencia")
    if len(labels) <= 30:
        axes.set_xticks(range(len(labels)))
        axes.set_yticks(range(len(labels)))
        axes.set_xticklabels(labels, rotation=90, fontsize=7)
        axes.set_yticklabels(labels, fontsize=7)
    axes.set_title("Matriz de confusión")
    figure.colorbar(image, ax=axes)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)

    return (
        {
            "labels": labels,
            "matrix": matrix.astype(int).tolist(),
            "image_path": path.name,
        },
        matrix,
    )


def evaluate(
    model_path: Path,
    run_dir: Path,
    config: TrainConfig,
    split: str = "auto",
    contexts_path: Path | None = None,
    output: Path | None = None,
) -> dict:
    model_path = Path(model_path)
    run_dir = Path(run_dir)
    if not model_path.is_file():
        raise FileNotFoundError(f"No existe el modelo: {model_path}")
    if split not in {"auto", "oof", "val", "test"}:
        raise ValueError("split debe ser 'auto', 'oof', 'val' o 'test'")

    glossary = load_glossary(run_dir / "glosario.json")
    labels = [word.name for word in glossary.words]
    validate_against_classes(glossary, labels)

    oof_path = run_dir / "predicciones_oof.json"
    effective_split = ("oof" if oof_path.is_file() else "test") if split == "auto" else split
    latencias_keras: list[float] = []

    if effective_split == "oof":
        if not oof_path.is_file():
            raise FileNotFoundError(
                f"No existe predicciones_oof.json en {run_dir} para evaluar en modo OOF"
            )
        oof_doc = json.loads(oof_path.read_text(encoding="utf-8"))
        registros = oof_doc.get("predicciones", [])
        if not registros:
            raise ValueError("No hay predicciones fuera de pliegue para evaluar")

        contexts = _load_contexts(contexts_path)
        evaluated = [
            SampleRecord(
                sample_id=str(item["sample_id"]),
                source_sample_id=str(item.get("source_sample_id") or item["sample_id"]),
                subset=str(item.get("subset") or "lexical_level"),
                class_label=str(item["class_label"]),
                class_slug=str(item["class_label"]).lower(),
                variant="oof",
                split="val",
                frames=[],
                keypoints_path=oof_path,
                frames_dir=run_dir,
                context_id=(contexts or {}).get(str(item["sample_id"])),
            )
            for item in registros
        ]
        y_true = np.asarray([int(item["indice_real"]) for item in registros], dtype=np.int64)
        probabilities = np.asarray(
            [item["probabilidades"] for item in registros], dtype=np.float32
        )
    else:
        import keras

        model = keras.models.load_model(model_path, compile=False)
        if model_output_dim(model) != len(labels):
            raise ValueError(
                f"El modelo produce {model_output_dim(model)} clases y el glosario tiene {len(labels)}"
            )

        discovery = discover_samples(config)
        _apply_saved_split(discovery.samples, run_dir, config)
        samples = [sample for sample in discovery.samples if sample.split == effective_split]
        if not samples:
            raise ValueError(f"No hay muestras en el split {effective_split!r}")

        class_to_index = {label: index for index, label in enumerate(labels)}
        evaluated, y_true, probabilities, latencias_keras = _predict(
            model, samples, config, class_to_index
        )
        if not evaluated:
            raise ValueError("No se pudo evaluar ninguna muestra")
        contexts = _load_contexts(contexts_path)

    classification = _classification_metrics(
        y_true,
        probabilities,
        labels,
        umbral_indeterminado=config.evaluacion.umbral_indeterminado,
    )
    predictions = {
        sample.sample_id: labels[int(index)]
        for sample, index in zip(evaluated, np.argmax(probabilities, axis=1), strict=False)
    }
    bleu = build_bleu_metrics(evaluated, predictions, contexts)
    per_class_bleu = bleu.pop("per_class_bleu", {})

    confusion, matrix = _confusion(
        y_true, probabilities, labels, run_dir / "confusion_matrix.png"
    )

    graficos_generados: list[str] = []
    if config.evaluacion.generar_graficos:
        graficos_generados = generar_graficos_evaluacion(
            run_dir / "graficos",
            y_true=y_true,
            probabilities=probabilities,
            labels=labels,
            per_class=classification["per_class"],
            confusion_matrix=matrix,
            run_dir=run_dir,
        )

    # Rendimiento / latencias (desde evaluación directa o desde exportacion_tflite.json si existe)
    rendimiento: dict[str, Any] = {"equipo": describir_equipo()}
    if latencias_keras:
        rendimiento["latencia_keras_ms"] = resumir_latencias(latencias_keras)
    export_meta_path = run_dir / "exportacion_tflite.json"
    if export_meta_path.is_file():
        try:
            export_meta = json.loads(export_meta_path.read_text(encoding="utf-8"))
            if "latencia_keras_ms" in export_meta and "latencia_keras_ms" not in rendimiento:
                rendimiento["latencia_keras_ms"] = export_meta["latencia_keras_ms"]
            if "latencia_tflite_ms" in export_meta:
                rendimiento["latencia_tflite_ms"] = export_meta["latencia_tflite_ms"]
        except Exception:
            pass

    metrics = {
        "schema_version": "1.0",
        "run_id": run_dir.name,
        "classification": classification,
        "bleu": bleu,
        "per_class_bleu": per_class_bleu,
        "confusion_matrix": confusion,
        "graficos": [f"graficos/{nombre}" for nombre in graficos_generados],
        "rendimiento": rendimiento,
        "run": {
            "commit": _git_commit(),
            "seed": config.seed,
            "dataset_root": str(Path(config.dataset_root).expanduser().resolve()),
            "created_at": _now_iso(),
        },
    }

    destination = Path(output) if output else run_dir / "metrics.json"
    destination.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics
