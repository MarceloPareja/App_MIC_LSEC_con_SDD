"""Entrenamiento k-fold optimizado con aumentación dirigida on-the-fly y caché base."""

from __future__ import annotations

import csv
import gc
import json
import logging
import math
import os
import random
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from .aumentacion import (
    RegistroAumentacionPliegue,
    aplicar_pool_aleatorio,
    planificar_epoca,
)
from .bleu import build_bleu_metrics
from .cache import CacheMuestrasBase
from .config import TrainConfig
from .dataset import (
    AsignacionPliegue,
    SampleRecord,
    SplitDocument,
    SplitSample,
    construir_pliegues,
    discover_samples,
    guardar_pliegues,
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
from .preprocessing import DIM_VECTOR_KEYPOINTS
from .sequences import construir_secuencia_desde_arreglos

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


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


def _pico_ram_mb() -> float | None:
    """Devuelve el pico de memoria RAM del proceso en MB (Windows/Linux)."""

    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(float(usage) / 1024.0, 2)
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return None


def _class_weights(
    samples: Iterable[SampleRecord], class_to_index: dict[str, int]
) -> dict[int, float]:
    counts = Counter(class_to_index[sample.class_label] for sample in samples)
    total = sum(counts.values())
    n_classes = len(class_to_index)
    return {
        index: float(total / (n_classes * count)) if count else 1.0
        for index, count in counts.items()
    }


def _resolver_class_weights(
    samples: Iterable[SampleRecord],
    class_to_index: dict[str, int],
    config: TrainConfig,
) -> dict[int, float] | None:
    """Calcula pesos por clase solo si están activos y no hay aumentación balanceada."""
    if not config.class_weight:
        return None
    if config.aumentacion.activa:
        logger.warning(
            "Se desactiva class_weight porque aumentacion.activa=True ya balancea "
            "las clases por época (objetivo_por_clase=%d); mantener ambos genera "
            "doble ponderación en clases minoritarias.",
            config.aumentacion.objetivo_por_clase,
        )
        return None
    return _class_weights(samples, class_to_index)


def make_dataset(
    samples: list[SampleRecord],
    config: TrainConfig,
    class_to_index: dict[str, int],
    *,
    cache: CacheMuestrasBase,
    pliegue: int,
    entrenamiento: bool,
    registro_aug: RegistroAumentacionPliegue | None = None,
):
    """Construye ``tf.data.Dataset`` leyendo desde caché base y barajando en Python."""

    import tensorflow as tf

    height, width = config.image_size
    signature = (
        {
            "frames": tf.TensorSpec(
                shape=(config.max_frames, height, width, 3), dtype=tf.float32
            ),
            "keypoints": tf.TensorSpec(
                shape=(config.max_frames, DIM_VECTOR_KEYPOINTS), dtype=tf.float32
            ),
        },
        tf.TensorSpec(shape=(), dtype=tf.int64),
    )
    mapa_muestras = {sample.sample_id: sample for sample in samples}
    contador_epoca = [0]

    def _generador():
        epoca_actual = contador_epoca[0]
        contador_epoca[0] += 1
        if entrenamiento:
            plan = planificar_epoca(
                samples,
                config.aumentacion,
                seed=config.seed,
                pliegue=pliegue,
                epoca=epoca_actual,
            )
            for item in plan:
                sample = mapa_muestras[item.sample_id]
                entrada = cache.obtener(sample)
                if entrada is None:
                    continue
                if item.es_sintetica:
                    imagenes, keypoints_crudos, tecnicas = aplicar_pool_aleatorio(
                        entrada.imagenes_gris,
                        entrada.keypoints_crudos,
                        config.aumentacion,
                        item.sub_semilla,
                    )
                    if registro_aug is not None:
                        registro_aug.total_sinteticas_generadas += 1
                        for tecnica in tecnicas:
                            registro_aug.frecuencia_tecnicas[tecnica] = (
                                registro_aug.frecuencia_tecnicas.get(tecnica, 0) + 1
                            )
                else:
                    imagenes = entrada.imagenes_gris
                    keypoints_crudos = entrada.keypoints_crudos
                secuencia = construir_secuencia_desde_arreglos(
                    imagenes,
                    keypoints_crudos,
                    max_frames=config.max_frames,
                    image_size=config.image_size,
                    forward_fill=config.keypoints.forward_fill,
                    umbral_confianza=config.keypoints.umbral_confianza,
                )
                yield (
                    {"frames": secuencia.frames, "keypoints": secuencia.keypoints},
                    np.int64(class_to_index[item.class_label]),
                )
        else:
            for sample in samples:
                entrada = cache.obtener(sample)
                if entrada is None:
                    continue
                secuencia = construir_secuencia_desde_arreglos(
                    entrada.imagenes_gris,
                    entrada.keypoints_crudos,
                    max_frames=config.max_frames,
                    image_size=config.image_size,
                    forward_fill=config.keypoints.forward_fill,
                    umbral_confianza=config.keypoints.umbral_confianza,
                )
                yield (
                    {"frames": secuencia.frames, "keypoints": secuencia.keypoints},
                    np.int64(class_to_index[sample.class_label]),
                )

    dataset = tf.data.Dataset.from_generator(_generador, output_signature=signature)
    dataset = dataset.batch(config.batch_size)
    if entrenamiento:
        dataset = dataset.repeat()
    return dataset.prefetch(tf.data.AUTOTUNE)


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
        "schema_version": "2.0",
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
        "class_weight": bool(config.class_weight and not config.aumentacion.activa),
        "glossary_snapshots": config.glossary_snapshots,
        "k_folds": config.k_folds,
        "min_videos_por_clase": config.min_videos_por_clase,
        "aumentacion": config.aumentacion.model_dump(mode="json"),
        "cache": config.cache.model_dump(mode="json"),
        "tensorflow_version": tf.__version__,
        "numpy_version": numpy.__version__,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _iterar_lotes_validacion(
    val_samples: list[SampleRecord],
    config: TrainConfig,
    class_to_index: dict[str, int],
    cache: CacheMuestrasBase,
):
    """Genera lotes de validación bi-stream bajo demanda desde la caché base."""

    buffer_frames: list[np.ndarray] = []
    buffer_kp: list[np.ndarray] = []
    buffer_y: list[int] = []
    buffer_samples: list[SampleRecord] = []

    for sample in val_samples:
        entrada = cache.obtener(sample)
        if entrada is None:
            continue
        secuencia = construir_secuencia_desde_arreglos(
            entrada.imagenes_gris,
            entrada.keypoints_crudos,
            max_frames=config.max_frames,
            image_size=config.image_size,
            forward_fill=config.keypoints.forward_fill,
            umbral_confianza=config.keypoints.umbral_confianza,
        )
        buffer_frames.append(secuencia.frames)
        buffer_kp.append(secuencia.keypoints)
        buffer_y.append(class_to_index[sample.class_label])
        buffer_samples.append(sample)
        if len(buffer_frames) == config.batch_size:
            yield (
                buffer_samples,
                {
                    "frames": np.stack(buffer_frames, axis=0),
                    "keypoints": np.stack(buffer_kp, axis=0),
                },
                np.asarray(buffer_y, dtype=np.int64),
            )
            buffer_frames = []
            buffer_kp = []
            buffer_y = []
            buffer_samples = []

    if buffer_frames:
        yield (
            buffer_samples,
            {
                "frames": np.stack(buffer_frames, axis=0),
                "keypoints": np.stack(buffer_kp, axis=0),
            },
            np.asarray(buffer_y, dtype=np.int64),
        )


def _crear_callback_validacion_unica(
    val_samples: list[SampleRecord],
    config: TrainConfig,
    class_to_index: dict[str, int],
    cache: CacheMuestrasBase,
    glossary,
    model_path: Path,
    glossary_path: Path,
    fold_dir: Path,
    snapshots: bool,
):
    import tensorflow as tf
    from sklearn.metrics import f1_score

    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

    class ValidacionUnicaPorEpoca(tf.keras.callbacks.Callback):
        """Recorre validación exactamente una vez por época para pérdida y macro-F1."""

        def __init__(self) -> None:
            super().__init__()
            self.best_macro_f1 = -1.0
            self.mejor_epoca = 0
            self.mejor_val_loss: float | None = None
            self.mejor_accuracy: float = 0.0
            self.mejor_top3: float = 0.0
            self.mejores_probabilidades: np.ndarray | None = None
            self.y_true_val: np.ndarray | None = None
            self.evaluadas_val: list[SampleRecord] = []
            self.duracion_epocas_seg: list[float] = []
            self.pasadas_por_epoca: list[int] = []
            self._inicio_epoca: float = 0.0
            self.saved = False

        def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
            self._inicio_epoca = time.perf_counter()

        def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
            y_true_parts: list[np.ndarray] = []
            prob_parts: list[np.ndarray] = []
            evaluadas: list[SampleRecord] = []
            for batch_samples, features, labels in _iterar_lotes_validacion(
                val_samples, config, class_to_index, cache
            ):
                probs = np.asarray(self.model(features, training=False).numpy(), dtype=np.float32)
                y_true_parts.append(labels)
                prob_parts.append(probs)
                evaluadas.extend(batch_samples)

            self.pasadas_por_epoca.append(1)
            duracion = round(float(time.perf_counter() - self._inicio_epoca), 4)
            self.duracion_epocas_seg.append(duracion)

            if not y_true_parts:
                if logs is not None:
                    logs["duracion_seg"] = duracion
                return

            y_true = np.concatenate(y_true_parts, axis=0)
            probs_all = np.concatenate(prob_parts, axis=0)
            y_pred = np.argmax(probs_all, axis=1)

            val_loss = float(loss_fn(y_true, probs_all).numpy())
            val_acc = float(np.mean(y_true == y_pred))
            presentes = sorted(set(y_true.tolist()))
            val_f1 = float(
                f1_score(y_true, y_pred, labels=presentes, average="macro", zero_division=0)
            )
            k_top = min(3, probs_all.shape[1])
            top3 = np.argsort(probs_all, axis=1)[:, -k_top:]
            val_top3 = float(np.mean([yt in row for yt, row in zip(y_true, top3, strict=False)]))

            if logs is not None:
                logs["val_loss"] = val_loss
                logs["val_accuracy"] = val_acc
                logs["val_macro_f1"] = val_f1
                logs["duracion_seg"] = duracion

            if snapshots:
                current = update_values(glossary, values_from_model(self.model), "epoch")
                save_glossary(fold_dir / f"glosario_epoch_{epoch + 1:03d}.json", current)

            if val_f1 > self.best_macro_f1:
                self.best_macro_f1 = val_f1
                self.mejor_epoca = epoch + 1
                self.mejor_val_loss = val_loss
                self.mejor_accuracy = val_acc
                self.mejor_top3 = val_top3
                self.mejores_probabilidades = probs_all
                self.y_true_val = y_true
                self.evaluadas_val = evaluadas
                self.saved = True
                self.model.save(model_path)
                save_glossary(
                    glossary_path,
                    update_values(glossary, values_from_model(self.model), model_path.name),
                )
                logger.info(
                    "Nuevo mejor macro-F1=%.4f val_loss=%.4f (época %d)",
                    val_f1,
                    val_loss,
                    epoch + 1,
                )

    return ValidacionUnicaPorEpoca()


def _metricas_desde_predicciones(
    muestras: list[SampleRecord],
    y_true: np.ndarray,
    probabilidades: np.ndarray,
    labels: list[str],
) -> dict[str, float]:
    from sklearn.metrics import f1_score

    if len(y_true) == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "top3_accuracy": 0.0, "bleu_1": 0.0}
    y_pred = np.argmax(probabilidades, axis=1)
    accuracy = float(np.mean(y_true == y_pred))
    presentes = sorted(set(y_true.tolist()))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=presentes, average="macro", zero_division=0)
    )
    k_top = min(3, probabilidades.shape[1])
    top3 = np.argsort(probabilidades, axis=1)[:, -k_top:]
    top3_acc = float(np.mean([yt in row for yt, row in zip(y_true, top3, strict=False)]))
    pred_map = {
        sample.sample_id: labels[int(idx)]
        for sample, idx in zip(muestras, y_pred, strict=False)
    }
    bleu = build_bleu_metrics(muestras, pred_map)
    bleu_1 = float(bleu["corpus"]["bleu_1"])
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "top3_accuracy": top3_acc,
        "bleu_1": bleu_1,
    }


def _agregar_pliegues(resumenes: list[dict]) -> dict:
    completados = [r for r in resumenes if r["estado"] == "completado"]
    claves = ("accuracy", "macro_f1", "top3_accuracy", "bleu_1")
    media: dict[str, float | None] = {}
    desv: dict[str, float | None] = {}
    for clave in claves:
        valores = [float(r[clave]) for r in completados if r[clave] is not None]
        if valores:
            media[clave] = float(np.mean(valores))
            desv[clave] = float(np.std(valores))
        else:
            media[clave] = None
            desv[clave] = None
    return {"media": media, "desv_estandar": desv}


def _guardar_reporte_kfold(
    run_dir: Path,
    run_id: str,
    config: TrainConfig,
    pliegues_doc,
    resumenes: list[dict],
    metricas_oof: dict[str, float | None],
    total_sinteticas: int,
    frecuencia_tecnicas: dict[str, int],
    pliegue_final: int | None,
) -> dict:
    payload = {
        "schema_version": "1.0",
        "run_id": run_id,
        "k_folds": pliegues_doc.k_folds,
        "seed": config.seed,
        "clases_activas": len(pliegues_doc.clases_activas),
        "clases_excluidas": [c.model_dump(mode="json") for c in pliegues_doc.clases_excluidas],
        "pliegue_modelo_final": pliegue_final,
        "modelo_final": "best_model.keras" if pliegue_final is not None else None,
        "glosario_final": "glosario.json" if pliegue_final is not None else None,
        "pliegues": resumenes,
        "agregado_pliegues": _agregar_pliegues(resumenes),
        "metricas_oof": metricas_oof,
        "aumentacion": {
            "objetivo_por_clase": config.aumentacion.objetivo_por_clase,
            "total_sinteticas_generadas": int(total_sinteticas),
            "frecuencia_tecnicas": dict(sorted(frecuencia_tecnicas.items())),
        },
        "pico_ram_mb": _pico_ram_mb(),
        "created_at": _now_iso(),
    }
    destino = run_dir / "reporte_kfold.json"
    temporal = destino.with_suffix(".json.tmp")
    temporal.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporal.replace(destino)
    return payload


def _guardar_split_pliegue(
    fold_dir: Path,
    pliegue_info: AsignacionPliegue,
    mapa_muestras: dict[str, SampleRecord],
    seed: int,
) -> None:
    split_samples = [
        SplitSample(
            sample_id=sid,
            class_label=mapa_muestras[sid].class_label,
            split="train",
        )
        for sid in pliegue_info.entrenamiento
    ] + [
        SplitSample(
            sample_id=sid,
            class_label=mapa_muestras[sid].class_label,
            split="val",
        )
        for sid in pliegue_info.validacion
    ]
    doc = SplitDocument(
        seed=seed,
        source="generated",
        ratios={"train": 0.0, "val": 0.0, "test": 0.0},
        samples=split_samples,
        counts={
            "train": len(pliegue_info.entrenamiento),
            "val": len(pliegue_info.validacion),
            "test": 0,
        },
        created_at=_now_iso(),
    )
    save_split(fold_dir / "split.json", doc)


def train(config: TrainConfig, dry_run: bool = False) -> dict:
    discovery = discover_samples(config)
    if not discovery.samples:
        raise ValueError("No se descubrieron muestras válidas en el dataset")

    pliegues_doc = construir_pliegues(discovery.samples, config)
    labels = pliegues_doc.clases_activas
    class_to_index = {label: index for index, label in enumerate(labels)}

    summary = {
        "dataset_root": str(config.dataset_root),
        "samples": len(discovery.samples),
        "errors": len(discovery.errors),
        "classes": len(labels),
        "clases_excluidas": len(pliegues_doc.clases_excluidas),
        "k_folds": pliegues_doc.k_folds,
        "solo_pliegue": config.solo_pliegue,
    }
    if dry_run:
        return summary

    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("TensorFlow no está instalado. Use Python 3.11–3.13.") from exc

    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{config.run_name}"
    run_dir = Path(config.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    guardar_pliegues(run_dir / "pliegues.json", pliegues_doc)
    _write_run_config(run_dir / "run_config.json", config, run_id)

    mapa_muestras = {sample.sample_id: sample for sample in discovery.samples}
    cache = CacheMuestrasBase(config.image_size, config.max_frames, config.cache)

    pliegues_objetivo = (
        [config.solo_pliegue]
        if config.solo_pliegue is not None
        else list(range(pliegues_doc.k_folds))
    )

    resumenes: list[dict] = [
        {
            "pliegue": idx,
            "estado": "incompleto",
            "mejor_epoca": 0,
            "epocas_ejecutadas": 0,
            "val_loss": None,
            "accuracy": None,
            "macro_f1": None,
            "top3_accuracy": None,
            "bleu_1": None,
            "clases_ausentes_val": list(pliegues_doc.pliegues[idx].clases_ausentes_val),
            "muestras_omitidas": [],
            "duracion_epocas_seg": [],
            "sinteticas_por_epoca": 0,
            "ruta_modelo": None,
        }
        for idx in pliegues_objetivo
    ]
    pos_por_pliegue = {idx: pos for pos, idx in enumerate(pliegues_objetivo)}

    oof_registros: list[dict] = []
    oof_muestras: list[SampleRecord] = []
    oof_y_true: list[int] = []
    oof_probs: list[np.ndarray] = []
    total_sinteticas_corrida = 0
    frecuencia_global: Counter[str] = Counter()
    validaciones_por_epoca: list[int] = []

    for fold_idx in pliegues_objetivo:
        pliegue_info = pliegues_doc.pliegues[fold_idx]
        fold_dir = run_dir / f"pliegue_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        set_seed(config.seed + fold_idx)
        train_samples = [mapa_muestras[sid] for sid in pliegue_info.entrenamiento]
        val_samples = [mapa_muestras[sid] for sid in pliegue_info.validacion]
        _guardar_split_pliegue(fold_dir, pliegue_info, mapa_muestras, config.seed)

        glossary = build_glossary(labels, checkpoint="best_model.keras")
        validate_against_classes(glossary, labels)
        glossary_path = fold_dir / "glosario.json"
        save_glossary(glossary_path, glossary)
        model_path = fold_dir / "best_model.keras"

        # Plan inicial para registrar déficit exacto por clase
        plan_ref = planificar_epoca(
            train_samples,
            config.aumentacion,
            seed=config.seed,
            pliegue=fold_idx,
            epoca=0,
        )
        sinteticas_por_clase = Counter(
            item.class_label for item in plan_ref if item.es_sintetica
        )
        sinteticas_por_epoca = sum(sinteticas_por_clase.values())
        registro_aug = RegistroAumentacionPliegue(
            pliegue=fold_idx,
            objetivo_por_clase=config.aumentacion.objetivo_por_clase,
            sinteticas_por_clase_por_epoca=dict(sorted(sinteticas_por_clase.items())),
        )

        omitidas_antes = len(cache.muestras_omitidas)
        train_dataset = make_dataset(
            train_samples,
            config,
            class_to_index,
            cache=cache,
            pliegue=fold_idx,
            entrenamiento=True,
            registro_aug=registro_aug,
        )

        model = build_model(
            len(labels),
            config.max_frames,
            config.image_size,
            learning_rate=config.learning_rate,
            modelo_config=config.modelo,
        )
        weights = _resolver_class_weights(train_samples, class_to_index, config)

        val_callback = _crear_callback_validacion_unica(
            val_samples,
            config,
            class_to_index,
            cache,
            glossary,
            model_path,
            glossary_path,
            fold_dir,
            config.glossary_snapshots,
        )
        callbacks = [
            val_callback,
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
            ),
        ]

        steps_per_epoch = max(1, math.ceil(len(plan_ref) / config.batch_size))
        history = model.fit(
            train_dataset,
            epochs=config.epochs,
            steps_per_epoch=steps_per_epoch,
            class_weight=weights,
            callbacks=callbacks,
            shuffle=False,
            verbose=1,
        )
        _write_history(fold_dir / "history.csv", history)
        validaciones_por_epoca.extend(val_callback.pasadas_por_epoca)

        if not model_path.exists():
            model.save(model_path)
            save_glossary(
                glossary_path,
                update_values(glossary, values_from_model(model), model_path.name),
            )

        probs_fold = val_callback.mejores_probabilidades
        y_true_fold = val_callback.y_true_val
        evaluadas_val = val_callback.evaluadas_val
        if probs_fold is not None and y_true_fold is not None:
            metricas_fold = _metricas_desde_predicciones(
                evaluadas_val, y_true_fold, probs_fold, labels
            )
            for sample, yt, prob_vec in zip(
                evaluadas_val, y_true_fold.tolist(), probs_fold, strict=False
            ):
                pred_idx = int(np.argmax(prob_vec))
                oof_registros.append(
                    {
                        "sample_id": sample.sample_id,
                        "source_sample_id": sample.source_sample_id or sample.sample_id,
                        "subset": sample.subset,
                        "class_label": sample.class_label,
                        "pliegue": fold_idx,
                        "indice_real": int(yt),
                        "indice_predicho": pred_idx,
                        "etiqueta_predicha": labels[pred_idx],
                        "probabilidades": [float(v) for v in prob_vec],
                    }
                )
                oof_muestras.append(sample)
                oof_y_true.append(int(yt))
                oof_probs.append(prob_vec)
        else:
            metricas_fold = {
                "accuracy": 0.0,
                "macro_f1": 0.0,
                "top3_accuracy": 0.0,
                "bleu_1": 0.0,
            }

        (fold_dir / "estadisticas_aumentacion.json").write_text(
            registro_aug.model_dump_json(indent=2), encoding="utf-8"
        )
        (fold_dir / "metricas_val.json").write_text(
            json.dumps(
                {
                    "pliegue": fold_idx,
                    "mejor_epoca": val_callback.mejor_epoca,
                    "val_loss": val_callback.mejor_val_loss,
                    **metricas_fold,
                    "clases_ausentes_val": pliegue_info.clases_ausentes_val,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        total_sinteticas_corrida += registro_aug.total_sinteticas_generadas
        frecuencia_global.update(registro_aug.frecuencia_tecnicas)
        omitidas_pliegue = list(cache.muestras_omitidas[omitidas_antes:])

        resumenes[pos_por_pliegue[fold_idx]] = {
            "pliegue": fold_idx,
            "estado": "completado",
            "mejor_epoca": int(val_callback.mejor_epoca),
            "epocas_ejecutadas": len(val_callback.duracion_epocas_seg),
            "val_loss": val_callback.mejor_val_loss,
            "accuracy": metricas_fold["accuracy"],
            "macro_f1": metricas_fold["macro_f1"],
            "top3_accuracy": metricas_fold["top3_accuracy"],
            "bleu_1": metricas_fold["bleu_1"],
            "clases_ausentes_val": list(pliegue_info.clases_ausentes_val),
            "muestras_omitidas": omitidas_pliegue,
            "duracion_epocas_seg": list(val_callback.duracion_epocas_seg),
            "sinteticas_por_epoca": int(sinteticas_por_epoca),
            "ruta_modelo": f"pliegue_{fold_idx}/best_model.keras",
        }

        # Guardado incremental tras cada pliegue para tolerancia a interrupciones
        metricas_oof_parcial = (
            _metricas_desde_predicciones(
                oof_muestras,
                np.asarray(oof_y_true, dtype=np.int64),
                np.stack(oof_probs, axis=0),
                labels,
            )
            if oof_probs
            else {"accuracy": None, "macro_f1": None, "top3_accuracy": None, "bleu_1": None}
        )
        _guardar_reporte_kfold(
            run_dir,
            run_id,
            config,
            pliegues_doc,
            resumenes,
            metricas_oof_parcial,
            total_sinteticas_corrida,
            dict(frecuencia_global),
            pliegue_final=None,
        )
        del model
        tf.keras.backend.clear_session()
        gc.collect()

    # Seleccionar modelo final (mejor pliegue por macro-F1; desempate por menor índice)
    completados = [r for r in resumenes if r["estado"] == "completado"]
    mejor_pliegue = max(
        completados,
        key=lambda r: (float(r["macro_f1"] or 0.0), -int(r["pliegue"])),
    )
    pliegue_final_idx = int(mejor_pliegue["pliegue"])
    mejor_dir = run_dir / f"pliegue_{pliegue_final_idx}"
    shutil.copy2(mejor_dir / "best_model.keras", run_dir / "best_model.keras")
    shutil.copy2(mejor_dir / "glosario.json", run_dir / "glosario.json")

    oof_payload = {
        "schema_version": "1.0",
        "run_id": run_id,
        "k_folds": pliegues_doc.k_folds,
        "labels": labels,
        "predicciones": oof_registros,
        "created_at": _now_iso(),
    }
    (run_dir / "predicciones_oof.json").write_text(
        json.dumps(oof_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metricas_oof = (
        _metricas_desde_predicciones(
            oof_muestras,
            np.asarray(oof_y_true, dtype=np.int64),
            np.stack(oof_probs, axis=0),
            labels,
        )
        if oof_probs
        else {"accuracy": None, "macro_f1": None, "top3_accuracy": None, "bleu_1": None}
    )
    reporte = _guardar_reporte_kfold(
        run_dir,
        run_id,
        config,
        pliegues_doc,
        resumenes,
        metricas_oof,
        total_sinteticas_corrida,
        dict(frecuencia_global),
        pliegue_final=pliegue_final_idx,
    )

    summary["run_dir"] = str(run_dir)
    summary["model"] = str(run_dir / "best_model.keras")
    summary["glossary"] = str(run_dir / "glosario.json")
    summary["pliegue_modelo_final"] = pliegue_final_idx
    summary["best_macro_f1"] = float(mejor_pliegue["macro_f1"] or 0.0)
    summary["oof_macro_f1"] = float(metricas_oof["macro_f1"] or 0.0)
    summary["validaciones_por_epoca"] = validaciones_por_epoca
    summary["pico_ram_mb"] = reporte["pico_ram_mb"]

    if config.exportacion.exportar_tflite_al_finalizar:
        from .export import exportar_tflite

        cuant = config.exportacion.tflite_cuantizacion
        tflite_out = run_dir / f"best_model_{cuant}.tflite"
        export_res = exportar_tflite(
            run_dir / "best_model.keras",
            tflite_out,
            cuantizacion=cuant,
            tolerancia_probabilidad=config.exportacion.tolerancia_probabilidad,
            config=config,
        )
        summary["tflite_model"] = str(tflite_out)
        summary["tflite_export"] = export_res
    return summary
