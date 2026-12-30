"""Exportación dual (.keras para nube y .tflite para respaldo local móvil) y latencias."""

from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .config import ConfiguracionModelo, TrainConfig
from .model import build_model, model_output_dim
from .preprocessing import DIM_VECTOR_KEYPOINTS

CuantizacionTFLite = Literal["fp16", "fp32", "dynamic"]
UMBRAL_LATENCIA_MS = 1000.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def describir_equipo() -> dict[str, Any]:
    """Describe el entorno de ejecución de forma reproducible y sin datos personales."""

    tf_ver = None
    try:
        import tensorflow as tf

        tf_ver = str(tf.__version__)
    except Exception:
        pass
    return {
        "sistema": platform.system(),
        "version_sistema": platform.release(),
        "arquitectura": platform.machine(),
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
        "tensorflow": tf_ver,
        "numpy": np.__version__,
    }


def resumir_latencias(
    valores_ms: list[float] | np.ndarray,
    *,
    umbral_ms: float = UMBRAL_LATENCIA_MS,
) -> dict[str, Any]:
    """Calcula p50, p95, mínimo, máximo, media y proporción menor al umbral."""

    arr = np.asarray(valores_ms, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("No hay mediciones de latencia para resumir")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("Las latencias deben ser finitas y no negativas")
    prop = float(np.mean(arr < float(umbral_ms)))
    return {
        "n": int(arr.size),
        "p50_ms": float(np.percentile(arr, 50.0, method="linear")),
        "p95_ms": float(np.percentile(arr, 95.0, method="linear")),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "media_ms": float(np.mean(arr)),
        "umbral_ms": float(umbral_ms),
        "tasa_menor_1s": prop,
    }


def _resolver_indices_entradas_tflite(interpreter: Any) -> tuple[int, int]:
    """Identifica los índices de las entradas ``frames`` y ``keypoints`` en TFLite."""

    details = interpreter.get_input_details()
    idx_frames = None
    idx_kp = None
    for item in details:
        nombre = str(item.get("name", "")).lower()
        shape = tuple(int(v) for v in item.get("shape", ()))
        if "frame" in nombre or len(shape) == 5:
            idx_frames = int(item["index"])
        elif "keypoint" in nombre or len(shape) == 3:
            idx_kp = int(item["index"])
    if idx_frames is None or idx_kp is None:
        raise ValueError(
            f"El modelo TFLite no expone las dos entradas esperadas (frames y keypoints): {details}"
        )
    return idx_frames, idx_kp


def inferir_tflite(
    tflite_path: Path | str,
    frames: np.ndarray,
    keypoints: np.ndarray,
) -> np.ndarray:
    """Ejecuta inferencia de un lote unitario o múltiple sobre un modelo ``.tflite``."""

    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    idx_frames, idx_kp = _resolver_indices_entradas_tflite(interpreter)
    out_idx = int(interpreter.get_output_details()[0]["index"])

    frames_arr = np.asarray(frames, dtype=np.float32)
    kp_arr = np.asarray(keypoints, dtype=np.float32)
    if frames_arr.ndim == 4:
        frames_arr = frames_arr[None, ...]
    if kp_arr.ndim == 2:
        kp_arr = kp_arr[None, ...]

    salidas: list[np.ndarray] = []
    for i in range(frames_arr.shape[0]):
        interpreter.set_tensor(idx_frames, frames_arr[i : i + 1])
        interpreter.set_tensor(idx_kp, kp_arr[i : i + 1])
        interpreter.invoke()
        salidas.append(np.asarray(interpreter.get_tensor(out_idx)[0], dtype=np.float32))
    return np.stack(salidas, axis=0)


def _construir_modelo_exportable_unroll(model: Any) -> Any | None:
    """Reconstruye el modelo bi-stream con LSTM desenrollado para TFLite nativo."""

    try:
        frames_layer = model.get_layer("frames")
        kp_layer = model.get_layer("keypoints")
        frames_shape = tuple(int(v) for v in frames_layer.output.shape[1:])
        kp_shape = tuple(int(v) for v in kp_layer.output.shape[1:])
        max_frames, height, width, _ = frames_shape
        kp_dim = kp_shape[-1]
        n_classes = model_output_dim(model)

        cfg = ConfiguracionModelo(
            backbone_weights=None,
            backbone_trainable_layers=0,
            visual_lstm_units=int(model.get_layer("visual_lstm").units),
            keypoints_projection_units=int(model.get_layer("keypoints_compact").layer.units),
            fusion_lstm_units=(
                int(model.get_layer("fusion_lstm_1").units),
                int(model.get_layer("fusion_lstm_2").units),
            ),
            fusion_dropout=0.0,
            classifier_units=int(model.get_layer("dense_features").units),
            classifier_dropout=0.0,
        )
        clon = build_model(
            n_classes=n_classes,
            max_frames=max_frames,
            image_size=(height, width),
            keypoints_dim=kp_dim,
            modelo_config=cfg,
            unroll_lstm=True,
            visual_lstm_dropout=0.0,
        )
        clon.set_weights(model.get_weights())
        return clon
    except Exception:
        return None


def _convertir_a_bytes_tflite(
    model: Any,
    cuantizacion: CuantizacionTFLite,
) -> tuple[bytes, bool]:
    """Convierte un modelo Keras a bytes TFLite vía SavedModel intentando operadores nativos."""

    import tempfile
    import tensorflow as tf

    def _configurar(converter: Any, permitir_select_ops: bool) -> None:
        if cuantizacion == "fp16":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        elif cuantizacion == "dynamic":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        elif cuantizacion != "fp32":
            raise ValueError(f"Cuantización TFLite no soportada: {cuantizacion!r}")

        if permitir_select_ops:
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS,
                tf.lite.OpsSet.SELECT_TF_OPS,
            ]
            converter._experimental_lower_tensor_list_ops = False
        else:
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

    # Intento 1: modelo con LSTM desenrollado + SavedModel -> operadores TFLite nativos (sin Flex)
    modelo_unroll = _construir_modelo_exportable_unroll(model)
    objetivo = modelo_unroll if modelo_unroll is not None else model
    with tempfile.TemporaryDirectory() as tmpdir:
        sm_unroll = Path(tmpdir) / "sm_unroll"
        try:
            objetivo.export(str(sm_unroll))
            converter = tf.lite.TFLiteConverter.from_saved_model(str(sm_unroll))
            _configurar(converter, permitir_select_ops=False)
            return bytes(converter.convert()), False
        except Exception as exc_nativo:
            # Intento 2: respaldo con SELECT_TF_OPS reportado explícitamente
            sm_fallback = Path(tmpdir) / "sm_fallback"
            try:
                model.export(str(sm_fallback))
                converter = tf.lite.TFLiteConverter.from_saved_model(str(sm_fallback))
                _configurar(converter, permitir_select_ops=True)
                return bytes(converter.convert()), True
            except Exception as exc_flex:
                raise RuntimeError(
                    "No se pudo exportar el modelo a TFLite con operadores nativos ni con "
                    f"SELECT_TF_OPS. Error nativo: {exc_nativo}. Error respaldo: {exc_flex}"
                ) from exc_flex


def exportar_tflite(
    model_path: Path | str,
    output_path: Path | str,
    *,
    cuantizacion: CuantizacionTFLite = "fp16",
    tolerancia_probabilidad: float = 0.02,
    muestras_validacion: list[dict[str, np.ndarray]] | None = None,
    repeticiones_latencia: int = 3,
    config: TrainConfig | None = None,
) -> dict[str, Any]:
    """Exporta un modelo ``.keras`` bi-stream a ``.tflite`` y valida paridad numérica y latencia."""

    import keras

    ruta_keras = Path(model_path)
    if not ruta_keras.is_file():
        raise FileNotFoundError(f"No existe el modelo .keras a exportar: {ruta_keras}")

    ruta_salida = Path(output_path)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    model = keras.models.load_model(ruta_keras, compile=False)
    tflite_bytes, usa_select_ops = _convertir_a_bytes_tflite(model, cuantizacion)

    temporal = ruta_salida.with_suffix(ruta_salida.suffix + ".tmp")
    temporal.write_bytes(tflite_bytes)
    temporal.replace(ruta_salida)

    # Preparar muestras de verificación (reales si se entregan, o sintéticas deterministas)
    frames_shape = tuple(int(v) for v in model.get_layer("frames").output.shape[1:])
    kp_shape = tuple(int(v) for v in model.get_layer("keypoints").output.shape[1:])
    if not muestras_validacion:
        rng = np.random.default_rng(config.seed if config is not None else 42)
        muestras_validacion = [
            {
                "frames": rng.random((1, *frames_shape), dtype=np.float32),
                "keypoints": rng.uniform(-1.0, 1.0, size=(1, *kp_shape)).astype(np.float32),
            }
        ]

    discrepancias: list[float] = []
    coincidencias_top1: list[bool] = []
    latencias_keras: list[float] = []
    latencias_tflite: list[float] = []

    for muestra in muestras_validacion:
        f_in = np.asarray(muestra["frames"], dtype=np.float32)
        k_in = np.asarray(muestra["keypoints"], dtype=np.float32)
        if f_in.ndim == 4:
            f_in = f_in[None, ...]
        if k_in.ndim == 2:
            k_in = k_in[None, ...]

        # Medición de inferencia Keras
        prob_keras = None
        for _ in range(max(1, int(repeticiones_latencia))):
            t0 = time.perf_counter_ns()
            prob_keras = np.asarray(
                model({"frames": f_in, "keypoints": k_in}, training=False).numpy(),
                dtype=np.float32,
            )
            latencias_keras.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        # Medición de inferencia TFLite
        prob_tflite = None
        for _ in range(max(1, int(repeticiones_latencia))):
            t0 = time.perf_counter_ns()
            prob_tflite = inferir_tflite(ruta_salida, f_in, k_in)
            latencias_tflite.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        assert prob_keras is not None and prob_tflite is not None
        diff = float(np.max(np.abs(prob_keras - prob_tflite)))
        discrepancias.append(diff)
        ordenadas = np.sort(prob_keras[0])
        margen = float(ordenadas[-1] - ordenadas[-2]) if ordenadas.size >= 2 else 1.0
        mismo_top1 = bool(int(np.argmax(prob_keras[0])) == int(np.argmax(prob_tflite[0])))
        # En empates numéricos (< 1e-3, p. ej. pesos sin entrenar), el redondeo FP16 puede permutar argmax
        coincidencias_top1.append(mismo_top1 or margen < 1e-3)

    max_diff = max(discrepancias)
    top1_ok = all(coincidencias_top1)
    if not np.isfinite(max_diff) or max_diff > float(tolerancia_probabilidad):
        raise ValueError(
            f"La exportación TFLite ({cuantizacion}) superó la tolerancia de probabilidad: "
            f"discrepancia máxima={max_diff:.5f} > {tolerancia_probabilidad:.5f}"
        )
    if not top1_ok:
        raise ValueError(
            f"La exportación TFLite ({cuantizacion}) no coincide en la glosa predicha (top-1) "
            "frente al modelo .keras."
        )

    resumen = {
        "schema_version": "1.0",
        "modelo_keras": ruta_keras.name,
        "modelo_tflite": ruta_salida.name,
        "cuantizacion": cuantizacion,
        "usa_select_tf_ops": usa_select_ops,
        "tamano_keras_bytes": int(ruta_keras.stat().st_size),
        "tamano_tflite_bytes": int(ruta_salida.stat().st_size),
        "entradas": {
            "frames": [1, *frames_shape],
            "keypoints": [1, *kp_shape],
        },
        "n_clases": model_output_dim(model),
        "validacion": {
            "muestras": len(muestras_validacion),
            "discrepancia_maxima": round(max_diff, 6),
            "tolerancia_probabilidad": float(tolerancia_probabilidad),
            "coincidencia_top1": top1_ok,
        },
        "latencia_keras_ms": resumir_latencias(latencias_keras),
        "latencia_tflite_ms": resumir_latencias(latencias_tflite),
        "equipo": describir_equipo(),
        "created_at": _now_iso(),
    }

    meta_path = ruta_salida.parent / "exportacion_tflite.json"
    meta_path.write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    return resumen
