# Modelo de Datos (Phase 1): Modelo Bi-Stream MobileNetV3 + Keypoints + LSTM

**Feature**: `013-bistream-mobilenet-lstm` | **Date**: 2026-12-30 | **Plan**: [plan.md](plan.md)

## 1. Entidades principales

### 1.1 `SecuenciaBiStream` (reemplaza el tensor único de `SequenceTensor`)
Representa una muestra de seña lista para alimentar el modelo bi-stream de dos entradas.

| Campo | Tipo / Forma | Rango / Regla de validación | Descripción |
| --- | --- | --- | --- |
| `frames` | `float32 (T, H, W, 3)` | `[0.0, 1.0]`, por defecto `(15, 224, 224, 3)` | Secuencia de keyframes redimensionados a `224×224` y replicados a 3 canales para `MobileNetV3Small`. |
| `keypoints` | `float32 (T, 285)` | Finito (`[-5.0, 5.0]` en coords, `[0.0, 1.0]` en vis/máscara) | Secuencia de vectores compactados de 57 puntos LSEC (`pose`, `left_hand`, `right_hand`) × 5 valores. |
| `mask` | `float32 (T,)` | `{0.0, 1.0}` | Indica qué pasos corresponden a frames reales (`1.0`) y cuáles a padding (`0.0`). |
| `num_real_frames` | `int` | `1 <= num_real_frames <= T` | Cantidad real de frames antes de aplicar padding determinista. |

**Reglas de consistencia:**
- Tanto `frames` como `keypoints` usan exactamente los mismos índices de selección (`select_indices`) y la misma política de padding (repetición del último frame real) para mantener alineación temporal 1:1.

---

### 1.2 `VectorKeypointsFrame` (dimensión fija `285`)
Orden canónico de los **57 puntos** por frame (mismos grupos actuales):
1. `pose` (**15 puntos**, orden alfabético/canónico fijo): `left_elbow`, `left_eye`, `left_eye_inner`, `left_eye_outer`, `left_hip`, `left_shoulder`, `left_wrist`, `nose`, `right_elbow`, `right_eye`, `right_eye_inner`, `right_eye_outer`, `right_hip`, `right_shoulder`, `right_wrist`.
2. `left_hand` (**21 puntos**): `left_hand_0` … `left_hand_20`.
3. `right_hand` (**21 puntos**): `right_hand_0` … `right_hand_20`.

**5 valores por punto (`57 × 5 = 285`):**

| Índice relativo | Campo | Descripción |
| --- | --- | --- |
| `+0` | `x_norm` | `(x - cx) / escala`, recortado a `[-5.0, 5.0]` (`0.0` si omitido). |
| `+1` | `y_norm` | `(y - cy) / escala`, recortado a `[-5.0, 5.0]` (`0.0` si omitido). |
| `+2` | `z_norm` | `(z - cz) / escala`, recortado a `[-5.0, 5.0]` (`0.0` si omitido). |
| `+3` | `visibilidad` | Confianza efectiva acotada en `[0.0, 1.0]` (`0.0` si omitido). |
| `+4` | `mascara` | `1.0` si el punto es válido (detectado o recuperado por `forward_fill`), `0.0` si fue omitido. |

**Reglas de relleno y omisión (`FR-009`):**
- **Confianza efectiva:** `min(visibility, presence)` si `presence is not None`; en caso contrario `visibility`.
- **Punto válido:** `not out_of_frame` y `confianza_efectiva >= umbral_confianza_keypoints` (`0.20` por defecto).
- **Si `forward_fill` está habilitado:** un punto inválido o ausente hereda el último estado válido del mismo punto en un frame anterior de la misma muestra, **conservando tanto sus coordenadas como la `visibilidad` del último frame válido** (coherente con `vision_pipeline/dataset/forward_fill.py`) y fijando `mascara = 1.0`. Si no existe historial previo (p. ej. primer frame), se omite (`[0, 0, 0, 0, 0]`).
- **Si `forward_fill` está desactivado:** cualquier punto inválido (`< 0.20` o `out_of_frame`) o ausente se omite (`[0, 0, 0, 0, 0]`).

**Reglas de referencia anatómica (`FR-004`):**
- **Centro `(cx, cy, cz)`:** promedio de las coordenadas de los puntos válidos presentes en `{left_shoulder, right_shoulder, nose}` de `pose`. Si ninguno de los tres es válido, respaldo `(0.5, 0.5, 0.0)`.
- **Escala `s`:** distancia euclidiana 2D entre `left_shoulder` y `right_shoulder` si ambos son válidos y `s > 1e-4`; respaldo `s = 1.0`.

---

### 1.3 Extensiones de configuración (`TrainConfig`)

| Sección / Campo | Tipo | Valor por defecto | Regla |
| --- | --- | --- | --- |
| `image_size` | `tuple[int, int]` | `(224, 224)` | Resolución de entrada visual (mínimo `64×64`). |
| `batch_size` | `int` | `4` | Se mantiene `4` por defecto para conservar el presupuesto de VRAM en Colab GPU con `224×224`. |
| `modelo.backbone` | `Literal["mobilenet_v3_small"]` | `"mobilenet_v3_small"` | Extractor visual 2D preentrenado. |
| `modelo.backbone_weights` | `Literal["imagenet"] \| None` | `"imagenet"` | Pesos preentrenados (`None` permitido para pruebas offline). |
| `modelo.backbone_trainable_layers` | `int` | `0` | `0` = congelado; `> 0` descongela últimas `N` capas no-BN. |
| `modelo.visual_lstm_units` | `int` | `128` | Unidades de la LSTM visual (`return_sequences=True`). |
| `modelo.keypoints_projection_units` | `int` | `128` | Dimensión compactada de la rama de keypoints por paso. |
| `modelo.fusion_lstm_units` | `tuple[int, int]` | `(128, 128)` | Capas LSTM posteriores a la fusión. |
| `modelo.fusion_dropout` | `float` | `0.3` | Dropout tras las capas LSTM + BN de fusión. |
| `modelo.classifier_units` | `int` | `128` | Conserva `dense_features` del clasificador actual. |
| `modelo.classifier_dropout` | `float` | `0.4` | Conserva `dropout` del clasificador actual. |
| `keypoints.forward_fill` | `bool` | `true` | Activa relleno hacia adelante en lectura/preparación. |
| `keypoints.umbral_confianza` | `float` | `0.20` | Umbral mínimo de confianza (`[0.0, 1.0]`). |
| `exportacion.tflite_cuantizacion` | `Literal["fp16", "fp32", "dynamic"]` | `"fp16"` | Esquema de cuantización por defecto para móvil. |
| `exportacion.tolerancia_probabilidad` | `float` | `0.02` | Discrepancia máxima permitida entre `.keras` y `.tflite`. |
| `evaluacion.generar_graficos` | `bool` | `true` | Genera suite completa de PNGs en `<run_dir>/graficos/`. |
| `evaluacion.umbral_indeterminado` | `float` | `0.0` | Umbral opcional para contar predicciones indeterminadas. |

---

### 1.4 `PaqueteDespliegueDual` y `ReporteEstadisticasEvaluacion`
Artefactos producidos por corrida en `artifacts/<run_id>/`:
- `best_model.keras` — Modelo ganador para servidor en la nube.
- `best_model_fp16.tflite` — Modelo exportado y validado para respaldo local móvil.
- `exportacion_tflite.json` — Metadatos de exportación (tamaño en bytes, cuantización, verificación numérica frente a `.keras`, latencias `p50_ms`/`p95_ms`).
- `glosario.json` — Glosario con sesgos extraídos de la capa `softmax`.
- `reporte_kfold.json`, `pliegues.json`, `predicciones_oof.json` — Resultados de validación cruzada.
- `metrics.json` — Clasificación extendida (`tp/fp/fn`, `macro`, `ponderado`, `indeterminados`, `cobertura_predicciones`, `clases_predichas_unicas`, `confianza`, `latencia`), BLEU-1..4 y matriz de confusión.
- `confusion_matrix.png` y `graficos/{matriz_confusion,metricas_por_clase,curvas_precision_recall,historial_entrenamiento,distribucion_confianza,curvas_roc}.png`.
