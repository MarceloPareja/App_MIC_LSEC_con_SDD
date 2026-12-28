# Research: Modelo LSTM–CNN y evaluación BLEU

**Feature**: `005-modelo-lstm` | **Fecha**: 2026-12-11

Este documento resuelve las decisiones técnicas del plan. No quedan `NEEDS CLARIFICATION`.

---

## D1. Librería y configuración de BLEU

**Decisión**: usar `nltk.translate.bleu_score` con `sentence_bleu` para cada muestra y
`corpus_bleu` para cada contexto. Suavizado `method4` (suavizado exponencial) y pesos estándar:

- `bleu_1`: `(1.0, 0, 0, 0)`
- `bleu_2`: `(0.5, 0.5, 0, 0)`
- `bleu_3`: `(0.333, 0.333, 0.333, 0)`
- `bleu_4`: `(0.25, 0.25, 0.25, 0.25)`

**Razonamiento**: NLTK es una dependencia ligera y no requiere descargas para `bleu_score`. El
suavizado evita BLEU=0 cuando faltan n-gramas de orden superior, algo esperable con etiquetas de una
palabra. Se reportan los cuatro valores para no ocultar la limitación.

**Tokenización**: `class_label` en minúsculas, `_` y guiones convertidos a espacio, separación por
espacios. Se conserva el texto original como `reference_text` para trazabilidad.

**Modos**:

1. **Por muestra**: `reference = [tokens_reales]`, `hypothesis = tokens_predichos`.
2. **Contexto**: agrupar muestras por `context_id`; `reference = lista de secuencias reales`,
   `hypothesis = secuencia predicha concatenada`; se reporta `corpus_bleu`.
3. **Fallback**: si no hay `contexts.json`, agrupar por `subset` y marcar `context_source="subset"`.

---

## D2. Representación de la secuencia

**Decisión**: `T = 15` (configurable 10–15). Si la muestra tiene menos frames, repetir el último
frame hasta completar `T` y registrar una máscara booleana `(T,)`. Si tiene más, seleccionar 15
índices uniformemente espaciados y deterministas.

**Razonamiento**: el dataset 004 garantiza 10–15 frames; el padding cubre muestras `partial` sin
inventar información temporal y la máscara permite que la CNN/LSTM ignore el relleno si se requiere.
La repetición del último frame es preferible a ceros porque no introduce bordes artificiales.

---

## D3. Codificación de landmarks

**Decisión**: tres heatmaps de 128×128:

- `pose`: todos los puntos del grupo `pose`.
- `left_hand`: 21 puntos de la mano izquierda.
- `right_hand`: 21 puntos de la mano derecha.

Cada punto se dibuja como una gaussiana de `sigma=2 px` centrada en `(x*W, y*H)`, con amplitud
`visibility` (0 si `out_of_frame`). El heatmap se normaliza a `[0,1]`.

**Razonamiento**: preserva la estructura espacial que la convolución puede explotar, a diferencia de
un vector plano de coordenadas. Mantiene el paralelismo con la “matriz pareada de MediaPipe” de la
propuesta. El rostro se omite por privacidad y porque no aporta a la glosa.

---

## D4. Arquitectura del modelo

**Decisión**:

```text
Input (T,128,128,4)
Rama A: ConvLSTM2D(32,3, relu, return_sequences=True) → BN → Dropout(0.2)
        ConvLSTM2D(64,3, relu) → BN
Rama B: ConvLSTM2D(16,3, relu, return_sequences=True) → BN
        ConvLSTM2D(32,3, relu) → BN
Concat → Conv2D(64,3, relu, same) → BN
       → Conv2D(32,3, relu, same) → GlobalAveragePooling2D
       → Dense(128, relu) → Dropout(0.4) → Dense(n_clases, softmax)
```

- `ConvLSTM2D` combina la recurrencia LSTM con convolución, cumpliendo “LSTM con procesamiento
  convolucional”.
- `activation="relu"` en la salida de la celda; `recurrent_activation="sigmoid"` en las compuertas.
- Dos ramas implementan la “Red LSTM” con varias neuronas en paralelo.
- La CNN refinadora “reconfigura los valores de las imágenes” antes de softmax.

**Alternativas descartadas**:

- `CNN por frame → LSTM`: más compatible con TFLite, pero invierte el orden solicitado.
- Celda LSTM personalizada con multiplicadores expuestos: mayor fidelidad a la propuesta, pero
  demasiado coste y riesgo para v1; se deja como evolución.

**Riesgo TFLite**: `ConvLSTM2D` no es trivial de convertir a TFLite. Se documenta y se pospone la
exportación móvil.

---

## D5. Valor del glosario

**Decisión**: `value` = bias del neurón de salida correspondiente a la clase en la capa
`Dense(n_clases, softmax)` con `use_bias=True`. Se lee con `model.layers[-1].bias.numpy()`.

- Se exporta un snapshot tras cada época si `glossary_snapshots=true`.
- El `glosario.json` final se copia desde el mejor checkpoint (mayor macro-F1 de validación).
- `index` = posición lexicográfica estable de `class_label`; `name` = `class_label`.
- Se añade `value_source: "final_dense_bias"` y `checkpoint` en el documento para trazabilidad.

**Razonamiento**: es un parámetro efectivamente aprendido y modificado durante el entrenamiento, tal
como pide la propuesta. La probabilidad media de validación sería más interpretable pero no sería un
peso entrenable.

---

## D6. Splits sin fuga

**Decisión**:

1. Si `metadata.split` está presente (`train`/`val`/`test`), se respeta.
2. Si no, agrupar por `sample_id` y asignar 70/15/15 por clase con semilla fija.
3. Guardar `split.json` con `sample_id → split`, clase y conteos por split.
4. Verificar explícitamente que cada `sample_id` aparece una sola vez.

**Razonamiento**: las variantes de una muestra comparten contenido; separarlas inflaría las métricas.
La estratificación evita clases ausentes en validación/prueba. Para clases con menos de 3 muestras se
emite una advertencia y se garantiza al menos una en train.

---

## D7. Desbalance de clases

**Decisión**: `sklearn.utils.class_weight.compute_class_weight("balanced")` sobre el split de
entrenamiento, pasado a `model.fit(class_weight=...)`. Reporte macro y weighted.

**Razonamiento**: el subset léxico es mucho mayor que el de frutas; sin pesos, el modelo ignoraría
las clases minoritarias.

---

## D8. Carga de datos y rutas

**Decisión**: `--dataset-root` con default `dataset_out` relativo a la raíz del repositorio y
variable de entorno `LSEC_DATASET_ROOT` como override. El loader:

- Lee `index.csv` si existe y valida `status ∈ {ok, partial}`.
- Resuelve `keypoints.json` y `frames/` desde `metadata.artifacts` o desde la ruta del índice.
- Convierte rutas relativas a absolutas respecto de `dataset_root`.
- Registra y omite muestras corruptas sin abortar.

**Razonamiento**: el contrato del 004 usa rutas relativas a `dataset_out/`; el default funciona en el
repositorio y el override permite datasets externos.

---

## D9. Artefactos y reproducibilidad

**Decisión**: cada corrida escribe `artifacts/<timestamp>_<run_name>/`:

```text
best_model.keras
history.csv
metrics.json
confusion_matrix.png
glosario.json
split.json
run_config.json
```

`run_config.json` incluye `schema_version`, commit (`git rev-parse HEAD`), semilla, versiones de
TensorFlow/NumPy, rutas y todos los hiperparámetros. `history.csv` guarda pérdida y métricas por
época.

---

## D10. Pruebas

- Unitarias sin TensorFlow: config, dataset, preprocessing, sequences, glossary, BLEU, splits.
- Unitarias con TensorFlow (skip si no está): formas del modelo y salida softmax.
- Smoke: fixture sintético 2 clases × 2 muestras × 10 frames, 1 época, verifica artefactos y
  glosario.
- Determinismo: dos ejecuciones con misma semilla y datos comparan macro-F1.
