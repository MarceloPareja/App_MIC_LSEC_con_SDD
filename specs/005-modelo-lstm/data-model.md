# Data Model: Modelo LSTM–CNN y glosario

**Feature**: `005-modelo-lstm` | **Fecha**: 2026-12-11

Se implementan con Pydantic 2 en `002-modelo-lstm/src/modelo_lstm/config.py` y
`glossary.py`. Los JSON de salida usan `schema_version = "1.0"`.

---

## Relaciones

```text
DatasetIndex
 ├── SampleRecord (0..N)
 │    ├── FrameRecord (10–15)
 │    └── SequenceTensor (T,128,128,4)
 ├── SplitDocument (1)
 └── GlossaryDocument (1)
      └── GlossaryEntry (1 por clase)

RunArtifacts
 ├── RunConfig
 ├── MetricsDocument
 │    ├── ClassificationMetrics
 │    └── BleuMetrics
 ├── ConfusionMatrix
 └── PredictionResult (0..N, solo en predict)
```

---

## Entidades de entrada

### `SampleRecord`

| Campo | Tipo | Obligatorio | Validación |
|---|---|---|---|
| `sample_id` | `str` | Sí | Único; patrón `vb_\d{6}` o `fruit_<slug>_<stem>` |
| `subset` | `Literal["lexical_level","fruits_subset"]` | Sí | — |
| `class_label` | `str` | Sí | No vacío |
| `class_index` | `int` | Sí | `>= 0`; orden lexicográfico estable |
| `variant` | `Literal["uniform"]` | Sí | v1 solo `uniform` |
| `split` | `Literal["train","val","test"]` | Sí | Asignado o leído de metadata |
| `frames` | `list[FrameRecord]` | Sí | 10–15; ordenado por `frame_index` |
| `keypoints_path` | `Path` | Sí | Debe existir |
| `frames_dir` | `Path` | Sí | Debe existir |
| `status` | `Literal["ok","partial"]` | Sí | `failed` se excluye |
| `context_id` | `str \| None` | No | Desde `contexts.json`; si falta, `subset` |

### `FrameRecord`

| Campo | Tipo | Validación |
|---|---|---|
| `frame_index` | `int` | `>= 0`, monótono |
| `timestamp_ms` | `float` | `>= 0` |
| `image_path` | `Path` | Existe y es legible |
| `groups` | `dict[str, list[Keypoint3D]]` | Claves `pose`, `left_hand`, `right_hand`; `face` opcional |

### `Keypoint3D`

| Campo | Tipo | Validación |
|---|---|---|
| `id` | `int` | `>= 0` |
| `name` | `str` | No vacío |
| `x` | `float` | `[0,1]` |
| `y` | `float` | `[0,1]` |
| `z` | `float` | Sin rango fijo |
| `visibility` | `float` | `[0,1]` |
| `out_of_frame` | `bool` | `true` → no se dibuja |

### `SequenceTensor`

| Campo | Tipo | Validación |
|---|---|---|
| `tensor` | `ndarray (T,H,W,4)` | `T` entre 10 y 15; `H=W` según `image_size`; float32 en `[0,1]` |
| `mask` | `ndarray (T,)` | `1` frame real, `0` padding |
| `num_real_frames` | `int` | `10 <= n <= 15` |

Canales: `0` imagen gris, `1` heatmap pose, `2` heatmap mano izquierda, `3` heatmap mano derecha.

---

## Salidas

### `GlossaryDocument` (`glosario.json`)

```json
{
  "schema_version": "1.0",
  "updated_at": "2026-12-11T00:00:00Z",
  "value_source": "final_dense_bias",
  "checkpoint": "best_model.keras",
  "words": [
    { "index": 0, "name": "comprar_comida", "value": -0.0421 },
    { "index": 1, "name": "pedir_ayuda", "value": 0.3187 }
  ]
}
```

Reglas:

1. `words` ordenado por `index`; `index` contiguo desde 0.
2. Sin `name` duplicados; sin valores `NaN`/`inf`.
3. Cobertura exacta de las clases del modelo.
4. `value` es el bias del neurón de salida; puede ser negativo.

### `SplitDocument` (`split.json`)

```json
{
  "schema_version": "1.0",
  "seed": 42,
  "source": "generated",
  "ratios": { "train": 0.7, "val": 0.15, "test": 0.15 },
  "samples": [
    { "sample_id": "vb_000001", "class_label": "comprar_comida", "split": "train" }
  ],
  "counts": {
    "train": 850, "val": 180, "test": 182,
    "by_class": { "comprar_comida": { "train": 60, "val": 13, "test": 13 } }
  }
}
```

### `ClassificationMetrics`

| Campo | Tipo | Descripción |
|---|---|---|
| `accuracy` | `float` | Exactitud global |
| `precision_macro` | `float` | Precisión macro |
| `recall_macro` | `float` | Recall macro |
| `f1_macro` | `float` | F1 macro |
| `f1_weighted` | `float` | F1 ponderado |
| `top3_accuracy` | `float` | Acierto en top-3 |
| `per_class` | `dict[str, ClassMetric]` | Precisión, recall, F1 y soporte por clase |

### `BleuMetrics`

```json
{
  "smoothing": "method4",
  "tokenizer": "class_label_lowercase_underscore_to_space",
  "per_sample": [
    {
      "sample_id": "vb_000001",
      "reference": "comprar comida",
      "hypothesis": "comprar comida",
      "bleu_1": 1.0,
      "bleu_2": 1.0,
      "bleu_3": 1.0,
      "bleu_4": 1.0
    }
  ],
  "per_context": [
    {
      "context_id": "lexical_level",
      "context_source": "subset",
      "samples": 1142,
      "bleu_1": 0.82,
      "bleu_2": 0.78,
      "bleu_3": 0.75,
      "bleu_4": 0.71
    }
  ],
  "corpus": {
    "bleu_1": 0.82,
    "bleu_2": 0.78,
    "bleu_3": 0.75,
    "bleu_4": 0.71
  }
}
```

Reglas:

1. `bleu_1..4` en `[0,1]`.
2. `per_sample` tiene una entrada por muestra evaluada.
3. `per_context` agrupa por `contexts.json` o por `subset` (`context_source` lo declara).
4. `corpus` es el BLEU acumulado de todo el conjunto de prueba.

### `MetricsDocument` (`metrics.json`)

| Campo | Tipo | Validación |
|---|---|---|
| `schema_version` | `"1.0"` | — |
| `run_id` | `str` | No vacío |
| `classification` | `ClassificationMetrics` | — |
| `bleu` | `BleuMetrics` | — |
| `confusion_matrix` | `{labels, matrix, image_path}` | Matriz `n×n` |
| `per_class_bleu` | `dict[str, float]` | BLEU-1 por clase |
| `run` | `{commit, seed, dataset_root, created_at}` | — |

### `PredictionResult` (`predict`)

```json
{
  "schema_version": "1.0",
  "sample_id": "vb_000001",
  "predicted": { "index": 3, "name": "comprar_comida", "value": -0.0421 },
  "probability": 0.87,
  "top3": [
    { "index": 3, "name": "comprar_comida", "probability": 0.87 },
    { "index": 7, "name": "pedir_ayuda", "probability": 0.09 },
    { "index": 1, "name": "gasolina", "probability": 0.02 }
  ],
  "model": "best_model.keras",
  "glossary": "glosario.json"
}
```

### `RunConfig` (`run_config.json`)

| Campo | Tipo | Validación |
|---|---|---|
| `schema_version` | `"1.0"` | — |
| `run_id` | `str` | No vacío |
| `commit` | `str \| null` | SHA de git si existe |
| `seed` | `int` | `>= 0` |
| `dataset_root` | `str` | Ruta existente en ejecución |
| `variant` | `"uniform"` | — |
| `subsets` | `list[str]` | Subconjunto de `lexical_level`/`fruits_subset` |
| `max_frames` | `int` | `10..15` |
| `image_size` | `[int,int]` | `>= 64` |
| `batch_size` | `int` | `>= 1` |
| `epochs` | `int` | `>= 1` |
| `learning_rate` | `float` | `> 0` |
| `class_weight` | `bool` | — |
| `glossary_snapshots` | `bool` | — |
| `tensorflow_version` | `str` | — |
| `numpy_version` | `str` | — |

---

## Transiciones de estado

```text
descubierta → validada → secuencia_lista → entrenamiento → mejor_checkpoint → glosario_final
                                                      ↘ evaluación → métricas
                                                      ↘ predicción → resultado
```

Una muestra corrupta pasa a `omitida` con motivo y no interrumpe el lote.
