# Implementation Plan: Modelo LSTM–CNN para interpretación LSEC

**Branch**: `005-modelo-lstm` | **Date**: 2026-12-11 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/005-modelo-lstm/spec.md`

## Summary

Construir un paquete Python independiente en `002-modelo-lstm/` que entrene y evalúe un modelo
híbrido `ConvLSTM2D → CNN refinadora → softmax` sobre el dataset ya filtrado por el pipeline 004
(`dataset_out/`, variante `uniform`, subsets `lexical_level` y `fruits_subset`). Cada muestra se
representa como una secuencia de 10–15 frames con la imagen filtrada y mapas de landmarks de pose y
manos. El entrenamiento mantiene un `glosario.json` versionado (`index`, `name`, `value`) cuyo
`value` se actualiza con el peso aprendido de la capa final. La evaluación reporta precisión,
recall, macro-F1, top-3, matriz de confusión y **BLEU-1 a BLEU-4 con suavizado**, tanto por muestra
como a nivel de corpus/contexto. La entrega incluye CLI `train`, `evaluate`, `predict` y
`validate-glossary`, con splits sin fuga, semilla fija y artefactos trazables.

## Technical Context

**Language/Version**: Python 3.11/3.12 (recomendado 3.12; el sistema tiene 3.13, que requiere un venv
aparte para TensorFlow).

**Primary Dependencies**: TensorFlow 2.16+ / Keras 3, NumPy, OpenCV (`opencv-python`), Pydantic 2,
scikit-learn, matplotlib, NLTK (BLEU), pytest, jsonschema.

**Storage**: Sistema de archivos. Entrada `dataset_out/` (JPEG, `keypoints.json`, `metadata.json`,
`index.csv`). Salida en `002-modelo-lstm/artifacts/<run_id>/`.

**Testing**: pytest. Pruebas unitarias sin TensorFlow para loader/glosario/splits/BLEU; prueba
smoke con TensorFlow sobre un fixture sintético de 2 clases × 2 muestras × 10 frames.

**Target Platform**: CLI offline en CPU, Windows/Linux.

**Project Type**: Paquete Python + CLI de entrenamiento (no servicio, no app móvil).

**Performance Goals**: Predicción de una muestra < 2 s en CPU; entrenamiento por lotes con
`tf.data` y caché en memoria; evaluación del split de prueba en minutos.

**Constraints**: No reprocesar video ni filtros; variante `uniform`; splits agrupados por
`sample_id`; glosario con una entrada por clase; sin exportación móvil en v1; BLEU con suavizado;
presupuesto de memoria moderado (128×128×4 por frame).

**Scale/Scope**: ~1 218 muestras (1 142 léxicas + 76 de frutas), 1 variante por muestra, 10–15
frames por muestra, hasta ~40 clases léxicas + clases de frutas.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Gate | Evidence | Result |
|---|---|---|
| I. Reproducibilidad determinista | Semilla fija, `split.json`, `run_config.json`, versiones fijadas | PASS |
| II. Integridad del dataset y splits sin fuga | Consume `dataset_out/` del 004; agrupa por `sample_id`; usa `metadata.split` si existe | PASS |
| III. Contratos versionados | `glosario.schema.json`, `metrics.schema.json`, `prediction.schema.json`, `schema_version` | PASS |
| IV. Evaluación multicriterio | Precisión/recall/macro-F1/top-3 + BLEU-1..4 por muestra y corpus/contexto | PASS |
| V. Reutilización y offline | CLI offline en CPU; reutiliza `keypoints.json`/`metadata.json`; sin app móvil | PASS |

Sin violaciones; no se requiere `Complexity Tracking`.

## Project Structure

### Documentation (this feature)

```text
specs/005-modelo-lstm/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   ├── cli.md
│   ├── glossary.schema.json
│   ├── metrics.schema.json
│   ├── prediction.schema.json
│   └── run-config.schema.json
├── checklists/
│   └── requirements.md
└── tasks.md
```

### Source Code (repository root)

```text
002-modelo-lstm/
├── pyproject.toml
├── README.md
├── .gitignore
├── configs/
│   ├── train.json
│   └── dataset.json
├── src/modelo_lstm/
│   ├── __init__.py
│   ├── config.py            # Pydantic: TrainConfig, DatasetConfig
│   ├── dataset.py           # index/keypoints/metadata, SampleRecord, splits
│   ├── preprocessing.py     # resize, normalización, heatmaps de landmarks
│   ├── sequences.py         # padding/truncado determinista y máscaras
│   ├── glossary.py          # carga, actualización, validación, exportación
│   ├── model.py             # ConvLSTM2D + CNN + softmax
│   ├── bleu.py              # BLEU-1..4 por muestra y corpus/contexto
│   ├── train.py             # bucle de entrenamiento y callbacks
│   ├── evaluate.py          # métricas de clasificación + BLEU
│   ├── predict.py           # inferencia individual
│   └── cli.py               # train/evaluate/predict/validate-glossary
├── tests/
│   ├── fixtures/            # dataset sintético mínimo
│   ├── test_config.py
│   ├── test_dataset.py
│   ├── test_preprocessing.py
│   ├── test_sequences.py
│   ├── test_glossary.py
│   ├── test_bleu.py
│   ├── test_model.py
│   ├── test_contracts.py
│   └── test_smoke.py
└── artifacts/               # generado, ignorado en git
```

**Structure Decision**: Paquete único Python con `src/`. Se evita depender de `vision_pipeline` en
tiempo de ejecución; solo se consume su contrato de salida. La carpeta `002-modelo-lstm/` conserva el
nombre solicitado y queda separada de los specs.

## Implementation Phases

### Phase 0 — Research (`research.md`)

Decisiones documentadas: BLEU con NLTK (`sentence_bleu`/`corpus_bleu`, smoothing method4),
padding/truncado de secuencias, codificación de landmarks como heatmaps, arquitectura ConvLSTM2D y
sus límites de exportación, extracción del `value` del glosario desde el bias de salida, estrategia
de split agrupado y manejo de desbalance.

### Phase 1 — Design & Contracts

1. `data-model.md` con entidades, campos, validaciones y estados.
2. `contracts/glossary.schema.json`.
3. `contracts/metrics.schema.json` (clasificación + BLEU).
4. `contracts/prediction.schema.json`.
5. `contracts/run-config.schema.json`.
6. `contracts/cli.md`.
7. `quickstart.md` con escenarios ejecutables.

### Phase 2 — Implementation (`/speckit.implement`)

Orden previsto:

1. Crear estructura, `pyproject.toml`, configs y `.gitignore`.
2. Implementar `config.py` y validación de configuración.
3. Implementar `dataset.py` (index, metadata, keypoints, descubrimiento y splits).
4. Implementar `preprocessing.py` y `sequences.py`.
5. Implementar `glossary.py` con esquema y validación.
6. Implementar `bleu.py` (por muestra, corpus y contexto).
7. Implementar `model.py` y verificar formas.
8. Implementar `train.py` con callbacks de checkpoint y glosario.
9. Implementar `evaluate.py` (clasificación + BLEU + matriz de confusión).
10. Implementar `predict.py` y `cli.py`.
11. Crear fixture sintético y pruebas unitarias + smoke.
12. Documentar `README.md` y ejecutar quickstart.

## Data Flow

```text
dataset_out/ (004)
  ├── index.csv / metadata.json / keypoints.json / frames/*.jpg
  ↓
dataset.py: SampleRecord por sample_id; split agrupado
  ↓
preprocessing.py: imagen 128×128 + heatmaps pose/manos
  ↓
sequences.py: tensor (T,128,128,4) con padding/truncado
  ↓
model.py: ConvLSTM2D ×2 ramas → CNN → GAP → Dense → softmax
  ↓
train.py: checkpoint + glossary callback → artifacts/<run_id>/
  ↓
evaluate.py: clasificación + BLEU por muestra/corpus/contexto
  ↓
predict.py: JSON con palabra, value, probabilidad y top-3
```

## Key Technical Decisions (resumen; detalle en `research.md`)

- Secuencia canónica `T=15` con padding por repetición del último frame y máscara; si hay más de 15,
  muestreo uniforme determinista.
- Imagen en escala de grises 128×128 normalizada; 3 canales de heatmaps (pose, mano izquierda, mano
  derecha) ponderados por `visibility`.
- Dos ramas ConvLSTM2D (32/64 y 16/32 filtros) concatenadas; CNN refinadora 64→32 con GAP; ReLU.
- `ConvLSTM2D` usa `activation="relu"` y `recurrent_activation="sigmoid"`.
- Glosario: `index` = orden lexicográfico estable de `class_label`; `value` = bias del neurón de
  salida correspondiente; el glosario final se exporta desde el mejor checkpoint por macro-F1.
- BLEU: tokenización de `class_label` (`_` → espacio, minúsculas); `sentence_bleu` por muestra y
  `corpus_bleu` por contexto; smoothing method4; se reportan BLEU-1..4.
- Contexto BLEU: `contexts.json` opcional (`sample_id → context_id`); si no existe, se agrupa por
  `subset` y se reporta además el BLEU por muestra.
- Split: `metadata.split` si existe; si no, 70/15/15 estratificado por clase y agrupado por
  `sample_id`, con semilla configurable.
- Desbalance: `class_weight='balanced'` calculado solo con el split de train.
- Errores por muestra: se registran y se omiten; nunca abortan la corrida completa.
- Sin exportación TFLite/ONNX en v1.

## Evaluation Design

`metrics.json` incluye:

- `classification`: accuracy, precision/recall/F1 macro y weighted, top-3, por clase.
- `bleu`: por muestra (`sample_id`, `reference`, `hypothesis`, `bleu_1..4`) y por contexto
  (`context_id`, `corpus_bleu_1..4`), con `smoothing`.
- `confusion_matrix`: matriz y ruta a la imagen.
- `run`: commit, semilla, rutas y versión.

## Risks & Mitigations

| Riesgo | Mitigación |
|---|---|
| TensorFlow no soporta Python 3.13 | venv 3.11/3.12 documentado en quickstart |
| Dataset real aún no generado | fixture sintético y `--dataset-root` configurable |
| Desbalance léxico/frutas | class weights y métricas macro |
| BLEU degenerado con etiquetas de una palabra | BLEU-1 como criterio principal; BLEU-2..4 informativos y contexto opcional |
| `ConvLSTM2D` no exportable a TFLite | fuera de alcance v1; se documenta para fase móvil |
| Memoria alta con 15×128×128×4 | `tf.data`, batch configurable y caché opcional |
