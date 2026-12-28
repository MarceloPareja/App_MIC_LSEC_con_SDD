# Tasks: Modelo LSTM–CNN para interpretación LSEC

**Input**: Design documents from `/specs/005-modelo-lstm/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md

**Tests**: Incluidas porque el plan y el quickstart las exigen para validar el modelo.

**Organization**: Tareas agrupadas por historia de usuario para implementación y prueba independientes.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Puede ejecutarse en paralelo (archivos distintos, sin dependencias pendientes).
- **[Story]**: Historia a la que pertenece (`US1`, `US2`, `US3`).

## Path Conventions

- Proyecto único: `002-modelo-lstm/src/`, `002-modelo-lstm/tests/`.
- Artefactos generados: `002-modelo-lstm/artifacts/`.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Inicialización del paquete y configuración base.

- [x] T001 Crear la estructura de `002-modelo-lstm/` con `src/modelo_lstm/`, `tests/`, `configs/` y `artifacts/` según `plan.md`.
- [x] T002 Crear `002-modelo-lstm/pyproject.toml` con dependencias TensorFlow, NumPy, OpenCV, Pydantic, scikit-learn, matplotlib, NLTK, pytest y jsonschema.
- [x] T003 [P] Crear `002-modelo-lstm/.gitignore` excluyendo `.venv/`, `artifacts/`, `__pycache__/` y `*.keras`.
- [x] T004 [P] Crear `002-modelo-lstm/configs/train.json` y `002-modelo-lstm/configs/dataset.json` con los valores de `quickstart.md`.
- [x] T005 [P] Crear `002-modelo-lstm/README.md` con instalación, uso y estructura del paquete.
- [x] T006 Documentar en `002-modelo-lstm/README.md` la creación del venv con Python 3.11/3.12 y la instalación con `pip install -e ".[dev]"`.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Infraestructura compartida que bloquea todas las historias.

**⚠️ CRITICAL**: Ninguna historia puede comenzar hasta completar esta fase.

- [x] T007 Implementar `TrainConfig` y `DatasetConfig` con validación Pydantic en `002-modelo-lstm/src/modelo_lstm/config.py` (semilla >= 0, `max_frames` 10–15, `image_size` >= 64, subset válido).
- [x] T008 Implementar `SampleRecord`, `FrameRecord` y `Keypoint3D` en `002-modelo-lstm/src/modelo_lstm/dataset.py` conforme a `data-model.md`.
- [x] T009 Implementar el descubrimiento del dataset en `002-modelo-lstm/src/modelo_lstm/dataset.py`: leer `index.csv` o recorrer carpetas, resolver rutas relativas y omitir `failed`/sin etiqueta registrando el motivo.
- [x] T010 Implementar `002-modelo-lstm/src/modelo_lstm/glossary.py`: esquema `GlossaryDocument`, validación de índices contiguos, nombres únicos, valores finitos y cobertura exacta de clases.
- [x] T011 Implementar `002-modelo-lstm/src/modelo_lstm/preprocessing.py`: imagen gris 128×128 normalizada y heatmaps gaussianos de pose/mano izquierda/mano derecha con amplitud `visibility`.
- [x] T012 Implementar `002-modelo-lstm/src/modelo_lstm/sequences.py`: padding por repetición del último frame, truncado uniforme a 15 y máscara `(T,)`.
- [x] T013 Implementar la generación de splits agrupados por `sample_id` en `002-modelo-lstm/src/modelo_lstm/dataset.py`: usar `metadata.split` si existe; si no, 70/15/15 estratificado con semilla y `split.json` (sin fuga).
- [x] T014 Implementar `002-modelo-lstm/src/modelo_lstm/bleu.py`: tokenización, `sentence_bleu`/`corpus_bleu` con smoothing method4, BLEU-1..4 por muestra y contexto, y agregación por clase.
- [x] T015 Crear el fixture sintético en `002-modelo-lstm/tests/fixtures/` con 2 clases × 2 muestras × 10 frames, `keypoints.json` y `metadata.json` válidos.

**Checkpoint**: Foundation ready — US1, US2 y US3 pueden comenzar.

---

## Phase 3: User Story 1 - Entrenar el modelo y generar el glosario (Priority: P1) 🎯 MVP

**Goal**: Entrenar `ConvLSTM2D → CNN → softmax`, guardar el mejor checkpoint y exportar `glosario.json` con el `value` aprendido.

**Independent Test**: Ejecutar `train` sobre el fixture y verificar los siete artefactos y el glosario.

### Tests for User Story 1

- [x] T016 [P] [US1] Probar `TrainConfig`/`DatasetConfig` en `002-modelo-lstm/tests/test_config.py`.
- [x] T017 [P] [US1] Probar el descubrimiento y las entidades del dataset en `002-modelo-lstm/tests/test_dataset.py`.
- [x] T018 [P] [US1] Probar preprocessing y secuencias en `002-modelo-lstm/tests/test_preprocessing.py` y `002-modelo-lstm/tests/test_sequences.py`.
- [x] T019 [P] [US1] Probar el glosario (esquema, duplicados, faltantes, valores no finitos) en `002-modelo-lstm/tests/test_glossary.py`.
- [x] T020 [P] [US1] Probar el modelo (formas de entrada/salida y softmax) en `002-modelo-lstm/tests/test_model.py` con `pytest.importorskip("tensorflow")`.

### Implementation for User Story 1

- [x] T021 [US1] Implementar `build_model(n_classes, max_frames, image_size)` con dos ramas ConvLSTM2D (32/64 y 16/32), CNN 64→32, GAP, Dense 128, Dropout 0.4 y softmax en `002-modelo-lstm/src/modelo_lstm/model.py`.
- [x] T022 [US1] Implementar `GlossaryCallback` que lea el bias de la capa final y actualice `glosario.json` por época cuando `glossary_snapshots=true` en `002-modelo-lstm/src/modelo_lstm/glossary.py`.
- [x] T023 [US1] Implementar el bucle `train` en `002-modelo-lstm/src/modelo_lstm/train.py`: `tf.data`, class weights, `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint` y `history.csv`.
- [x] T024 [US1] Persistir `run_config.json` (commit, semilla, versiones, rutas e hiperparámetros) y `split.json` en `002-modelo-lstm/src/modelo_lstm/train.py`.
- [x] T025 [US1] Exportar el `glosario.json` final desde el mejor checkpoint por macro-F1 en `002-modelo-lstm/src/modelo_lstm/train.py`.
- [x] T026 [US1] Implementar el comando `train` con `--dry-run` en `002-modelo-lstm/src/modelo_lstm/cli.py` y el entrypoint `python -m modelo_lstm`.
- [x] T027 [US1] Añadir la prueba smoke de entrenamiento (1 época, fixture, artefactos y glosario) en `002-modelo-lstm/tests/test_smoke.py`.

**Checkpoint**: US1 funcional e independiente; MVP listo.

---

## Phase 4: User Story 2 - Evaluar precisión y BLEU contextual (Priority: P2)

**Goal**: Evaluar el modelo con métricas de clasificación y BLEU por muestra, corpus y contexto.

**Independent Test**: Ejecutar `evaluate` sobre el fixture y verificar `metrics.json` y `confusion_matrix.png`.

### Tests for User Story 2

- [x] T028 [P] [US2] Probar BLEU (perfección, suavizado, corpus y contexto) en `002-modelo-lstm/tests/test_bleu.py`.
- [x] T029 [P] [US2] Probar la evaluación completa sobre el fixture en `002-modelo-lstm/tests/test_evaluate.py`.

### Implementation for User Story 2

- [x] T030 [US2] Implementar métricas de clasificación (accuracy, precisión/recall/F1 macro y weighted, top-3, por clase) en `002-modelo-lstm/src/modelo_lstm/evaluate.py`.
- [x] T031 [US2] Integrar BLEU por muestra, corpus y contexto (`contexts.json` o `subset`) en `002-modelo-lstm/src/modelo_lstm/evaluate.py`.
- [x] T032 [US2] Generar `confusion_matrix.png` y `metrics.json` conforme a `contracts/metrics.schema.json` en `002-modelo-lstm/src/modelo_lstm/evaluate.py`.
- [x] T033 [US2] Implementar el comando `evaluate` con `--split`, `--contexts` y `--output` en `002-modelo-lstm/src/modelo_lstm/cli.py`.
- [x] T034 [US2] Validar `metrics.json` contra el esquema JSON en `002-modelo-lstm/tests/test_evaluate.py`.

**Checkpoint**: US1 y US2 funcionan de forma independiente.

---

## Phase 5: User Story 3 - Predecir una muestra individual (Priority: P3)

**Goal**: Predecir una muestra y devolver palabra, valor de glosario, probabilidad y top-3.

**Independent Test**: Ejecutar `predict` sobre una muestra del fixture y validar la salida JSON.

### Tests for User Story 3

- [x] T035 [P] [US3] Probar `predict` y `validate-glossary` en `002-modelo-lstm/tests/test_predict.py`.

### Implementation for User Story 3

- [x] T036 [US3] Implementar `predict_sample(model, glossary, sample, config)` en `002-modelo-lstm/src/modelo_lstm/predict.py`.
- [x] T037 [US3] Implementar el comando `predict` con salida JSON conforme a `contracts/prediction.schema.json` en `002-modelo-lstm/src/modelo_lstm/cli.py`.
- [x] T038 [US3] Implementar el comando `validate-glossary` con códigos de salida `0/2` en `002-modelo-lstm/src/modelo_lstm/cli.py`.
- [x] T039 [US3] Manejar muestras corruptas o incompletas con error claro sin escribir artefactos parciales en `002-modelo-lstm/src/modelo_lstm/predict.py`.

**Checkpoint**: Las tres historias funcionan de forma independiente.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Documentación, reproducibilidad y validación final.

- [x] T040 [P] Actualizar `002-modelo-lstm/README.md` con CLI, artefactos, BLEU y limitaciones.
- [x] T041 [P] Validar que todos los JSON de salida cumplen `contracts/*.schema.json` en `002-modelo-lstm/tests/test_contracts.py`.
- [x] T042 Ejecutar `pytest` completo y corregir fallos en `002-modelo-lstm/`.
- [x] T043 Ejecutar la prueba de reproducibilidad (dos `train` con misma semilla) y documentar la diferencia de macro-F1.
- [x] T044 Verificar el criterio de rendimiento de `predict` (< 2 s en CPU) y documentarlo en `002-modelo-lstm/README.md`.
- [x] T045 Ejecutar los escenarios de `specs/005-modelo-lstm/quickstart.md` y registrar resultados.
- [x] T046 Revisar que no haya secretos, rutas absolutas ni artefactos grandes versionados en `002-modelo-lstm/`.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: sin dependencias.
- **Foundational (Phase 2)**: depende de Setup; bloquea US1, US2 y US3.
- **US1 (Phase 3)**: depende de Foundational; no depende de US2/US3.
- **US2 (Phase 4)**: depende de Foundational y del modelo de US1 para evaluar.
- **US3 (Phase 5)**: depende de Foundational y del modelo/glosario de US1.
- **Polish (Phase 6)**: depende de US1, US2 y US3.

### Within Each User Story

- Tests antes de la implementación.
- Config/entidades antes de servicios.
- Modelo antes de entrenamiento.
- Entrenamiento antes de evaluación/predicción.
- Historia completa antes de pasar a la siguiente.

### Parallel Opportunities

- T003, T004 y T005 en paralelo.
- T016–T020 en paralelo.
- T028–T029 en paralelo.
- T040 y T041 en paralelo.

---

## Parallel Example: User Story 1

```text
Task: "Probar config en 002-modelo-lstm/tests/test_config.py"
Task: "Probar dataset en 002-modelo-lstm/tests/test_dataset.py"
Task: "Probar preprocessing/secuencias en 002-modelo-lstm/tests/test_preprocessing.py y test_sequences.py"
Task: "Probar glosario en 002-modelo-lstm/tests/test_glossary.py"
Task: "Probar modelo en 002-modelo-lstm/tests/test_model.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Completar Phase 1: Setup.
2. Completar Phase 2: Foundational.
3. Completar Phase 3: US1.
4. **STOP and VALIDATE**: `train` sobre el fixture produce modelo y glosario.

### Incremental Delivery

1. Setup + Foundational → base lista.
2. US1 → entrenamiento y glosario (MVP).
3. US2 → evaluación con precisión y BLEU.
4. US3 → predicción individual y validación de glosario.
5. Polish → documentación y validación final.

---

## Notes

- `[P]` = archivos distintos, sin dependencias pendientes.
- Cada historia es independientemente completable y testeable.
- Verificar que las pruebas fallen antes de implementar.
- Commit tras cada tarea o grupo lógico con ámbito `(005)`.
- Evitar tareas vagas y conflictos de archivo entre historias.
