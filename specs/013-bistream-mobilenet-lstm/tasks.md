# Tasks: Modelo bi-stream MobileNetV3 + Keypoints + LSTM para LSEC

**Input**: Design documents from `/specs/013-bistream-mobilenet-lstm/`

**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/`, `quickstart.md`

**Tests**: Incluidas de forma obligatoria antes de cada implementación (Principio III de `.specify/memory/constitution.md` y `SC-004`).

**Organization**: Las tareas están agrupadas por historia de usuario para permitir implementación y validación independientes.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Puede ejecutarse en paralelo (archivos distintos, sin dependencias pendientes)
- **[Story]**: Historia de usuario a la que pertenece (`US1`, `US2`, `US3`)
- Todas las tareas incluyen rutas exactas de archivo dentro de `002-modelo-lstm/` o `specs/013-bistream-mobilenet-lstm/`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Actualizar la configuración base y verificar dependencias del paquete `002-modelo-lstm`.

- [X] T001 Actualizar la configuración por defecto con `image_size: [224, 224]`, manteniendo `batch_size: 4`, y añadiendo las nuevas secciones `modelo`, `keypoints`, `exportacion` y `evaluacion` según `data-model.md` en `002-modelo-lstm/configs/train.json`
- [X] T002 [P] Verificar y declarar dependencias necesarias (`scikit-learn`, `matplotlib`, `tensorflow`, `pydantic`, `opencv-python`) en `002-modelo-lstm/pyproject.toml`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Esquema de configuración validado, caché base a `224×224` y aumentación sincronizada que bloquean todas las historias de usuario.

**⚠️ CRITICAL**: Ninguna historia de usuario debe comenzar hasta completar esta fase.

- [X] T003 Escribir pruebas unitarias de validación para `ConfiguracionModelo` (`backbone="mobilenet_v3_small"`, `backbone_weights` en `{"imagenet", None}`, `backbone_trainable_layers >= 0`, `classifier_units=128`, `classifier_dropout=0.4`), `ConfiguracionKeypoints` (`forward_fill=True`, `umbral_confianza=0.20` en `[0, 1]`), `ConfiguracionExportacion` (`tflite_cuantizacion` en `{"fp16", "fp32", "dynamic"}`, `tolerancia_probabilidad=0.02`), `ConfiguracionEvaluacion` (`generar_graficos=True`, `umbral_indeterminado=0.0`) e `image_size=(224, 224)` en `002-modelo-lstm/tests/test_config.py`
- [X] T004 Implementar los modelos Pydantic de configuración (`ConfiguracionModelo`, `ConfiguracionKeypoints`, `ConfiguracionExportacion`, `ConfiguracionEvaluacion`) y actualizar `image_size` por defecto a `(224, 224)` en `002-modelo-lstm/src/modelo_lstm/config.py`
- [X] T005 [P] Adaptar la caché base en memoria (`CacheMuestrasBase`) para almacenar frames `uint8` de 1 canal a `(224, 224)` + keypoints base respetando `limite_memoria_mb` y política LRU en `002-modelo-lstm/src/modelo_lstm/cache.py` y actualizar sus pruebas en `002-modelo-lstm/tests/test_cache.py`
- [X] T006 [P] Verificar y ajustar la aumentación dirigida on-the-fly sincronizada entre frames `224×224` y keypoints (manteniendo excluido `espejado_horizontal`) en `002-modelo-lstm/src/modelo_lstm/aumentacion.py` y actualizar sus pruebas en `002-modelo-lstm/tests/test_aumentacion.py`

**Checkpoint**: Configuración, caché y aumentación listas para las historias de usuario.

---

## Phase 3: User Story 2 - Manejo consistente de keypoints faltantes o de baja confianza (Priority: P1)

**Goal**: Compactar los 57 keypoints LSEC (`pose`, `left_hand`, `right_hand`) en un vector determinista de `285` valores normalizados respecto al centro anatómico (hombros + nariz) y escala entre hombros, aplicando `forward_fill` (activado por defecto) u omitiendo puntos sin historial con confianza `< 0.20`, y construir secuencias bi-stream alineadas.

**Independent Test**: Ejecutar `pytest tests/test_preprocessing.py tests/test_sequences.py` verificando relleno hacia adelante en frames intermedios, omisión (`[0, 0, 0, 0, 0]`) en primer frame o con `forward_fill=False` cuando la confianza `< 0.20`, referencia anatómica hombros + nariz con respaldo y alineación temporal exacta entre `frames` y `keypoints`.

### Tests for User Story 2 ⚠️

> **NOTE: Escribir estas pruebas PRIMERO y verificar que FALLAN antes de implementar**

- [X] T007 [P] [US2] Escribir pruebas unitarias para `forward_fill` temporal, omisión de puntos `< 0.20` o `out_of_frame` sin historial previo (primer frame), normalización con centro hombros + nariz y escala entre hombros (incluyendo respaldo), orden fijo de 57 puntos (`285` valores, clip `[-5.0, 5.0]`) y frames `224×224×3` en `002-modelo-lstm/tests/test_preprocessing.py`
- [X] T008 [P] [US2] Escribir pruebas unitarias de `SecuenciaBiStream` verificando formas `frames (T, 224, 224, 3)` y `keypoints (T, 285)`, padding/submuestreo determinista sincronizado y manejo de grupo anatómico completamente ausente en `002-modelo-lstm/tests/test_sequences.py`

### Implementation for User Story 2

- [X] T009 [US2] Implementar `aplicar_forward_fill_secuencia`, normalización anatómica (centro de puntos válidos en `{left_shoulder, right_shoulder, nose}` y escala entre hombros con respaldo `(0.5, 0.5, 0.0)` / `1.0`), compactación `compactar_keypoints_frame` (`float32 (285,)`, 57 puntos × `[x_norm, y_norm, z_norm, visibilidad, mascara]`, omisión `< 0.20` → ceros con máscara `0.0`) y preparación visual `224×224×3` en `[0.0, 1.0]` en `002-modelo-lstm/src/modelo_lstm/preprocessing.py`
- [X] T010 [US2] Reemplazar `SequenceTensor` por `SecuenciaBiStream` (`frames`, `keypoints`, `mask`, `num_real_frames`) en `construir_secuencia_desde_arreglos` y `build_sequence` aplicando `forward_fill` y umbral `0.20` de forma determinista en `002-modelo-lstm/src/modelo_lstm/sequences.py`

**Checkpoint**: La preparación de secuencias bi-stream y keypoints faltantes funciona y pasa sus pruebas de forma independiente.

---

## Phase 4: User Story 1 - Entrenar el clasificador bi-stream reemplazando el modelo actual (Priority: P1) 🎯 MVP

**Goal**: Reemplazar `ConvLSTM2D` por el modelo bi-stream (`frames` `224×224×3` → `MobileNetV3Small` ImageNet → `LSTM`; `keypoints` `285` compactados → fusión temporal → `LSTM + BatchNormalization + Dropout` → cabeza clasificadora conservada `dense_features → dropout → softmax`) e integrarlo al entrenamiento k-fold existente.

**Independent Test**: Ejecutar `pytest tests/test_model.py tests/test_contracts.py tests/test_kfold.py tests/test_train_opt.py tests/test_glossary.py` comprobando las dos entradas, conservación de la cabeza clasificadora y sesgos del glosario, y entrenamiento k-fold completo sin errores sobre fixture sintético.

### Tests for User Story 1 ⚠️

> **NOTE: Escribir estas pruebas PRIMERO y verificar que FALLAN antes de implementar**

- [X] T011 [P] [US1] Escribir pruebas de arquitectura y contrato del modelo bi-stream (dos entradas `frames` `(T, 224, 224, 3)` y `keypoints` `(T, 285)`, `MobileNetV3Small` con `backbone_weights=None` congelado y con *fine-tuning* parcial, rama visual `LSTM`, rama keypoints, fusión hacia `LSTM + BatchNormalization + Dropout`, cabeza conservada `dense_features`/`dropout`/`softmax` con `use_bias=True` y `dtype="float32"`) en `002-modelo-lstm/tests/test_model.py` y `002-modelo-lstm/tests/test_contracts.py`
- [X] T012 [P] [US1] Actualizar pruebas de entrenamiento k-fold, validación única por época, caché y extracción de sesgos para `glosario.json` con el modelo de dos entradas en `002-modelo-lstm/tests/test_kfold.py`, `002-modelo-lstm/tests/test_train_opt.py` y `002-modelo-lstm/tests/test_glossary.py`

### Implementation for User Story 1

- [X] T013 [US1] Reemplazar la arquitectura `ConvLSTM2D` por el modelo bi-stream (`Rescaling(2.0, offset=-1.0)` + `TimeDistributed(MobileNetV3Small(weights="imagenet", pooling="avg", include_preprocessing=False))` con congelamiento/descongelamiento configurable + `visual_lstm` `return_sequences=True`, proyección de `keypoints`, `Concatenate`, bloque `LSTM + BatchNormalization + Dropout` y cabeza clasificadora conservada `dense_features → dropout → softmax`) en `002-modelo-lstm/src/modelo_lstm/model.py`
- [X] T014 [US1] Adaptar el generador `tf.data.Dataset` (`{"frames": ..., "keypoints": ...}`), bucle k-fold, validación única desde caché y escritura de `history.csv` por pliegue en `002-modelo-lstm/src/modelo_lstm/train.py`
- [X] T015 [US1] Actualizar argumentos CLI de `train` (resolución, `backbone-weights`, `backbone-trainable-layers`, `forward-fill`, `umbral-confianza`) en `002-modelo-lstm/src/modelo_lstm/cli.py` y actualizar `002-modelo-lstm/tests/test_cli.py`

**Checkpoint**: MVP funcional — el modelo bi-stream reemplaza al anterior y completa entrenamiento k-fold + generación de `glosario.json` sobre `dataset_out`.

---

## Phase 5: User Story 3 - Evaluar, predecir y exportar el modelo para nube y respaldo local móvil (Priority: P2)

**Goal**: Enriquecer la evaluación OOF con las estadísticas y los 6 gráficos PNG de `vision_pipeline`, adaptar `predict` a las dos entradas, e implementar la exportación dual verificada `.keras` (nube) + `.tflite` `FP16` (respaldo local móvil) con medición de latencias.

**Independent Test**: Ejecutar `pytest tests/test_export.py tests/test_evaluate.py tests/test_smoke.py` verificando exportación `.tflite` `FP16` con discrepancia `<= 0.02` frente a `.keras` y coincidencia top-1, generación de `metrics.json` extendido + 6 gráficos PNG en `graficos/`, e inferencia coherente con `glosario.json`.

### Tests for User Story 3 ⚠️

> **NOTE: Escribir estas pruebas PRIMERO y verificar que FALLAN antes de implementar**

- [X] T016 [P] [US3] Escribir pruebas unitarias y de contrato para exportación dual `.keras` + `.tflite` (`fp16` por defecto, `fp32`, `dynamic`), verificación de las dos entradas (`frames`, `keypoints`), discrepancia máxima `<= 0.02`, coincidencia top-1, latencias `p50_ms`/`p95_ms` y reporte de error en español en `002-modelo-lstm/tests/test_export.py`
- [X] T017 [P] [US3] Escribir pruebas de estadísticas extendidas estilo `vision_pipeline` (`tp`, `fp`, `fn`, `macro`, `ponderado`, `indeterminados`, `cobertura_predicciones`, `clases_predichas_unicas`, distribución de confianza, latencia) y generación de los 6 gráficos PNG (`matriz_confusion.png`, `metricas_por_clase.png`, `curvas_precision_recall.png`, `historial_entrenamiento.png`, `distribucion_confianza.png`, `curvas_roc.png`) en `002-modelo-lstm/tests/test_evaluate.py`

### Implementation for User Story 3

- [X] T018 [US3] Implementar exportación dual y validación `.keras` → `.tflite` (`fp16` por defecto, desenrollado de `LSTM` para compatibilidad TFLite nativa, validación numérica `<= 0.02` y top-1, medición de latencias `p50_ms`/`p95_ms`/`tasa_menor_1s` y guardado de `exportacion_tflite.json`) en `002-modelo-lstm/src/modelo_lstm/export.py`
- [X] T019 [P] [US3] Implementar generación de los 6 gráficos PNG estilo `vision_pipeline` en `<run_dir>/graficos/` con vista legible para vocabularios grandes (325 clases) en `002-modelo-lstm/src/modelo_lstm/graficos.py`
- [X] T020 [US3] Actualizar `evaluate.py` para inferencia bi-stream de dos entradas, estadísticas extendidas estilo `vision_pipeline` en `metrics.json`, latencias y generación de `confusion_matrix.png` + `graficos/*.png` en `002-modelo-lstm/src/modelo_lstm/evaluate.py`
- [X] T021 [US3] Actualizar `predict.py` para inferencia bi-stream con dos entradas sobre `.keras` y soporte de inferencia/verificación sobre `.tflite` en `002-modelo-lstm/src/modelo_lstm/predict.py`
- [X] T022 [US3] Añadir subcomando `export-tflite` y conectar exportación TFLite opcional al finalizar `train` en `002-modelo-lstm/src/modelo_lstm/cli.py` y `002-modelo-lstm/src/modelo_lstm/train.py`
- [X] T023 [US3] Actualizar la prueba de extremo a extremo (entrenamiento, evaluación con 6 gráficos, predicción, glosario y exportación `.tflite`) en `002-modelo-lstm/tests/test_smoke.py`

**Checkpoint**: Evaluación enriquecida, inferencia bi-stream y exportación dual `.keras` + `.tflite` `FP16` completamente operativas y verificadas.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Documentación trazable con diagramas UML/Mermaid y validación integral de regresión.

- [X] T024 [P] Actualizar la arquitectura por capas, tensores `(B, T, 224, 224, 3)` y `(B, T, 285)`, diagramas Mermaid de componentes/flujo y exportación dual en `002-modelo-lstm/docs/arquitectura_modelo.md`
- [X] T025 [P] Actualizar instrucciones de instalación, configuración `224×224`, subcomando `export-tflite` y reporte de gráficos en `002-modelo-lstm/README.md`
- [X] T026 Ejecutar suite completa de pruebas (`pytest`), compilación (`python -m compileall -q src tests`) y escenarios de validación de `specs/013-bistream-mobilenet-lstm/quickstart.md` desde `002-modelo-lstm/`

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1 (Setup)**: Sin dependencias — puede iniciar de inmediato.
- **Phase 2 (Foundational)**: Depende de Phase 1 — **BLOQUEA** las fases de historias de usuario.
- **Phase 3 (US2 — Keypoints & Secuencias Bi-Stream, P1)**: Depende de Phase 2 — produce `preprocessing.py` y `sequences.py` consumidos por US1 y US3.
- **Phase 4 (US1 — Modelo Bi-Stream & Entrenamiento k-fold, P1 🎯 MVP)**: Depende de Phase 3 (`SecuenciaBiStream`).
- **Phase 5 (US3 — Evaluación estilo `vision_pipeline`, Predicción & Exportación Dual, P2)**: Depende de Phase 4 (`model.py` y `train.py`).
- **Phase 6 (Polish)**: Depende de Phase 5.

### Parallel Opportunities

- **Phase 2**: `T005` (`cache.py`) y `T006` (`aumentacion.py`) pueden ejecutarse en paralelo tras `T004`.
- **Phase 3 (US2)**: `T007` y `T008` (pruebas) en paralelo antes de `T009 → T010`.
- **Phase 4 (US1)**: `T011` y `T012` (pruebas) en paralelo antes de `T013 → T014 → T015`.
- **Phase 5 (US3)**: `T016` y `T017` (pruebas) en paralelo; luego `T018` (`export.py`) y `T019` (`graficos.py`) en paralelo antes de integrarlos en `T020`, `T021`, `T022` y `T023`.
- **Phase 6**: `T024` (`docs/arquitectura_modelo.md`) y `T025` (`README.md`) en paralelo antes de `T026`.

## Implementation Strategy

### MVP First (Phases 1–4: Setup + Foundational + US2 + US1)
1. Completar configuración, caché `224×224` y aumentación sincronizada (Phases 1–2).
2. Completar vectorización de keypoints `285` con `forward_fill` + umbral `0.20` y `SecuenciaBiStream` (Phase 3 / US2).
3. Reemplazar `ConvLSTM2D` por `MobileNetV3Small + LSTM` + keypoints + clasificador conservado y conectar `train.py` (Phase 4 / US1).
4. **Hito de validación temprana**: correr 1 pliegue en Colab GPU (`quickstart.md` Escenario 3) para confirmar que `val_loss < 5.7838` y desaparece el colapso de modo.

### Incremental Delivery (Phases 5–6: US3 + Polish)
5. Añadir exportación dual `.keras` + `.tflite` `FP16` y evaluación con estadísticas + 6 gráficos PNG estilo `vision_pipeline` (Phase 5 / US3).
6. Actualizar documentación UML/Mermaid y validar la suite completa (`Phase 6`).
