# Tasks: Optimización del modelo LSTM con k-folds y aumentación dirigida on-the-fly

**Input**: Design documents from `specs/012-optimizacion-lstm-kfold/`
**Prerequisites**: `plan.md` (requerido), `spec.md` (historias de usuario), `research.md`, `data-model.md`, `contracts/`, `quickstart.md`

**Tests**: Incluidos en modalidad TDD por mandato del Principio III de `.specify/memory/constitution.md` (definir pruebas antes de implementar cada historia).

**Organization**: Tareas agrupadas por historia de usuario para permitir implementación y verificación independiente.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Puede ejecutarse en paralelo (archivos distintos, sin dependencia en tareas incompletas)
- **[Story]**: Historia de usuario a la que pertenece (`US1`, `US2`, `US3`, `US4`)
- Todas las rutas son relativas a la raíz del repositorio (`002-modelo-lstm/` y `specs/012-optimizacion-lstm-kfold/`)

---

## Phase 1: Setup (Infraestructura compartida)

**Purpose**: Actualizar configuraciones base y fixtures sintéticos compartidos para `dataset_out`.

- [X] T001 Actualizar configuraciones por defecto (`dataset_root: "../dataset_out"`, `k_folds: 3`, `min_videos_por_clase: 2`, bloques `aumentacion` y `cache`) en `002-modelo-lstm/configs/dataset.json` y `002-modelo-lstm/configs/train.json`
- [X] T002 [P] Extender el fixture sintético para generar `dataset_out` con `index.csv`, estados `ok`/`partial`/`failed`, clases desbalanceadas (1, 2, 3 y 4 videos) y muestras multivariante en `002-modelo-lstm/tests/conftest.py`

---

## Phase 2: Foundational (Prerrequisitos bloqueantes)

**Purpose**: Modelos de configuración validados y corrección de `learning_rate` requeridos por todas las historias.

**⚠️ CRITICAL**: Ninguna historia de usuario debe implementarse hasta completar esta fase.

- [X] T003 [P] Escribir pruebas unitarias de `ConfiguracionAumentacion` (rechazo de `espejado_horizontal`, `objetivo_por_clase >= 2`, `max_transformaciones` en `1..5`, rangos de rotación/traslación/escala/ruido/contraste), `ConfiguracionCache` (`limite_memoria_mb >= 16`) y `k_folds ∈ {3, 4}` en `002-modelo-lstm/tests/test_config.py`
- [X] T004 [P] Escribir prueba unitaria que verifique que `build_model()` aplica `learning_rate` al optimizador Adam en `002-modelo-lstm/tests/test_model.py`
- [X] T005 Implementar `ConfiguracionAumentacion` (`activa=True`, `objetivo_por_clase=4` con `>= 2`, `max_transformaciones=2` en `1..5`, `tecnicas` únicas dentro de `["rotacion_ligera", "traslacion", "escala", "ruido_gaussiano", "cambio_contraste"]` rechazando `espejado_horizontal`, `0 < angulo_max_grados < 15`, `0 < max_px_x/y <= 15`, `0.85 <= escala_min <= 1.0 <= escala_max <= 1.15`, `0 < ruido_imagen_sigma_max <= 0.2` default `0.05`, `0 < ruido_keypoints_sigma_max <= 0.05` default `0.01`, `0.1 <= contraste_min <= 1.0 <= contraste_max <= 2.0` default `0.8..1.2`), `ConfiguracionCache` (`activa=True`, `limite_memoria_mb=1024` con `>= 16`), `k_folds: Literal[3, 4] = 3`, `min_videos_por_clase: int = 2` y `dataset_root = Path("../dataset_out")` en `002-modelo-lstm/src/modelo_lstm/config.py`
- [X] T006 [P] Actualizar `build_model()` para recibir y aplicar `learning_rate: float = 1e-3` en `Adam(learning_rate=learning_rate)` en `002-modelo-lstm/src/modelo_lstm/model.py`

**Checkpoint**: Configuración validada y `learning_rate` conectado — pueden iniciar las historias de usuario.

---

## Phase 3: User Story 1 - Entrenar con validación cruzada k-fold directamente desde `dataset_out` (Priority: P1) 🎯 MVP

**Goal**: Descubrir muestras directamente desde `dataset_out` (con `index.csv` y respaldo por carpetas) y construir `k` pliegues (`k ∈ {3, 4}`) estratificados por clase y agrupados por video original (`source_sample_id`) sin fuga de datos, excluyendo y reportando clases con `< 2` videos.

**Independent Test**: Ejecutar pruebas de descubrimiento y k-fold sobre el fixture sintético de `dataset_out` (clases con 1, 2, 3 y 4 videos) con `k = 3` y `k = 4`, y `--dry-run` desde CLI, verificando cero fuga, cobertura exacta 1× en validación por video elegible, exclusión de clases con 1 video y determinismo por semilla.

### Tests for User Story 1 ⚠️

> **NOTE: Escribir estas pruebas primero y verificar que FALLAN antes de implementar**

- [X] T007 [P] [US1] Añadir prueba de contrato que valide `DocumentoPliegues` contra `specs/012-optimizacion-lstm-kfold/contracts/pliegues.schema.json` en `002-modelo-lstm/tests/test_contracts.py`
- [X] T008 [P] [US1] Añadir pruebas de descubrimiento directo desde `dataset_out` vía `index.csv` y respaldo de carpetas (aceptando `ok` y `partial`, omitiendo `failed`/sin etiqueta/sin frames, agrupando variantes por `source_sample_id`) en `002-modelo-lstm/tests/test_dataset.py`
- [X] T009 [P] [US1] Crear pruebas de particionado k-fold (`k=3` y `k=4`, cero fuga por `source_sample_id`, cada video elegible en validación en exactamente 1 pliegue, clases de 2 videos en pliegues distintos, exclusión y reporte de clases con `< 2` videos, error en español si hay `< 2` clases activas, determinismo por semilla) en `002-modelo-lstm/tests/test_kfold.py`

### Implementation for User Story 1

- [X] T010 [US1] Ampliar `discover_samples()` para leer `index.csv` cuando exista en `dataset_root` (con respaldo al recorrido de carpetas), aceptar `status` `"ok"` y `"partial"`, omitir `"failed"`/sin etiqueta/sin frames y preservar `source_sample_id` en `002-modelo-lstm/src/modelo_lstm/dataset.py`
- [X] T011 [US1] Implementar `ClaseExcluida`, `AsignacionPliegue`, `DocumentoPliegues`, `construir_pliegues()` (`StratifiedGroupKFold` + invariante determinista de separación para clases de 2 videos) y `guardar_pliegues()` en `002-modelo-lstm/src/modelo_lstm/dataset.py`
- [X] T012 [US1] Añadir banderas CLI de `train` (`--k-folds`, `--solo-pliegue`, `--objetivo-por-clase`, `--max-transformaciones`, `--limite-cache-mb`, `--learning-rate`) con validación y errores en español en `002-modelo-lstm/src/modelo_lstm/cli.py`
- [X] T013 [US1] Añadir pruebas de CLI para `--k-folds` (3, 4 e inválido), `--solo-pliegue` (válido y fuera de rango), `--dry-run` sobre `dataset_out` y las nuevas banderas en `002-modelo-lstm/tests/test_cli.py`

**Checkpoint**: User Story 1 funcional y verificable de forma independiente (descubrimiento + k-fold sin fuga + CLI `--dry-run`).

---

## Phase 4: User Story 2 - Aumentación dirigida on-the-fly con un pool aleatorio de transformaciones (Priority: P1)

**Goal**: Generar secuencias sintéticas en memoria durante el entrenamiento de cada pliegue para las clases bajo `objetivo_por_clase`, combinando de 1 a `max_transformaciones` técnicas distintas del pool de 5 transformaciones (`rotacion_ligera`, `traslacion`, `escala`, `ruido_gaussiano`, `cambio_contraste`, sin `espejado_horizontal`), sincronizadas entre keyframes y keypoints y reproducibles por semilla.

**Independent Test**: Verificar en pruebas unitarias e integración que el déficit exacto `objetivo_por_clase - n_c` se genera solo para clases bajo el objetivo, con transformaciones geométricas idénticas en imagen y keypoints constantes en la secuencia, sin tocar validación ni escribir archivos en `dataset_out`.

### Tests for User Story 2 ⚠️

- [X] T014 [P] [US2] Crear pruebas unitarias del pool de 5 transformaciones (sincronía afín imagen+keypoints constante en toda la secuencia, marcado `out_of_frame`, recorte de intensidad a `[0, 1]`, ruido en imagen `<= 0.05` y en keypoints `<= 0.01`, contraste `0.8..1.2`, exclusión de `espejado_horizontal`, déficit exacto por clase, 1..2 técnicas distintas, determinismo por `(seed, pliegue, epoca, sample_id, indice_replica)` y 0 escritura en `dataset_out`) en `002-modelo-lstm/tests/test_aumentacion.py`

### Implementation for User Story 2

- [X] T015 [US2] Crear `EspecificacionSintetica`, `RegistroAumentacionPliegue`, derivación determinista de sub-semilla y `planificar_epoca()` (cálculo de déficit por clase en entrenamiento del pliegue) en `002-modelo-lstm/src/modelo_lstm/aumentacion.py`
- [X] T016 [US2] Implementar las 3 transformaciones geométricas sincronizadas (`rotacion_ligera`, `traslacion`, `escala` con matriz afín compartida para imagen y keypoints centrada en hombros o `(0.5, 0.5)`) y las 2 visuales/señal (`ruido_gaussiano` y `cambio_contraste`) junto con `aplicar_pool_aleatorio()` en `002-modelo-lstm/src/modelo_lstm/aumentacion.py`
- [X] T017 [US2] Añadir `construir_tensor_desde_datos()` para generar el tensor de 4 canales `(H, W, 4)` a partir de imagen gris en memoria (`uint8`/`float32`) y keypoints ya transformados en `002-modelo-lstm/src/modelo_lstm/preprocessing.py`
- [X] T018 [US2] Añadir `construir_secuencia_desde_arreglos()` para aplicar padding/truncado determinista sobre frames y keypoints en memoria sin leer disco en `002-modelo-lstm/src/modelo_lstm/sequences.py`
- [X] T019 [US2] Integrar `planificar_epoca()` y `aplicar_pool_aleatorio()` exclusivamente en el generador de entrenamiento de cada pliegue y guardar `estadisticas_aumentacion.json` por pliegue en `002-modelo-lstm/src/modelo_lstm/train.py`

**Checkpoint**: User Stories 1 y 2 verificables en conjunto (k-fold + aumentación dirigida on-the-fly sincronizada).

---

## Phase 5: User Story 3 - Entrenamiento con menor consumo de recursos (Priority: P2)

**Goal**: Eliminar las lecturas repetidas de disco tras la primera carga mediante una caché base compacta (`uint8` + keypoints con límite LRU), eliminar el buffer gigante de `shuffle` en `tf.data` y reducir la validación a una sola pasada por época.

**Independent Test**: Entrenar un pliegue de 2+ épocas sobre el fixture verificando `lecturas_disco` igual al número de muestras únicas (0 lecturas adicionales en épocas 2+), advertencia y desalojo LRU al exceder `limite_memoria_mb`, ausencia de `dataset.shuffle(buffer_size=len(samples))` y exactamente 1 recorrido de validación por época.

### Tests for User Story 3 ⚠️

- [X] T020 [P] [US3] Crear pruebas unitarias de `CacheMuestrasBase` (almacenamiento `uint8`, 0 relecturas de disco tras primera carga, límite `limite_memoria_mb` con advertencia en español y desalojo LRU, nunca cachea secuencias sintéticas, omisión segura con advertencia ante imagen ilegible) en `002-modelo-lstm/tests/test_cache.py`
- [X] T021 [P] [US3] Crear pruebas de optimización de entrenamiento verificando 1 sola pasada de validación por época (calculando `val_loss`, `val_accuracy` y `val_macro_f1` sobre clases presentes), barajado en Python sin buffer gigante en `tf.data` y 0 lecturas de disco en época 2+ en `002-modelo-lstm/tests/test_train_opt.py`

### Implementation for User Story 3

- [X] T022 [US3] Implementar `MuestraCacheada` y `CacheMuestrasBase` (`OrderedDict` LRU acotado por `limite_memoria_mb`, advertencia en español, contadores `lecturas_disco`, `aciertos_cache`, `desalojos`) en `002-modelo-lstm/src/modelo_lstm/cache.py`
- [X] T023 [US3] Refactorizar `make_dataset()` para consumir `CacheMuestrasBase`, barajar la lista de descriptores en Python con semilla determinista por `(seed, pliegue, epoca)` y eliminar `dataset.shuffle(buffer_size=len(samples))` en `002-modelo-lstm/src/modelo_lstm/train.py`
- [X] T024 [US3] Implementar callback `ValidacionUnicaPorEpoca` (registrado antes de `EarlyStopping` y `ReduceLROnPlateau`) que recorra validación una sola vez con `model(features, training=False)`, calcule `val_loss`, `val_accuracy` y `val_macro_f1` solo sobre clases presentes, actualice `logs`, guarde mejor checkpoint + glosario y conserve las probabilidades OOF del mejor checkpoint en `002-modelo-lstm/src/modelo_lstm/train.py`
- [X] T025 [US3] Retirar `validation_data=val_dataset` de `model.fit()` y conectar `ValidacionUnicaPorEpoca` y `CacheMuestrasBase` en el ciclo de entrenamiento de cada pliegue en `002-modelo-lstm/src/modelo_lstm/train.py`

**Checkpoint**: Entrenamiento optimizado en tiempo y RAM con validación única por época y caché base `uint8`.

---

## Phase 6: User Story 4 - Reporte agregado de la validación cruzada y modelo final (Priority: P2)

**Goal**: Orquestar los `k` pliegues con persistencia incremental (tolerante a interrupciones), publicar el modelo final y su glosario desde el mejor pliegue por `val_macro_f1`, generar `reporte_kfold.json` y `predicciones_oof.json`, y habilitar `evaluate` sobre las predicciones OOF manteniendo compatibilidad con `predict` y `validate-glossary`.

**Independent Test**: Ejecutar una corrida completa k-fold (`k = 3`, 2 épocas) sobre el fixture sintético, verificar todos los artefactos (`pliegue_0..2/`, `pliegues.json`, `reporte_kfold.json`, `predicciones_oof.json`, `best_model.keras`, `glosario.json`), ejecutar `evaluate`, `validate-glossary` y `predict` sobre la corrida resultante y validar todos los JSON contra sus esquemas.

### Tests for User Story 4 ⚠️

- [X] T026 [P] [US4] Añadir pruebas de contrato que validen la salida real de `_write_run_config()` contra `specs/012-optimizacion-lstm-kfold/contracts/run-config-kfold.schema.json` y de `reporte_kfold.json` contra `specs/012-optimizacion-lstm-kfold/contracts/reporte-kfold.schema.json` (manteniendo intactas las pruebas legacy de `005`) en `002-modelo-lstm/tests/test_contracts.py`
- [X] T027 [P] [US4] Actualizar y ampliar el flujo extremo a extremo (`train` k-fold → `reporte_kfold.json` + `predicciones_oof.json` + modelo final del mejor pliegue → `evaluate` OOF → `validate-glossary` → `predict` + resiliencia ante interrupción de pliegue) en `002-modelo-lstm/tests/test_smoke.py`

### Implementation for User Story 4

- [X] T028 [US4] Implementar la orquestación completa de `k` pliegues en `train()` (modelo recién inicializado por pliegue con `config.learning_rate`, soporte de `solo_pliegue` para entrenar un único pliegue, subcarpetas `pliegue_<i>/`, guardado incremental tras cada pliegue para preservar avances ante interrupción, registro de `duracion_seg` por época en `history.csv`, `duracion_epocas_seg` y `muestras_omitidas` por pliegue y `pico_ram_mb` en `reporte_kfold.json`, consolidación de `predicciones_oof.json` y `reporte_kfold.json` con accuracy/macro-F1/top-3/BLEU-1 por pliegue, media, desviación estándar, métricas OOF, `clases_ausentes_val` y publicación de `best_model.keras` + `glosario.json` del mejor pliegue en `run_dir`) en `002-modelo-lstm/src/modelo_lstm/train.py`
- [X] T029 [US4] Actualizar `_write_run_config()` para escribir `run_config.json` con `schema_version: "2.0"` e incluir `k_folds`, `min_videos_por_clase`, `aumentacion` y `cache` en `002-modelo-lstm/src/modelo_lstm/train.py`
- [X] T030 [US4] Actualizar `evaluate()` para detectar `predicciones_oof.json` en `run_dir` (modo `oof` por defecto en corridas k-fold) y calcular clasificación, BLEU (por muestra, por contexto y de corpus) y `confusion_matrix.png` sin perder compatibilidad con corridas legacy basadas en `split.json` en `002-modelo-lstm/src/modelo_lstm/evaluate.py`
- [X] T031 [US4] Actualizar el parser de `evaluate` para aceptar `--split {auto,oof,val,test}` (por defecto `auto`) en `002-modelo-lstm/src/modelo_lstm/cli.py`

**Checkpoint**: Todas las historias de usuario (US1–US4) completas y verificables extremo a extremo.

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Documentación en español, regresión completa y validación de reproducibilidad y guía rápida.

- [X] T032 [P] Actualizar la documentación de uso local y en Google Colab GPU (consumo de `dataset_out`, k-folds, aumentación dirigida, caché base y evaluación OOF) en `002-modelo-lstm/README.md`
- [X] T033 Ejecutar la suite completa de regresión (`pytest`) y verificación de compilación (`python -m compileall -q src tests`) en `002-modelo-lstm/` confirmando cero fallos y cero modificaciones sobre `dataset_out`
- [X] T034 Ejecutar validación de reproducibilidad (`delta_macro_f1 < 0.01` con misma semilla) y escenarios 1–3 de `specs/012-optimizacion-lstm-kfold/quickstart.md`, dejando listo el protocolo de benchmark en Colab GPU para SC-004 y SC-005

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: Sin dependencias — puede iniciar de inmediato.
- **Foundational (Phase 2)**: Depende de Phase 1 — **BLOQUEA** todas las historias de usuario.
- **US1 (Phase 3)**: Depende de Phase 2.
- **US2 (Phase 4)**: Depende de Phase 2 (y se integra en `train.py` con US1 en T019).
- **US3 (Phase 5)**: Depende de Phase 2 (caché `cache.py` puede implementarse en paralelo a US1/US2; su integración en `train.py` T023–T025 va tras T019).
- **US4 (Phase 6)**: Depende de US1, US2 y US3 en `train.py` (T028 consolida el bucle k-fold completo con caché, aumentación y validación única).
- **Polish (Phase 7)**: Depende de todas las historias completas.

### Parallel Opportunities

- **Phase 1**: `T001` y `T002` en paralelo.
- **Phase 2**: `T003`, `T004` y `T006` en paralelo antes de integrar `T005`.
- **US1**: `T007`, `T008` y `T009` en paralelo antes de `T010`–`T011`.
- **US2 / US3 (módulos independientes)**: `aumentacion.py` (`T014`–`T016`) y `cache.py` (`T020`, `T022`) viven en archivos distintos y pueden desarrollarse en paralelo antes de converger en `train.py`.
- **US4**: `T026`, `T027` y `T030` pueden prepararse en paralelo a `T028`–`T029`.

---

## Parallel Example: User Story 1

```text
# Lanzar las 3 pruebas de US1 en paralelo (archivos distintos):
T007: Contract test pliegues.schema.json en 002-modelo-lstm/tests/test_contracts.py
T008: Discovery tests dataset_out/index.csv en 002-modelo-lstm/tests/test_dataset.py
T009: K-fold no-leakage tests en 002-modelo-lstm/tests/test_kfold.py
```

---

## Implementation Strategy

### MVP First (User Story 1 + User Story 2)

1. Completar Phase 1 (Setup) y Phase 2 (Foundational).
2. Completar Phase 3 (US1: consumo `dataset_out` + k-fold sin fuga) y validar con `pytest tests/test_dataset.py tests/test_kfold.py`.
3. Completar Phase 4 (US2: aumentación dirigida on-the-fly) y validar con `pytest tests/test_aumentacion.py`.

### Incremental Delivery

4. Completar Phase 5 (US3: caché base `uint8` + validación única por época) y validar con `pytest tests/test_cache.py tests/test_train_opt.py`.
5. Completar Phase 6 (US4: reporte k-fold + OOF + modelo final + `evaluate`) y validar con `pytest tests/test_contracts.py tests/test_smoke.py`.
6. Completar Phase 7 (documentación, regresión completa y protocolo Colab GPU).

---

## Phase 8: Convergence

- [X] T035 Añadir prueba automatizada de resiliencia ante interrupción a mitad de pliegues en `002-modelo-lstm/tests/test_smoke.py` (simulando fallo en el pliegue 1 y verificando que `pliegue_0/` conserva sus artefactos y `reporte_kfold.json` marca el pliegue 0 como `completado` y los pliegues 1 y 2 como `incompleto`) per `spec.md: Edge Cases / T027` (partial)
- [X] T036 Añadir prueba unitaria que verifique que dos épocas consecutivas (`epoca=0` vs `epoca=1`) generan transformaciones sintéticas distintas a partir de la misma muestra base cacheada en `002-modelo-lstm/tests/test_aumentacion.py` per `US3/AC3 / FR-021` (partial)
