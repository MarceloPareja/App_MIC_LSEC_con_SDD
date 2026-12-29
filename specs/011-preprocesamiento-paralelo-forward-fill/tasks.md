# Tasks: Optimización paralela y relleno temporal (`forward_fill`) en preprocesamiento

**Input**: Design documents from `/specs/011-preprocesamiento-paralelo-forward-fill/`  
**Prerequisites**: [plan.md](./plan.md), [spec.md](./spec.md), [research.md](./research.md), [data-model.md](./data-model.md), [preprocesamiento-config.schema.json](./contracts/preprocesamiento-config.schema.json)

**Tests**: Obligatorios antes de la implementación conforme al Principio III de la constitución (`Pruebas antes de implementación`).

**Organization**: Tareas agrupadas por historia de usuario (`US1`, `US2`, `US3`) para permitir entrega incremental e independiente.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Puede ejecutarse en paralelo (archivos distintos, sin dependencia de tareas incompletas).
- **[Story]**: Historia de usuario a la que pertenece (`[US1]`, `[US2]`, `[US3]`).

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Preparación inicial de privacidad/Git y línea base de verificación

- [X] T001 Verificar y agregar `dataset_limpio/` a `.gitignore` si aún no está ignorado para proteger privacidad de videos y evitar versionado accidental
- [X] T002 [P] Verificar compilación y pruebas base existentes de preprocesamiento ejecutando `pytest tests/test_dataset_builder.py` y `python -m compileall -q src tests` en `vision_pipeline/`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Contratos de configuración y métricas transversales que bloquean a todas las historias de usuario

**⚠️ CRITICAL**: Completar esta fase antes de iniciar `US1`, `US2` o `US3`.

- [X] T003 [P] Crear pruebas de contrato y validación de configuración para `PreprocesamientoConfig`, `RecursosPreprocesamientoConfig` (`max_uso_cpu` en `(0.0, 1.0]` finito, `max_workers_auto >= 1`, `ram_por_worker_mb >= 128`, `ram_libre_reserva_mb >= 0`), `ForwardFillConfig` (`habilitado` booleano o atajo bool, `umbral_confianza` en `[0.0, 1.0]` finito) y `workers` (`int >= 1 | None`) en `vision_pipeline/tests/test_preprocesamiento_recursos.py`
- [X] T004 Implementar `RecursosPreprocesamientoConfig`, `ForwardFillConfig` y extender `PreprocesamientoConfig` (`workers`, `recursos`, `forward_fill`) con validadores estrictos (`extra="forbid"`) en `vision_pipeline/src/vision_pipeline/etapas/configuracion.py`
- [X] T005 [P] Extender `resumir_rendimiento` con soporte opcional retrocompatible de `duracion_total_ms` (usado para calcular `tasa_unidad_s` y serializado como `str` en `condiciones`, conservando exactamente las 5 claves permitidas en `rendimiento` por `_validar_rendimiento`) y metadatos `str` adicionales en `condiciones` en `vision_pipeline/src/vision_pipeline/etapas/comun.py`

**Checkpoint**: Configuración validada y bloque de métricas de rendimiento listos para `US1`, `US2` y `US3`.

---

## Phase 3: User Story 1 - Acelerar el preprocesamiento con paralelización de CPU (Priority: P1) 🎯 MVP

**Goal**: Procesar muestras de video en paralelo usando múltiples procesos de CPU con umbrales seguros de CPU y RAM, manteniendo equivalencia determinista, política de recopilación completa de fallos y reemplazo atómico de `dataset_out`.

**Independent Test**: Ejecutar preprocesamiento con `workers=1` y con múltiples trabajadores sobre un lote sintético de videos, verificando equivalencia de artefactos/índice/orden, respeto a los umbrales de CPU/RAM, reporte completo ante muestras fallidas con salida previa intacta y menor tiempo total en modo paralelo.

### Tests for User Story 1 ⚠️

> **NOTE: Escribir estas pruebas PRIMERO y verificar que FALLEN antes de implementar**

- [X] T006 [P] [US1] Agregar pruebas unitarias de `PlanRecursosPreprocesamiento` y `resolver_plan_recursos` (límite por `max_uso_cpu` dejando ≥1 núcleo libre con `cpus >= 2`, límite por RAM disponible con `ram_libre_reserva_mb` y `ram_por_worker_mb`, tope `max_workers_auto`, acotado seguro de `workers` explícito, fallback sin RAM consultable y 1 sola tarea → `workers=1`) en `vision_pipeline/tests/test_preprocesamiento_recursos.py`
- [X] T007 [P] [US1] Crear pruebas de integración para paralelización de preprocesamiento (equivalencia serie vs paralelo en índice/resumen/orden, aislamiento en directorios por muestra, fallo en una muestra recopila todos los fallos del lote y preserva `dataset_out` previo intacto, registro de `workers_efectivos`, `recursos` y `rendimiento` en `manifest.json`) en `vision_pipeline/tests/test_preprocesamiento_paralelo.py`

### Implementation for User Story 1

- [X] T008 [P] [US1] Implementar `PlanRecursosPreprocesamiento`, consulta portable de RAM disponible (Windows `GlobalMemoryStatusEx` / Linux `/proc/meminfo` / fallback `None`), `resolver_plan_recursos` y `limitar_hilos_worker` (`cv2.setNumThreads(1)` y `OMP/OPENBLAS/MKL_NUM_THREADS=1`) en `vision_pipeline/src/vision_pipeline/dataset/recursos.py`
- [X] T009 [US1] Implementar soporte de ejecución paralela con `ProcessPoolExecutor` (con `initializer` de límite de hilos, procesamiento aislado por muestra, recolección completa del lote incluyendo fallos individuales, orden determinista y registro de latencias por muestra en `BuildResult`) en `vision_pipeline/src/vision_pipeline/dataset/builder.py`
- [X] T010 [US1] Integrar `resolver_plan_recursos`, paso de `workers_efectivos` a `DatasetBuilder.build`, medición de `duracion_total_ms` y registro en `manifest.json` (`workers_solicitados`, `workers_efectivos`, `recursos` y `duracion_total_ms` numéricos en `configuration.preprocesamiento`, más `rendimiento` con 5 claves estrictas y `condiciones` en `str`) en `vision_pipeline/src/vision_pipeline/etapas/preprocesamiento.py`

**Checkpoint**: User Story 1 completa y verificable independientemente (`pytest tests/test_preprocesamiento_recursos.py tests/test_preprocesamiento_paralelo.py`).

---

## Phase 4: User Story 2 - Completar keypoints faltantes mediante `forward_fill` opcional (Priority: P2)

**Goal**: Permitir activar opcionalmente `forward_fill` (desactivado por defecto) para completar keypoints individuales de baja confianza o grupos anatómicos ausentes sobre los 10–15 keyframes seleccionados copiando desde el keyframe anterior más reciente de la misma muestra, conservando intacto el esquema `1.1`.

**Independent Test**: Ejecutar preprocesamiento sobre secuencias controladas con `forward_fill` desactivado (cero regresión) y activado (relleno por punto/grupo desde el keyframe anterior más reciente, sin relleno desde frames futuros cuando falta historial inicial, preservando puntos válidos y esquema `1.1`).

### Tests for User Story 2 ⚠️

> **NOTE: Escribir estas pruebas PRIMERO y verificar que FALLEN antes de implementar**

- [X] T011 [P] [US2] Crear pruebas unitarias exhaustivas de `aplicar_forward_fill` y `ResumenForwardFill` (desactivado sin cambios, grupo ausente reconstruido con `detection.<grupo>=True`, keypoint individual bajo `umbral_confianza` usando `min(visibility, presence)` o `visibility` si `presence is None` u `out_of_frame=True`, copia de coordenadas+`visibility`+`presence` con `out_of_frame=False`, fuentes históricas distintas `t-1` vs `t-3` por keypoint, bloque inicial sin historial permanece faltante sin rellenar desde futuro, puntos válidos intactos y validación estricta de `FrameKeypoints` 1.1) en `vision_pipeline/tests/test_forward_fill.py`

### Implementation for User Story 2

- [X] T012 [P] [US2] Implementar `ResumenForwardFill` y `aplicar_forward_fill(frames, umbral_confianza=0.5)` como módulo puro y determinista sobre la secuencia ordenada de keyframes seleccionados en `vision_pipeline/src/vision_pipeline/dataset/forward_fill.py`
- [X] T013 [US2] Integrar parámetros opcionales `forward_fill: bool = False` y `forward_fill_threshold: float = 0.5` en `DatasetBuilder.build` y `DatasetBuilder._sample_variants`, acumulando `ResumenForwardFill` en `BuildResult` sin alterar el comportamiento por defecto en `vision_pipeline/src/vision_pipeline/dataset/builder.py`
- [X] T014 [US2] Propagar `config.preprocesamiento.forward_fill` en `ejecutar_preprocesamiento` y registrar `habilitado`, `umbral_confianza` y `resumen` (`frames_evaluados`, `frames_completados`, `puntos_completados`, `grupos_completados`, `por_grupo`) en `manifest.json` en `vision_pipeline/src/vision_pipeline/etapas/preprocesamiento.py`

**Checkpoint**: User Story 2 completa y verificable independientemente (`pytest tests/test_forward_fill.py`).

---

## Phase 5: User Story 3 - Combinar paralelización y `forward_fill` de forma trazable y reproducible (Priority: P3)

**Goal**: Garantizar que ejecutar simultáneamente paralelización de CPU y `forward_fill` produzca resultados bit a bit equivalentes entre `workers=1` y `workers>1`, sin contaminación entre muestras, con conteos consolidados en `manifest.json` y transición limpia hacia la etapa 2 (`aumentacion`).

**Independent Test**: Ejecutar preprocesamiento con `forward_fill` activado en modo serie (`1` trabajador) y paralelo (`N > 1` trabajadores) sobre las mismas muestras, comprobar identidad exacta de keypoints y conteos del manifest, y ejecutar la etapa `aumentacion` sobre el `dataset_out` resultante sin errores.

### Tests for User Story 3 ⚠️

> **NOTE: Escribir estas pruebas PRIMERO y verificar que FALLEN antes de implementar**

- [X] T015 [P] [US3] Agregar pruebas de equivalencia combinada (`forward_fill` activado + `workers=1` vs `workers>1`), verificación de no contaminación entre muestras paralelas, consolidación exacta de `ResumenForwardFill` en `manifest.json` y transición extremo a extremo hacia `ejecutar_aumentacion` en `vision_pipeline/tests/test_preprocesamiento_paralelo.py`

### Implementation for User Story 3

- [X] T016 [US3] Asegurar la propagación de `forward_fill` y `forward_fill_threshold` dentro de las tareas serializables de workers paralelos y la agregación determinista de `ResumenForwardFill` en `vision_pipeline/src/vision_pipeline/dataset/builder.py`
- [X] T017 [US3] Verificar y exportar los símbolos públicos nuevos (`aplicar_forward_fill`, `ResumenForwardFill`, `resolver_plan_recursos`, `PlanRecursosPreprocesamiento`) en `vision_pipeline/src/vision_pipeline/dataset/__init__.py`

**Checkpoint**: Las tres historias de usuario funcionan de forma independiente y combinada, con transición verificada hacia la etapa 2 (`aumentacion`).

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Configuración por defecto documentada, regresión completa y validación de rendimiento

- [X] T018 [P] Actualizar la sección `preprocesamiento` con valores por defecto retrocompatibles (`workers: null`, `recursos`, `forward_fill: { "habilitado": false, "umbral_confianza": 0.5 }`) en `vision_pipeline/config/etapas.json`
- [X] T019 [P] Validar el contrato JSON Schema [preprocesamiento-config.schema.json](./contracts/preprocesamiento-config.schema.json) frente a `vision_pipeline/config/etapas.json` mediante prueba automatizada en `vision_pipeline/tests/test_preprocesamiento_recursos.py`
- [X] T020 Ejecutar suite completa de regresión (`pytest`), compilación (`python -m compileall -q src tests`) y escenarios de validación de [quickstart.md](./quickstart.md) (incluyendo medición de aceleración paralela vs serie) desde `vision_pipeline/`

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: Sin dependencias; inicia de inmediato.
- **Foundational (Phase 2)**: Depende de Phase 1; bloquea `US1`, `US2` y `US3`.
- **User Story 1 (Phase 3 — P1 🎯 MVP)**: Depende de Phase 2.
- **User Story 2 (Phase 4 — P2)**: Depende de Phase 2 (puede diseñarse/probarse en paralelo con US1 en archivos separados `forward_fill.py` / `test_forward_fill.py`; su integración en `builder.py` y `preprocesamiento.py` se secuencia tras T009/T010).
- **User Story 3 (Phase 5 — P3)**: Depende de `US1` y `US2`.
- **Polish (Phase 6)**: Depende de `US1`, `US2` y `US3`.

### Parallel Opportunities

- En Phase 2: `T003` y `T005` pueden ejecutarse en paralelo.
- En Phase 3 (`US1`): `T006` y `T007` (pruebas) en paralelo; `T008` en paralelo antes de `T009` → `T010`.
- En Phase 4 (`US2`): `T011` (pruebas) y luego `T012` (módulo puro) independientes antes de `T013` → `T014`.
- En Phase 6: `T018` y `T019` en paralelo antes de `T020`.

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Completar Phase 1 (`T001`–`T002`) y Phase 2 (`T003`–`T005`).
2. Completar Phase 3 (`T006`–`T010`) — preprocesamiento paralelo con límites seguros de CPU/RAM.
3. Validar independientemente `US1` antes de continuar con `US2` (`forward_fill`) y `US3` (combinación + transición a aumentación).

---

## Phase 7: Convergence

- [X] T021 Agregar prueba controlada de aceleración paralela sobre un lote de 8 o más videos sintéticos (con carga de trabajo reproducible por muestra) comparando `workers=1` frente a `workers=4` en `vision_pipeline/tests/test_preprocesamiento_paralelo.py` que verifique una reducción de al menos 40% en `duracion_total_ms` y mayor `tasa_unidad_s` en `manifest.json` per SC-001 (partial)
- [X] T022 Evitar el escaneo duplicado de `discover_inventory` aceptando un parámetro opcional `inventory: DatasetInventory | None = None` en `DatasetBuilder.build` (`vision_pipeline/src/vision_pipeline/dataset/builder.py`) y reutilizando `inventario_previo` desde `ejecutar_preprocesamiento` (`vision_pipeline/src/vision_pipeline/etapas/preprocesamiento.py`) per SC-001 (partial)
