# Tasks: Filtro de video y extracción de esqueleto 3D

**Input**: Design documents from `specs/004-filtro-mediapipe/`

**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/`, `quickstart.md`

**Tests**: Incluidos porque `plan.md` define pruebas unitarias y de integración para cada componente (`test_dataset_*`, `test_landmarks_3d`). Las pruebas se escriben antes de la implementación correspondiente.

**Organization**: Tareas agrupadas por historia de usuario para permitir implementación y validación independientes.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Puede ejecutarse en paralelo (archivos distintos, sin dependencia de tareas incompletas)
- **[Story]**: Historia de usuario asociada (`US1`–`US4`)
- Todas las rutas son relativas a la raíz del repositorio

## Path Conventions

- Código: `vision_pipeline/src/vision_pipeline/`
- Pruebas: `vision_pipeline/tests/`
- Configuración: `vision_pipeline/config/`
- Documentación de la funcionalidad: `specs/004-filtro-mediapipe/`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Preparar el paquete `dataset`, dependencias de validación y estructura de pruebas.

- [ ] T001 Crear `vision_pipeline/src/vision_pipeline/dataset/__init__.py` con el paquete vacío y la exportación pública de `DatasetConfig` y modelos de datos.
- [ ] T002 [P] Añadir `jsonschema>=4.0` a las dependencias `dev` de `vision_pipeline/pyproject.toml` para validar los contratos JSON en pruebas.
- [ ] T003 [P] Crear `vision_pipeline/tests/fixtures/dataset/` con un manifiesto léxico CSV mínimo, carpetas de prueba para `LSecFruits_subset` y un video sintético de 2 s generado en la propia prueba.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Entidades, configuración, filtros y parsers compartidos por todas las historias.

**⚠️ CRITICAL**: Ninguna historia puede implementarse hasta completar esta fase.

### Coordenadas 3D y landmarks compartidos

- [ ] T004 Extender `Landmark` en `vision_pipeline/src/vision_pipeline/landmarks/schema.py` con `presence: float | None = None` y `world: dict[str, float] | None = None`; mantener `x`, `y`, `z` con `z` obligatorio.
- [ ] T005 Extender `LandmarkRecord` en `vision_pipeline/src/vision_pipeline/records.py` con `presence: float | None` y `world` opcional, y actualizar `_landmark_records` en `vision_pipeline/src/vision_pipeline/pipeline.py` para copiarlos sin redondear a cero.
- [ ] T005A Implementar en `vision_pipeline/src/vision_pipeline/landmarks/mediapipe_source.py` la extracción de `pose_world_landmarks`, `left_hand_world_landmarks`, `right_hand_world_landmarks` y `presence` desde `HolisticLandmarkerResult`, poblando `world` y `presence` sin perder `x`, `y`, `z`; actualizar `_convert` y `detect`.
- [ ] T006 Corregir `FACE_LANDMARK_COUNT` a `468` en `vision_pipeline/src/vision_pipeline/models.py` y conservar nombres dinámicos `face_<i>` para holistic; no rellenar índices 468–477.
- [ ] T007 [P] Añadir pruebas de `presence`, `world` y 468 puntos de rostro en `vision_pipeline/tests/test_landmarks_3d.py`.

### Configuración y modelos del dataset

- [ ] T008 Crear `vision_pipeline/src/vision_pipeline/dataset/config.py` con `DatasetConfig` (Pydantic 2) y validaciones: `10 <= sampling.target_frames <= 15`, `min_gap_frames >= 0`, `strategies` no vacío y sin repetidos, `crop.output_size` positivos, `landmarks.model == "holistic"` y `filters[].name` no vacío.
- [ ] T009 Crear `vision_pipeline/src/vision_pipeline/dataset/models.py` con `ManifestEntry`, `FruitVideo`, `SampleRef`, `Keypoint3D`, `FrameKeypoints`, `VariantOutput`, `SampleMetadata` y `DatasetInventory`; aplicar las validaciones de `data-model.md` (por ejemplo `sample_id` léxico `vb_\d{6}`, `class_slug` en `[a-z0-9_-]`, `target_frames` entre 10 y 15, `status` con `ok|partial|failed`, y `origin` siempre `full_video`).
- [ ] T010 [P] Añadir pruebas de validación de `DatasetConfig` y de los modelos en `vision_pipeline/tests/test_dataset_models.py`, incluyendo rechazo de `target_frames` fuera de 10–15 y validación de etiquetas por carpeta.
- [ ] T011 Crear `vision_pipeline/config/dataset.json` con `dataset.root`, `manifest_glob`, `fruits_root`, `output_root`, `resume`, las cuatro estrategias, `target_frames: 15`, `min_gap_frames: 2`, `analysis_target_fps: 15`, `histogram_bins: 32`, `landmarks.model: "holistic"`, los filtros en orden `gaussian`, `saturation`, `grayscale`, `focus`, y `face.enabled: true`.

### Filtros de acondicionamiento compartidos

- [ ] T028 [P] Añadir pruebas de `saturation`, `grayscale` y `focus` en `vision_pipeline/tests/test_dataset_filters.py`: saturación modifica el canal S antes de la conversión a gris, `grayscale` devuelve 3 canales BGR con CLAHE, `focus` aumenta la varianza local sin cambiar dimensiones y la cadena conserva el orden `gaussian → saturation → grayscale → focus`.
- [ ] T029 Añadir una prueba de comparabilidad en `vision_pipeline/tests/test_dataset_filters.py` que procese dos resoluciones distintas y verifique `output_size` idéntico y el mismo tratamiento de color/contraste.
- [ ] T030 [P] Crear `vision_pipeline/src/vision_pipeline/filters/saturation.py` con `SaturationFilter` (`name = "saturation"`, parámetro `factor > 0`) registrado con `@register_filter`.
- [ ] T031 [P] Crear `vision_pipeline/src/vision_pipeline/filters/grayscale.py` con `GrayscaleFilter` (`name = "grayscale"`, `cv2.cvtColor` + CLAHE con `clip_limit`, salida BGR de 3 canales).
- [ ] T032 [P] Crear `vision_pipeline/src/vision_pipeline/filters/focus.py` con `FocusFilter` (`name = "focus"`, unsharp mask `frame + amount * (frame - blur)`, `amount > 0`).
- [ ] T033 Registrar los tres filtros en `vision_pipeline/src/vision_pipeline/filters/__init__.py` y asegurar que `create_filter` los encuentre por nombre.

### Manifiestos e inventario

- [ ] T012 Implementar `vision_pipeline/src/vision_pipeline/dataset/manifests.py`: leer el manifiesto léxico, normalizar `sample_id`, `subset`, `label` (solo `label_clean`; `label_raw` se conserva para trazabilidad), `split`, `status` y `video_sha256`; `label_clean` vacía => `unlabeled`.
- [ ] T013 [P] Añadir pruebas de manifiestos en `vision_pipeline/tests/test_dataset_manifests.py` con filas léxicas válidas, sin etiqueta y con estado no procesable.
- [ ] T014 Implementar en `vision_pipeline/src/vision_pipeline/dataset/manifests.py` la derivación de etiquetas para `LSecFruits_subset` a partir del nombre de carpeta (`class_slug` estable, manejo de acentos/mayúsculas, por ejemplo `CAÑA`) y la trazabilidad `label_source=folder`.
- [ ] T015 Añadir pruebas de normalización de carpeta en `vision_pipeline/tests/test_dataset_manifests.py` para nombres con acentos, guiones bajos y mayúsculas.
- [ ] T016 Implementar `vision_pipeline/src/vision_pipeline/dataset/discovery.py`: inventariar videos de `lexical_level` (manifiesto) y `fruits_subset` (carpetas), reportar `missing` con `reason` `not_found|unreadable|status_not_ok` y excluir cualquier ruta fuera de esos dos subconjuntos.
- [ ] T017 [P] Añadir pruebas de inventario en `vision_pipeline/tests/test_dataset_discovery.py` con videos léxicos, videos de fruits, ausentes y rutas fuera de alcance.

**Checkpoint**: Modelos, configuración y parsers listos; las historias pueden comenzar.

---

## Phase 3: User Story 1 - Obtener frames clave y esqueleto de una seña (Priority: P1) 🎯 MVP

**Goal**: Procesar videos de `lexical_level` y `LSecFruits_subset`, extraer 10–15 frames con landmarks 3D y organizar las cuatro variantes por clase.

**Independent Test**: Ejecutar el pipeline sobre un video sintético de una persona, verificar 10–15 frames por variante, grupos `pose`, `face`, `left_hand`, `right_hand` con `x`, `y`, `z`, carpetas separadas por variante y `processed.mp4` único por muestra.

### Tests for User Story 1

- [ ] T018 [P] [US1] Escribir pruebas de las cuatro estrategias en `vision_pipeline/tests/test_dataset_sampling.py`: `uniform` e `histogram` devuelven `min(target_frames, frames_validos)` (nunca menos de 10), `motion` y `quality` devuelven entre 10 y 15, orden temporal ascendente, sin duplicados, empates por índice, separación mínima en `motion` y rechazo `insufficient_frames` cuando el video no alcanza 10 frames válidos. Añadir la prueba de SC-012: el solapamiento entre variantes está permitido y no invalida ninguna variante; no se aplica umbral de similitud.
- [ ] T019 [P] [US1] Escribir pruebas del analizador en `vision_pipeline/tests/test_dataset_analyzer.py` con un doble de `MediaPipeLandmarker` que devuelva pose/rostro/manos, verificando que la detección recibe el frame filtrado, los scores de movimiento/calidad/histograma, la correspondencia frame↔timestamp y el cálculo de `group_coverage` con umbral de aceptación del 90% (SC-002).
- [ ] T020 [P] [US1] Escribir una prueba de integración del builder en `vision_pipeline/tests/test_dataset_builder.py` con video sintético, verificando las cuatro variantes, etiquetas léxicas y por carpeta de fruits, y reanudación sin `--force`.

### Implementation for User Story 1

- [ ] T021 [US1] Implementar `vision_pipeline/src/vision_pipeline/dataset/sampling.py` con los cuatro muestreadores deterministas (`uniform`, `motion`, `quality`, `histogram`), devolviendo índices ordenados y sin duplicados entre 10 y 15; usar `min(target_frames, frames_validos)` como objetivo efectivo en `uniform` e `histogram`; si el video no aporta 10 frames válidos, devolver `insufficient_frames` y no emitir variante; aplicar `min_gap_frames` en `motion` y selección greedy max-min en `histogram`.
- [ ] T022 [US1] Implementar `vision_pipeline/src/vision_pipeline/dataset/analyzer.py`: pasada única de análisis por video completo (sin retener frames; la extracción se hace en T023), aplicación de la cadena de filtros y detección holistic sobre el frame acondicionado, extracción de landmarks 3D y `world`/`presence`, cálculo de scores por frame, `frames_processed`, `keyframes_selected`, `elapsed_ms` y `group_coverage`, almacenamiento ligero y respeto de `analysis_target_fps`.
- [ ] T023 [US1] Implementar en `vision_pipeline/src/vision_pipeline/dataset/export.py` la escritura atómica de `frames/*.jpg`, `keypoints.json` y `metadata.json` por variante, y de `processed.mp4` una sola vez por muestra.
- [ ] T024 [US1] Implementar `vision_pipeline/src/vision_pipeline/dataset/builder.py` para orquestar videos de `lexical_level` y `fruits_subset` (una muestra por video completo), cuatro variantes, reanudación y `--force`.
- [ ] T025 [US1] Integrar `build-dataset` en `vision_pipeline/src/vision_pipeline/cli.py` con `--config`, `--dataset-root`, `--output-root`, `--subsets`, `--sample-id`, `--strategy`, `--max-videos`, `--limit-frames`, `--force`, `--dry-run` y `--ignore-audio`, devolviendo JSON con `counts` y rutas.
- [ ] T026 [US1] Integrar `run --debug-skeleton` en `vision_pipeline/src/vision_pipeline/cli.py` y crear `vision_pipeline/config/skeleton/holistic_lsec.json` con torso, brazos, manos y subconjunto de rostro; añadir `--ignore-audio` al modo de video único y asegurar que el video de inspección no se escriba en `dataset_out/`.
- [ ] T027 [US1] Añadir `validate-config` para `config/dataset.json` en `vision_pipeline/src/vision_pipeline/cli.py`, comprobando filtros registrados y su orden `gaussian → saturation → grayscale → focus`, `landmarks.model == "holistic"` y rango 10–15.

**Checkpoint**: US1 funcional y validable de forma independiente; genera el MVP del dataset.

---

## Phase 4: User Story 2 - Acondicionar visualmente los frames (Priority: P2)

**Goal**: Normalizar tamaño, saturación, contraste, escala de grises y enfoque para que los frames de distintos dispositivos sean comparables.

**Independent Test**: Procesar dos videos de la misma seña con distinta resolución e iluminación y verificar dimensiones idénticas, escala de grises, contraste equivalente y realce de persona/manos.

### Implementation for User Story 2

**Nota**: La implementación base y las pruebas de los filtros se movieron a Fase 2 (T028–T033), porque US1 necesita la cadena de filtros antes de la detección.

- [ ] T034 [US2] Verificar que `analyzer.py` aplica la cadena `gaussian → saturation → grayscale → focus` antes de MediaPipe y que `export.py` usa ese mismo frame filtrado para los frames y `processed.mp4`; corregir cualquier divergencia.
- [ ] T035 [US2] Verificar en `vision_pipeline/config/dataset.json` que la cadena de filtros y el tamaño de salida producen frames comparables.

**Checkpoint**: US1 y US2 funcionan juntas; los frames exportados son comparables entre dispositivos.

---

## Phase 5: User Story 3 - Recibir el paquete de datos listo para la interpretación (Priority: P3)

**Goal**: Emitir `keypoints.json`, `metadata.json`, `index.csv` y `summary.json` conformes a los contratos, autocontenidos y validables.

**Independent Test**: Tomar un paquete generado y validarlo con `inspect-dataset`; el consumidor debe leer versión, orden de frames, cantidad de puntos, origen del video completo y ruta del video procesado sin información faltante.

### Tests for User Story 3

- [ ] T036 [P] [US3] Añadir pruebas de contrato en `vision_pipeline/tests/test_dataset_contracts.py` que validen `keypoints.json` contra `contracts/keypoints.schema.json` y `metadata.json` contra `contracts/metadata.schema.json`, incluyendo el rechazo de una variante `ok` con 9 frames.
- [ ] T037 [US3] Añadir pruebas de contrato para `summary.json`/`index.csv` en `vision_pipeline/tests/test_dataset_contracts.py` usando `contracts/dataset-index.schema.json` y verificando `processed_video_path`.
- [ ] T038 [US3] Añadir una prueba de consumidor externo en `vision_pipeline/tests/test_dataset_contracts.py` que lea un paquete y compruebe `schema_version`, orden de `frame_index`, cantidad de frames 10–15 y `origin` `full_video`.

### Implementation for User Story 3

- [ ] T039 [US3] Completar en `vision_pipeline/src/vision_pipeline/dataset/export.py` la serialización desde los modelos Pydantic (`model_dump`) y validar contra los esquemas; incluir todos los campos de `keypoints.json` (`schema_version`, `sample_id`, `subset`, `class_label`, `variant`, `origin`, `frames[].frame_index`, `timestamp_ms`, `image`, `groups`, `scores`, `detection`) y todos los campos obligatorios y opcionales de `metadata.json` (`schema_version`, `sample_id`, `subset`, `class_label`, `class_slug`, `label_source`, `split`, `variant`, `origin`, `video`, `source`, `preprocess`, `sampling`, `artifacts`, `frames_written`, `metrics`, `created_at`, `status`, `error`).
- [ ] T040 [US3] Implementar la escritura de `index.csv` y `summary.json` en `vision_pipeline/src/vision_pipeline/dataset/export.py` con una fila por muestra-variante, rutas relativas, contadores `lexical_videos`, `fruits_videos`, `missing_videos`, `samples`, `variants_ok`, `variants_partial`, `variants_failed` y métricas agregadas `frames_processed`, `keyframes_selected`, `elapsed_ms` y `group_coverage` (promedio ponderado por frames evaluables).
- [ ] T041 [US3] Implementar `inspect-dataset` en `vision_pipeline/src/vision_pipeline/cli.py`: validar esquemas, existencia de imágenes y `processed.mp4`, `frame_index` monótono, `z` presente, 10–15 frames por variante completa y coherencia de `index.csv`.
- [ ] T042 [US3] Añadir `--json` a `inspect-dataset` y códigos de salida `0` válido, `1` hallazgos y `2` error de uso.

**Checkpoint**: El paquete es consumible por entrenamiento sin pasos manuales.

---

## Phase 6: User Story 4 - Manejar videos problemáticos sin bloquear el flujo (Priority: P4)

**Goal**: Rechazar videos inválidos con mensajes claros, reintentar fallas transitorias hasta tres veces y aislar fallos por video.

**Independent Test**: Procesar un archivo corrupto, un video sin persona y un fallo transitorio forzado; verificar mensajes claros, cero paquetes parciales y que el lote continúa.

### Tests for User Story 4

- [ ] T043 [P] [US4] Añadir pruebas en `vision_pipeline/tests/test_dataset_errors.py` para video corrupto, formato no soportado, video sin persona y fallo transitorio con recuperación en el tercer intento.
- [ ] T044 [US4] Añadir una prueba de aislamiento en `vision_pipeline/tests/test_dataset_errors.py` con un video fallido entre varios válidos, verificando `status = "failed"` y que los demás se exportan.

### Implementation for User Story 4

- [ ] T045 [US4] Implementar validación de entrada en `vision_pipeline/src/vision_pipeline/dataset/analyzer.py`: archivo legible, extensión soportada, fps/dimensiones válidas, orientación normalizada antes de detectar y apertura exclusiva del stream de video; `--ignore-audio` no debe abrir ni decodificar audio.
- [ ] T046 [US4] Implementar reintentos en `vision_pipeline/src/vision_pipeline/dataset/analyzer.py`: máximo tres intentos ante fallas transitorias de detección y error accionable al agotarlos.
- [ ] T047 [US4] Implementar el aislamiento de fallos en `vision_pipeline/src/vision_pipeline/dataset/builder.py`: registrar `status = "failed"` con motivo en `index.csv`, no emitir `keypoints.json` consumible y continuar con el siguiente video.
- [ ] T048 [US4] Marcar detección parcial en `vision_pipeline/src/vision_pipeline/dataset/export.py` (`detection` por grupo, `presence` ausente) sin omitir puntos en silencio; si hay varias personas, conservar la de mayor presencia y advertir la ambigüedad.
- [ ] T049 [US4] Reportar en `summary.json` los videos fallidos y sus motivos, y permitir reprocesarlos con `--force`.

**Checkpoint**: Todas las historias funcionan de forma independiente y el lote es tolerante a fallos.

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Documentación, validación final y rendimiento.

- [ ] T050 [P] Actualizar `vision_pipeline/README.md` con los comandos `build-dataset`, `inspect-dataset` y `run --debug-skeleton`, la estructura `dataset_out/` y el rango 10–15.
- [ ] T051 [P] Actualizar `specs/004-filtro-mediapipe/quickstart.md` solo si la implementación revela rutas o flags distintos; mantener los escenarios ejecutables.
- [ ] T052 Ejecutar `python -m pytest` en `vision_pipeline/` y corregir cualquier regresión de las pruebas existentes y nuevas.
- [ ] T053 Ejecutar el escenario 3 de `quickstart.md` sobre dos videos reales y verificar las cuatro variantes, `processed.mp4`, `inspect-dataset`, las métricas de sesión y la cobertura de grupos ≥ 90% (SC-002).
- [ ] T054 Medir el rendimiento con un video de hasta 10 s y verificar el objetivo de menos de 30 s por video en CPU de referencia (SC-005).
- [ ] T055 Revisar tipos, imports y estilo según `vision_pipeline/pyproject.toml` (`ruff`, línea 100) y eliminar código temporal de pruebas.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: sin dependencias.
- **Foundational (Phase 2)**: depende de Setup; bloquea las cuatro historias.
- **US1 (Phase 3)**: depende de Foundational; es el MVP y base de las demás.
- **US2 (Phase 4)**: depende de Foundational y de la exportación de US1.
- **US3 (Phase 5)**: depende de US1 y US2 para serializar el paquete final.
- **US4 (Phase 6)**: depende de Foundational; se integra mejor después de US1, pero sus pruebas pueden escribirse antes.
- **Polish (Phase 7)**: depende de las historias que se decidan entregar.

### User Story Dependencies

- **US1 (P1)**: independiente tras Foundational; entrega el MVP.
- **US2 (P2)**: puede implementarse en paralelo con US3 tras US1, pero requiere los frames exportados de US1.
- **US3 (P3)**: requiere US1; idealmente tras US2 para que el paquete final incluya el acondicionamiento.
- **US4 (P4)**: puede escribirse en paralelo desde Foundational; su integración final requiere US1.

### Within Each User Story

- Pruebas antes de la implementación.
- Modelos/configuración antes de servicios.
- Servicios antes de CLI e integración.
- Validar el checkpoint de la historia antes de avanzar.

### Parallel Opportunities

- T002 y T003 en Setup.
- T007, T010, T013 y T017 en Foundational (archivos de prueba distintos).
- T018, T019 y T020 en US1 (pruebas en archivos distintos).
- T028, T030, T031 y T032 en Foundational (pruebas y filtros en archivos distintos).
- T036 en US3 (prueba de contrato de keypoints/metadatos).
- T043 en US4 (prueba de errores).
- T050 y T051 en Polish.

---

## Parallel Example: User Story 1

```bash
# Lanzar las pruebas de US1 en paralelo:
Task: "Escribir pruebas de sampling en vision_pipeline/tests/test_dataset_sampling.py"
Task: "Escribir pruebas del analyzer en vision_pipeline/tests/test_dataset_analyzer.py"
Task: "Escribir prueba de integración del builder en vision_pipeline/tests/test_dataset_builder.py"
```

## Implementation Strategy

### MVP First (User Story 1)

1. Completar Phase 1 y Phase 2.
2. Completar Phase 3 (US1).
3. Validar con `--dry-run`, un video léxico y un video de fruits.
4. Si el MVP es suficiente, detenerse y evaluar calidad de variantes.

### Incremental Delivery

1. Setup + Foundational → base lista.
2. US1 → dataset 3D con cuatro variantes (MVP).
3. US2 → frames comparables y preprocesados.
4. US3 → contratos validados y consumo externo.
5. US4 → robustez de lote y reprocesamiento.

### Suggested MVP Scope

- **MVP**: Phases 1–3 (T001–T027, incluida T005A).
- **Entrega completa**: Phases 1–7 (T001–T055, incluida T005A).

## Notes

- Las tareas `[P]` solo deben ejecutarse en paralelo si tocan archivos distintos.
- No duplicar `processed.mp4` entre variantes: una sola vez por muestra (FR-037).
- `--debug-skeleton` es exclusivo del modo de video único y nunca escribe en `dataset_out/`.
- El modo de inspección no forma parte del dataset de entrenamiento.
