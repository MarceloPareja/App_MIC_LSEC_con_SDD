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

- [X] T001 Crear `vision_pipeline/src/vision_pipeline/dataset/__init__.py` con el paquete vacío y la exportación pública de `DatasetConfig` y modelos de datos.
- [X] T002 [P] Añadir `jsonschema>=4.0` a las dependencias `dev` de `vision_pipeline/pyproject.toml` para validar los contratos JSON en pruebas.
- [X] T003 [P] Crear `vision_pipeline/tests/fixtures/dataset/` con un manifiesto léxico CSV mínimo, carpetas de prueba para `LSecFruits_subset` y un video sintético de 2 s generado en la propia prueba.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Entidades, configuración, filtros y parsers compartidos por todas las historias.

**⚠️ CRITICAL**: Ninguna historia puede implementarse hasta completar esta fase.

### Coordenadas 3D y landmarks compartidos

- [X] T004 Extender `Landmark` en `vision_pipeline/src/vision_pipeline/landmarks/schema.py` con `presence: float | None = None` y `world: dict[str, float] | None = None`; mantener `x`, `y`, `z` con `z` obligatorio.
- [X] T005 Extender `LandmarkRecord` en `vision_pipeline/src/vision_pipeline/records.py` con `presence: float | None` y `world` opcional, y actualizar `_landmark_records` en `vision_pipeline/src/vision_pipeline/pipeline.py` para copiarlos sin redondear a cero.
- [X] T005A Implementar en `vision_pipeline/src/vision_pipeline/landmarks/mediapipe_source.py` la extracción de `pose_world_landmarks`, `left_hand_world_landmarks`, `right_hand_world_landmarks` y `presence` desde `HolisticLandmarkerResult`, poblando `world` y `presence` sin perder `x`, `y`, `z`; actualizar `_convert` y `detect`.
- [X] T006 Corregir `FACE_LANDMARK_COUNT` a `468` en `vision_pipeline/src/vision_pipeline/models.py` y conservar nombres dinámicos `face_<i>` para holistic; no rellenar índices 468–477.
- [X] T007 [P] Añadir pruebas de `presence`, `world` y 468 puntos de rostro en `vision_pipeline/tests/test_landmarks_3d.py`.

### Configuración y modelos del dataset

- [X] T008 Crear `vision_pipeline/src/vision_pipeline/dataset/config.py` con `DatasetConfig` (Pydantic 2) y validaciones: `10 <= sampling.target_frames <= 15`, `min_gap_frames >= 0`, `strategies` no vacío y sin repetidos, `crop.output_size` positivos, `landmarks.model == "holistic"` y `filters[].name` no vacío.
- [X] T009 Crear `vision_pipeline/src/vision_pipeline/dataset/models.py` con `ManifestEntry`, `FruitVideo`, `SampleRef`, `Keypoint3D`, `FrameKeypoints`, `VariantOutput`, `SampleMetadata` y `DatasetInventory`; aplicar las validaciones de `data-model.md` (por ejemplo `sample_id` léxico `vb_\d{6}`, `class_slug` en `[a-z0-9_-]`, `target_frames` entre 10 y 15, `status` con `ok|partial|failed`, y `origin` siempre `full_video`).
- [X] T010 [P] Añadir pruebas de validación de `DatasetConfig` y de los modelos en `vision_pipeline/tests/test_dataset_models.py`, incluyendo rechazo de `target_frames` fuera de 10–15 y validación de etiquetas por carpeta.
- [X] T011 Crear `vision_pipeline/config/dataset.json` con `dataset.root`, `manifest_glob`, `fruits_root`, `output_root`, `resume`, las cuatro estrategias, `target_frames: 15`, `min_gap_frames: 2`, `analysis_target_fps: 15`, `histogram_bins: 32`, `landmarks.model: "holistic"`, los filtros en orden `gaussian`, `saturation`, `grayscale`, `focus`, y `face.enabled: true`.

### Filtros de acondicionamiento compartidos

- [X] T028 [P] Añadir pruebas de `saturation`, `grayscale` y `focus` en `vision_pipeline/tests/test_dataset_filters.py`: saturación modifica el canal S antes de la conversión a gris, `grayscale` devuelve 3 canales BGR con CLAHE, `focus` aumenta la varianza local sin cambiar dimensiones y la cadena conserva el orden `gaussian → saturation → grayscale → focus`.
- [X] T029 Añadir una prueba de comparabilidad en `vision_pipeline/tests/test_dataset_filters.py` que procese dos resoluciones distintas y verifique `output_size` idéntico y el mismo tratamiento de color/contraste.
- [X] T030 [P] Crear `vision_pipeline/src/vision_pipeline/filters/saturation.py` con `SaturationFilter` (`name = "saturation"`, parámetro `factor > 0`) registrado con `@register_filter`.
- [X] T031 [P] Crear `vision_pipeline/src/vision_pipeline/filters/grayscale.py` con `GrayscaleFilter` (`name = "grayscale"`, `cv2.cvtColor` + CLAHE con `clip_limit`, salida BGR de 3 canales).
- [X] T032 [P] Crear `vision_pipeline/src/vision_pipeline/filters/focus.py` con `FocusFilter` (`name = "focus"`, unsharp mask `frame + amount * (frame - blur)`, `amount > 0`).
- [X] T033 Registrar los tres filtros en `vision_pipeline/src/vision_pipeline/filters/__init__.py` y asegurar que `create_filter` los encuentre por nombre.

### Manifiestos e inventario

- [X] T012 Implementar `vision_pipeline/src/vision_pipeline/dataset/manifests.py`: leer el manifiesto léxico, normalizar `sample_id`, `subset`, `label` (solo `label_clean`; `label_raw` se conserva para trazabilidad), `split`, `status` y `video_sha256`; `label_clean` vacía => `unlabeled`.
- [X] T013 [P] Añadir pruebas de manifiestos en `vision_pipeline/tests/test_dataset_manifests.py` con filas léxicas válidas, sin etiqueta y con estado no procesable.
- [X] T014 Implementar en `vision_pipeline/src/vision_pipeline/dataset/manifests.py` la derivación de etiquetas para `LSecFruits_subset` a partir del nombre de carpeta (`class_slug` estable, manejo de acentos/mayúsculas, por ejemplo `CAÑA`) y la trazabilidad `label_source=folder`.
- [X] T015 Añadir pruebas de normalización de carpeta en `vision_pipeline/tests/test_dataset_manifests.py` para nombres con acentos, guiones bajos y mayúsculas.
- [X] T016 Implementar `vision_pipeline/src/vision_pipeline/dataset/discovery.py`: inventariar videos de `lexical_level` (manifiesto) y `fruits_subset` (carpetas), reportar `missing` con `reason` `not_found|unreadable|status_not_ok` y excluir cualquier ruta fuera de esos dos subconjuntos.
- [X] T017 [P] Añadir pruebas de inventario en `vision_pipeline/tests/test_dataset_discovery.py` con videos léxicos, videos de fruits, ausentes y rutas fuera de alcance.

**Checkpoint**: Modelos, configuración y parsers listos; las historias pueden comenzar.

---

## Phase 3: User Story 1 - Obtener frames clave y esqueleto de una seña (Priority: P1) 🎯 MVP

**Goal**: Procesar videos de `lexical_level` y `LSecFruits_subset`, extraer 10–15 frames con landmarks 3D y organizar las cuatro variantes por clase.

**Independent Test**: Ejecutar el pipeline sobre un video sintético de una persona, verificar 10–15 frames por variante, grupos `pose`, `face`, `left_hand`, `right_hand` con `x`, `y`, `z`, carpetas separadas por variante y `processed.mp4` único por muestra.

### Tests for User Story 1

- [X] T018 [P] [US1] Escribir pruebas de las cuatro estrategias en `vision_pipeline/tests/test_dataset_sampling.py`: `uniform` e `histogram` devuelven `min(target_frames, frames_validos)` (nunca menos de 10), `motion` y `quality` devuelven entre 10 y 15, orden temporal ascendente, sin duplicados, empates por índice, separación mínima en `motion` y rechazo `insufficient_frames` cuando el video no alcanza 10 frames válidos. Añadir la prueba de SC-012: el solapamiento entre variantes está permitido y no invalida ninguna variante; no se aplica umbral de similitud.
- [X] T019 [P] [US1] Escribir pruebas del analizador en `vision_pipeline/tests/test_dataset_analyzer.py` con un doble de `MediaPipeLandmarker` que devuelva pose/rostro/manos, verificando que la detección recibe el frame filtrado, los scores de movimiento/calidad/histograma, la correspondencia frame↔timestamp y el cálculo de `group_coverage` con umbral de aceptación del 90% (SC-002).
- [X] T020 [P] [US1] Escribir una prueba de integración del builder en `vision_pipeline/tests/test_dataset_builder.py` con video sintético, verificando las cuatro variantes, etiquetas léxicas y por carpeta de fruits, y reanudación sin `--force`.

### Implementation for User Story 1

- [X] T021 [US1] Implementar `vision_pipeline/src/vision_pipeline/dataset/sampling.py` con los cuatro muestreadores deterministas (`uniform`, `motion`, `quality`, `histogram`), devolviendo índices ordenados y sin duplicados entre 10 y 15; usar `min(target_frames, frames_validos)` como objetivo efectivo en `uniform` e `histogram`; si el video no aporta 10 frames válidos, devolver `insufficient_frames` y no emitir variante; aplicar `min_gap_frames` en `motion` y selección greedy max-min en `histogram`.
- [X] T022 [US1] Implementar `vision_pipeline/src/vision_pipeline/dataset/analyzer.py`: pasada única de análisis por video completo (sin retener frames; la extracción se hace en T023), aplicación de la cadena de filtros y detección holistic sobre el frame acondicionado, extracción de landmarks 3D y `world`/`presence`, cálculo de scores por frame, `frames_processed`, `keyframes_selected`, `elapsed_ms` y `group_coverage`, almacenamiento ligero y respeto de `analysis_target_fps`.
- [X] T023 [US1] Implementar en `vision_pipeline/src/vision_pipeline/dataset/export.py` la escritura atómica de `frames/*.jpg`, `keypoints.json` y `metadata.json` por variante, y de `processed.mp4` una sola vez por muestra.
- [X] T024 [US1] Implementar `vision_pipeline/src/vision_pipeline/dataset/builder.py` para orquestar videos de `lexical_level` y `fruits_subset` (una muestra por video completo), cuatro variantes, reanudación y `--force`.
- [X] T025 [US1] Integrar `build-dataset` en `vision_pipeline/src/vision_pipeline/cli.py` con `--config`, `--dataset-root`, `--output-root`, `--subsets`, `--sample-id`, `--strategy`, `--max-videos`, `--limit-frames`, `--force`, `--dry-run` y `--ignore-audio`, devolviendo JSON con `counts` y rutas.
- [X] T026 [US1] Integrar `run --debug-skeleton` en `vision_pipeline/src/vision_pipeline/cli.py` y crear `vision_pipeline/config/skeleton/holistic_lsec.json` con torso, brazos, manos y subconjunto de rostro; añadir `--ignore-audio` al modo de video único y asegurar que el video de inspección no se escriba en `dataset_out/`.
- [X] T027 [US1] Añadir `validate-config` para `config/dataset.json` en `vision_pipeline/src/vision_pipeline/cli.py`, comprobando filtros registrados y su orden `gaussian → saturation → grayscale → focus`, `landmarks.model == "holistic"` y rango 10–15.

**Checkpoint**: US1 funcional y validable de forma independiente; genera el MVP del dataset.

---

## Phase 4: User Story 2 - Acondicionar visualmente los frames (Priority: P2)

**Goal**: Normalizar tamaño, saturación, contraste, escala de grises y enfoque para que los frames de distintos dispositivos sean comparables.

**Independent Test**: Procesar dos videos de la misma seña con distinta resolución e iluminación y verificar dimensiones idénticas, escala de grises, contraste equivalente y realce de persona/manos.

### Implementation for User Story 2

**Nota**: La implementación base y las pruebas de los filtros se movieron a Fase 2 (T028–T033), porque US1 necesita la cadena de filtros antes de la detección.

- [X] T034 [US2] Verificar que `analyzer.py` aplica la cadena `gaussian → saturation → grayscale → focus` antes de MediaPipe y que `export.py` usa ese mismo frame filtrado para los frames y `processed.mp4`; corregir cualquier divergencia.
- [X] T035 [US2] Verificar en `vision_pipeline/config/dataset.json` que la cadena de filtros y el tamaño de salida producen frames comparables.

**Checkpoint**: US1 y US2 funcionan juntas; los frames exportados son comparables entre dispositivos.

---

## Phase 5: User Story 3 - Recibir el paquete de datos listo para la interpretación (Priority: P3)

**Goal**: Emitir `keypoints.json`, `metadata.json`, `index.csv` y `summary.json` conformes a los contratos, autocontenidos y validables.

**Independent Test**: Tomar un paquete generado y validarlo con `inspect-dataset`; el consumidor debe leer versión, orden de frames, cantidad de puntos, origen del video completo y ruta del video procesado sin información faltante.

### Tests for User Story 3

- [X] T036 [P] [US3] Añadir pruebas de contrato en `vision_pipeline/tests/test_dataset_contracts.py` que validen `keypoints.json` contra `contracts/keypoints.schema.json` y `metadata.json` contra `contracts/metadata.schema.json`, incluyendo el rechazo de una variante `ok` con 9 frames.
- [X] T037 [US3] Añadir pruebas de contrato para `summary.json`/`index.csv` en `vision_pipeline/tests/test_dataset_contracts.py` usando `contracts/dataset-index.schema.json` y verificando `processed_video_path`.
- [X] T038 [US3] Añadir una prueba de consumidor externo en `vision_pipeline/tests/test_dataset_contracts.py` que lea un paquete y compruebe `schema_version`, orden de `frame_index`, cantidad de frames 10–15 y `origin` `full_video`.

### Implementation for User Story 3

- [X] T039 [US3] Completar en `vision_pipeline/src/vision_pipeline/dataset/export.py` la serialización desde los modelos Pydantic (`model_dump`) y validar contra los esquemas; incluir todos los campos de `keypoints.json` (`schema_version`, `sample_id`, `subset`, `class_label`, `variant`, `origin`, `frames[].frame_index`, `timestamp_ms`, `image`, `groups`, `scores`, `detection`) y todos los campos obligatorios y opcionales de `metadata.json` (`schema_version`, `sample_id`, `subset`, `class_label`, `class_slug`, `label_source`, `split`, `variant`, `origin`, `video`, `source`, `preprocess`, `sampling`, `artifacts`, `frames_written`, `metrics`, `created_at`, `status`, `error`).
- [X] T040 [US3] Implementar la escritura de `index.csv` y `summary.json` en `vision_pipeline/src/vision_pipeline/dataset/export.py` con una fila por muestra-variante, rutas relativas, contadores `lexical_videos`, `fruits_videos`, `missing_videos`, `samples`, `variants_ok`, `variants_partial`, `variants_failed` y métricas agregadas `frames_processed`, `keyframes_selected`, `elapsed_ms` y `group_coverage` (promedio ponderado por frames evaluables).
- [X] T041 [US3] Implementar `inspect-dataset` en `vision_pipeline/src/vision_pipeline/cli.py`: validar esquemas, existencia de imágenes y `processed.mp4`, `frame_index` monótono, `z` presente, 10–15 frames por variante completa y coherencia de `index.csv`.
- [X] T042 [US3] Añadir `--json` a `inspect-dataset` y códigos de salida `0` válido, `1` hallazgos y `2` error de uso.

**Checkpoint**: El paquete es consumible por entrenamiento sin pasos manuales.

---

## Phase 6: User Story 4 - Manejar videos problemáticos sin bloquear el flujo (Priority: P4)

**Goal**: Rechazar videos inválidos con mensajes claros, reintentar fallas transitorias hasta tres veces y aislar fallos por video.

**Independent Test**: Procesar un archivo corrupto, un video sin persona y un fallo transitorio forzado; verificar mensajes claros, cero paquetes parciales y que el lote continúa.

### Tests for User Story 4

- [X] T043 [P] [US4] Añadir pruebas en `vision_pipeline/tests/test_dataset_errors.py` para video corrupto, formato no soportado, video sin persona y fallo transitorio con recuperación en el tercer intento.
- [X] T044 [US4] Añadir una prueba de aislamiento en `vision_pipeline/tests/test_dataset_errors.py` con un video fallido entre varios válidos, verificando `status = "failed"` y que los demás se exportan.

### Implementation for User Story 4

- [X] T045 [US4] Implementar validación de entrada en `vision_pipeline/src/vision_pipeline/dataset/analyzer.py`: archivo legible, extensión soportada, fps/dimensiones válidas, orientación normalizada antes de detectar y apertura exclusiva del stream de video; `--ignore-audio` no debe abrir ni decodificar audio.
- [X] T046 [US4] Implementar reintentos en `vision_pipeline/src/vision_pipeline/dataset/analyzer.py`: máximo tres intentos ante fallas transitorias de detección y error accionable al agotarlos.
- [X] T047 [US4] Implementar el aislamiento de fallos en `vision_pipeline/src/vision_pipeline/dataset/builder.py`: registrar `status = "failed"` con motivo en `index.csv`, no emitir `keypoints.json` consumible y continuar con el siguiente video.
- [X] T048 [US4] Marcar detección parcial en `vision_pipeline/src/vision_pipeline/dataset/export.py` (`detection` por grupo, `presence` ausente) sin omitir puntos en silencio; si hay varias personas, conservar la de mayor presencia y advertir la ambigüedad.
- [X] T049 [US4] Reportar en `summary.json` los videos fallidos y sus motivos, y permitir reprocesarlos con `--force`.

**Checkpoint**: Todas las historias funcionan de forma independiente y el lote es tolerante a fallos.

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Documentación, validación final y rendimiento.

- [X] T050 [P] Actualizar `vision_pipeline/README.md` con los comandos `build-dataset`, `inspect-dataset` y `run --debug-skeleton`, la estructura `dataset_out/` y el rango 10–15.
- [X] T051 [P] Actualizar `specs/004-filtro-mediapipe/quickstart.md` solo si la implementación revela rutas o flags distintos; mantener los escenarios ejecutables.
- [X] T052 Ejecutar `python -m pytest` en `vision_pipeline/` y corregir cualquier regresión de las pruebas existentes y nuevas.
- [X] T053 Ejecutar el escenario 3 de `quickstart.md` sobre dos videos reales y verificar las cuatro variantes, `processed.mp4`, `inspect-dataset`, las métricas de sesión y la cobertura de grupos ≥ 90% (SC-002).
- [X] T054 Medir el rendimiento con un video de hasta 10 s y verificar el objetivo de menos de 30 s por video en CPU de referencia (SC-005).
- [X] T055 Revisar tipos, imports y estilo según `vision_pipeline/pyproject.toml` (`ruff`, línea 100) y eliminar código temporal de pruebas.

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

---

## Phase 8: Convergence

- [X] T056 No escribir `metadata.json`, `keypoints.json` ni `processed.mp4` cuando una muestra quede `failed` por `insufficient_frames` o `no_person_detected`; registrar únicamente la fila `failed` en `index.csv` con su motivo (FR-002, US4/AC1-AC2, SC-006) (contradicts)
- [X] T057 Aplicar una máscara de persona en el acondicionamiento del analizador del dataset para que el filtro gaussiano difumine el fondo y el enfoque resalte persona/manos, manteniendo la detección sobre el frame acondicionado (FR-008, FR-036, US2/AC2) (partial)
- [X] T058 Respetar `sampling.analysis_target_fps` en `dataset/analyzer.py` mediante submuestreo determinista de frames y registrar el fps efectivo de análisis (plan:T022) (partial)
- [X] T059 Aplicar `LandmarkSmoother` con `landmarks.smoothing` en el analizador del dataset antes de serializar los keypoints de cada frame (plan: reutilizar `landmarks/smoothing.py`) (partial)
- [X] T060 Detectar múltiples personas por frame, conservar la de mayor presencia y emitir una advertencia de ambigüedad en los metadatos/métricas de la muestra (caso límite "más de una persona", T048) (partial)
- [X] T061 Normalizar la orientación del video (rotación/espejado declarados) antes del análisis en `dataset/analyzer.py` y `dataset/builder.py` (caso límite rotación/espejado, T045) (partial)
- [X] T062 Completar `inspect-dataset` para verificar la existencia de `processed.mp4`, el rango de 10–15 frames en variantes `ok` y la coherencia entre `index.csv` y los paquetes presentes (T041, SC-004) (partial)
- [X] T063 Alinear `group_coverage` con SC-002 usando frames con los grupos requeridos presentes sobre frames evaluables, reportar el umbral del 90% y distinguir cobertura de torso/brazos frente a manos (SC-002, FR-015) (partial)
- [X] T064 Reportar explícitamente como `unlabeled` las muestras léxicas sin `label_clean` válida y excluirlas del conjunto etiquetado (FR-021, SC-010) (partial)
- [X] T065 Añadir a `summary.json` los conteos de muestras procesadas y fallidas por subconjunto (`lexical_level` y `fruits_subset`) además del inventario (FR-032) (partial)
- [X] T066 Registrar en `source.manifest_path` la ruta del archivo de manifiesto léxico que aportó la etiqueta, no la carpeta del paquete (FR-020, data-model `source.manifest_path`) (partial)

## Phase 9: Convergence

- [X] T067 Medir la cobertura real de torso/brazos/manos sobre una muestra de videos y ajustar la detección (modelo, confianza y máscara) para alcanzar ≥90% en frames con persona completa; si el modelo no lo permite, documentar la excepción y el criterio de calidad asumido (SC-002, T053) (partial)
- [X] T068 Añadir un benchmark reproducible con un video de 10 s y verificar el objetivo de menos de 30 s por video en CPU de referencia, dejando evidencia en `quickstart.md` (SC-005, T054) (missing)
- [X] T069 Sustituir la máscara elíptica fija por una máscara adaptativa a la persona (pose bbox o segmentación) reutilizada de forma determinista en análisis y exportación; probar con un sujeto descentrado (FR-008, US2/AC2) (partial)
- [X] T070 Normalizar el espejado horizontal declarado además de la rotación y añadir pruebas de orientación para análisis y exportación (caso límite rotación/espejado, T061) (partial)
- [X] T071 Evitar `by_subset: null` en `summary.json` cuando no hay muestras; incluir ambos subconjuntos con ceros y añadir una prueba de contrato para ejecución vacía (SC-004, T065) (contradicts)
- [X] T072 Registrar el fps efectivo y el estride de análisis en `sampling.params` y en los metadatos de la muestra, con su prueba correspondiente (T058, FR-025) (partial)
- [X] T073 Incluir en `summary.json` el desglose de muestras no procesables y no etiquetadas por subconjunto y motivo, no solo los conteos globales (FR-021, FR-032) (partial)
- [X] T074 Verificar o seleccionar la persona de mayor presencia (pose/visibilidad) en lugar de solo advertir ambigüedad con conteo de rostros, registrando la decisión en los metadatos (T060, caso límite multi-persona) (partial)

## Phase 10: Convergence

- [X] T075 Eliminar el paquete completo de la muestra (`processed.mp4`, `frames/`, `keypoints.json` y `metadata.json`) cuando quede `failed`, incluso si el análisis lanza una excepción o no hay variantes consumibles, para que una reejecución con `--force` no deje artefactos obsoletos; añadir prueba de muestra previamente exitosa que pasa a fallar (FR-002, FR-013, SC-006, US4/AC1-AC2, T056) (contradicts)
- [X] T076 Validar la extensión del video contra `dataset.video_extensions` en el inventario léxico y en el analizador, reportar un motivo accionable (`unsupported_format`) y no generar paquete; añadir pruebas para extensiones no soportadas (FR-001, FR-013, US4/AC1, T045) (partial)
- [X] T077 Considerar completa una muestra reanudada solo si existen y son válidos `metadata.json`, `keypoints.json`, las imágenes de los frames y `processed.mp4`; reprocesar automáticamente si falta cualquier artefacto y añadir prueba de paquete incompleto (FR-016, SC-017, T020, T024) (partial)
- [X] T078 Agregar a `summary.json` por subconjunto un desglose `failure_reasons` de las muestras fallidas además de los `missing_reasons`, incluyendo `no_person_detected`, `insufficient_frames` y errores de análisis, para que FR-032/T049/T073 no dependan de inspeccionar `index.csv` (FR-032, T049, T073) (partial)
- [X] T079 Añadir pruebas de integración para un fallo transitorio de detección recuperado en el tercer intento y para un video sin persona, verificando el número máximo de intentos, el mensaje accionable y la ausencia de paquete (SC-006, SC-007, US4/AC2-AC3, T043) (missing)
- [X] T080 Verificar o seleccionar explícitamente la persona dominante por presencia/visibilidad y registrar la decisión con evidencia; si Holistic solo expone una persona, documentar la limitación y no afirmar una selección no realizada (caso límite más de una persona, T060, T074) (partial)
- [X] T081 Hacer obligatoria la validación de `summary.json` en `inspect-dataset` y detectar `processed.mp4` huérfanos o restos de paquetes fallidos, además de la coherencia ya validada de `index.csv` (T041, T062, SC-004, SC-017) (partial)
- [X] T082 Registrar y validar el umbral de cobertura del 90% como dato explícito en métricas/metadatos o en `summary.json`, incluir la cobertura por grupo (pose/torso-brazos frente a manos) y usarlo en `inspect-dataset`, manteniendo documentada la excepción de SC-002 (SC-002, FR-015, T063) (partial)

## Phase 11: Convergence

- [X] T083 Optimizar el análisis para cumplir SC-005: procesar un video de hasta 10 s en menos de 30 s manteniendo la resolución de detección y la calidad de manos, y añadir un benchmark ejecutable que falle si se supera el umbral con evidencia reproducible en `quickstart.md` (SC-005, T054, T068) (partial)
- [X] T084 Corregir la reanudación y las ejecuciones parciales para reconstruir o fusionar `index.csv` y `summary.json` con los paquetes válidos ya presentes, incluyendo las muestras omitidas en `samples_processed` y en los conteos de variantes; añadir una prueba de segunda ejecución que preserve los conteos (FR-016, FR-032, SC-004, SC-017, T077) (contradicts)
- [X] T085 Declarar en `metadata.sampling.params` los criterios de selección aplicados por cada estrategia (`uniform`, `motion`, `quality`, `histogram`) y validarlos en `inspect-dataset` (FR-025) (partial)
- [X] T086 Marcar explícitamente como no disponibles los keypoints fuera del encuadre, mediante `presence`, `visibility` o el estado de detección, en lugar de recortar silenciosamente `x`/`y` a `[0,1]`; añadir la prueba correspondiente (Edge Cases: persona parcialmente fuera del encuadre) (partial)

## Phase 12: Convergence

- [X] T087 Validar y descartar en la fusión de reanudación las filas preservadas de `index.csv` cuyos paquetes o artefactos ya no existen, recalculando sus métricas en `summary.json`; añadir una prueba con paquete eliminado (T084, SC-004, SC-017) (partial)
- [X] T088 Validar que `processed.mp4` sea decodificable y tenga duración y frames positivos tanto en `_is_complete` como en `inspect-dataset`, no solo tamaño mayor que cero; añadir una prueba con video truncado (T077, T081, SC-017) (partial)
- [X] T089 Escribir `index.csv` de forma atómica mediante archivo temporal y reemplazo para que una interrupción no deje el índice truncado; añadir la prueba correspondiente (T084, SC-004) (partial)
- [X] T090 Actualizar `data-model.md` con `Keypoint3D.out_of_frame`, los motivos `unlabeled` y `unsupported_format`, las métricas de cobertura y umbral, y los parámetros `criteria`, `analysis_max_frames` y `dominant_person` (T082, T085, T086) (partial)

## Phase 13: Convergence

- [X] T091 Al descartar filas preservadas inválidas en una reanudación parcial, eliminar el paquete incompleto de esa muestra o registrarlo como `failed` sin artefactos, para que no queden `metadata.json`, `keypoints.json` o `frames/` huérfanos que hagan fallar `inspect-dataset`; añadir una prueba con un artefacto corrupto de una muestra no reprocesada (T087, T081, SC-004, SC-017) (partial)
