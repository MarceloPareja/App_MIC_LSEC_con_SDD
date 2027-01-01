# Tasks: Encuadre Anatómico Adaptativo y Análisis en 480×480

**Input**: Documentos de diseño en `specs/015-encuadre-adaptativo/` (`spec.md`, `plan.md`, `research.md`, `data-model.md`, `contracts/framing-compatibility.md`, `quickstart.md`)  
**Prerequisites**: `plan.md` (completo), `spec.md` (con aclaraciones `2026-12-31`), `research.md`, `data-model.md`, `contracts/framing-compatibility.md`  
**Tests**: Incluidos de forma obligatoria antes de cada implementación (Principio III de la Constitución y `FR-014`).

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Puede ejecutarse en paralelo (archivos distintos, sin dependencia de tareas incompletas)
- **[Story]**: Historia de usuario a la que pertenece (`[US1]`, `[US2]`, `[US3]`, `[US4]`)
- Todas las rutas son relativas a la raíz del repositorio (`vision_pipeline/...`).

---

## Phase 1: Setup (Preparación y Línea Base)

**Purpose**: Verificar entorno de pruebas, compilación inicial y configuración vigente antes de modificar código.

- [X] T001 Verificar compilación estática y línea base de pruebas existentes de geometría, acondicionamiento y contratos ejecutando `python -m compileall -q src tests` y `pytest tests/test_geometry.py tests/test_dataset_conditioning.py tests/test_dataset_analyzer.py tests/test_dataset_contracts.py tests/test_config.py` en `vision_pipeline/`

---

## Phase 2: Foundational (Prerrequisitos Bloqueantes)

**Purpose**: Configuración retrocompatible (`vertical_pad_max_px`, `analysis_size = [480, 480]`) y extracción base de `ReferenciaAnatomicaTrenSuperior` compartida por todas las historias de usuario.

**⚠️ CRITICAL**: Ninguna historia de usuario debe iniciar su implementación antes de completar esta fase.

- [X] T002 Agregar pruebas de validación (deben fallar antes de T003/T004) para el parámetro opcional `crop.vertical_pad_max_px` (defecto `30`, `>= 0`) y la configuración vigente (`crop.output_size == [640, 640]`, `landmarks.analysis_size == [480, 480]`) en `vision_pipeline/tests/test_config.py`
- [X] T003 [P] Agregar el campo opcional `vertical_pad_max_px: int = 30` (validando `>= 0`) en `CropConfig` en `vision_pipeline/src/vision_pipeline/config.py`
- [X] T004 [P] Actualizar `landmarks.analysis_size` de `[256, 256]` a `[480, 480]` manteniendo `crop.output_size` en `[640, 640]` en `vision_pipeline/config/dataset.json`
- [X] T005 Definir la estructura `ReferenciaAnatomicaTrenSuperior` y la función de extracción desde landmarks de `pose` y manos opcionales (requisito mínimo: `left_shoulder` y `right_shoulder` con `0 <= x, y <= 1`, `visibility >= confianza_minima`, `not out_of_frame` y `ancho_hombros > 1.0 px`; estimación proporcional de cabeza, cadera y alcance horizontal cuando falten) en `vision_pipeline/src/vision_pipeline/geometry.py`

**Checkpoint**: Configuración validada y extractor anatómico base listo; pueden avanzar las historias de usuario.

---

## Phase 3: User Story 1 - Encuadre anatómico en videos horizontales de medio cuerpo (Priority: P1) 🎯 MVP

**Goal**: Activar `adaptive_signer` en videos horizontales (`16:9`) de medio cuerpo y señas unimanuales usando cabeza, cadera (detectada o estimada) y alcance de brazo, aplicando desplazamiento primero y relleno vertical simétrico en un solo eje sin recortar cabeza ni manos.

**Independent Test**: Ejecutar `pytest tests/test_geometry.py` comprobando que un video `16:9` de medio cuerpo (sin piernas/pies, con una sola mano o sin cadera visible) activa `calcular_ventana_adaptable`, desplaza la ventana dentro de los bordes antes de rellenar, aplica relleno simétrico únicamente en eje vertical cuando `lado > H` (sin tope de 30 px) y conserva cabeza y manos dentro del encuadre.

### Tests for User Story 1 ⚠️

> **NOTE: Escribir estas pruebas PRIMERO y verificar que FALLAN antes de implementar.**

- [X] T006 [P] [US1] Actualizar y añadir pruebas unitarias en `vision_pipeline/tests/test_geometry.py` para `16:9` medio cuerpo (sin cadera ni piernas), señas unimanuales, ausencia de ambos hombros (retorna `None`), signante descentrado lateralmente y desplazamiento vertical antes de aplicar relleno vertical simétrico sin tope de 30 px

### Implementation for User Story 1

- [X] T007 [US1] Implementar el cálculo de ventana cuadrada anatómica para videos horizontales (`ancho >= alto`) en `calcular_ventana_adaptable` (desplazamiento dentro de `[0, W] × [0, H]` primero, recorte acotado con `h = H` cuando `H < lado <= W` para generar relleno simétrico exclusivamente vertical sin tope de 30 px, y regla de mayor lado disponible `(0, 0, W, H)` cuando `lado > W`) en `vision_pipeline/src/vision_pipeline/geometry.py`
- [X] T008 [US1] Actualizar `ventana_contiene_landmarks` para validar contención sobre los puntos críticos visibles del tren superior (cabeza, hombros y manos/muñecas visibles) sin exigir piernas ni ambas manos simultáneamente en `vision_pipeline/src/vision_pipeline/geometry.py`

**Checkpoint**: User Story 1 es completamente funcional y verificable de forma independiente (`pytest tests/test_geometry.py`).

---

## Phase 4: User Story 2 - Encuadre adaptativo acotado en videos verticales móviles (Priority: P2)

**Goal**: Garantizar encuadre anatómico consistente en videos verticales (`9:16`) con desplazamiento vertical previo, tope máximo de 30 px de relleno vertical (15 px arriba / 15 px abajo), omisión de márgenes y uso del mayor lado disponible en planos cerrados, asegurando relleno exclusivo en una sola dimensión y ≤ 43.8 %.

**Independent Test**: Ejecutar `pytest tests/test_geometry.py` sobre casos sintéticos `9:16` (`720×1280`) de plano abierto (recorta exceso superior/inferior con relleno horizontal < 43.8 %), desbordamiento vertical desplazable, exceso vertical > 30 px y plano cerrado donde `lado > W` y `lado > H`, verificando `pad_x == 0 or pad_y == 0` y porcentaje de relleno ≤ 43.8 %.

### Tests for User Story 2 ⚠️

> **NOTE: Escribir estas pruebas PRIMERO y verificar que FALLAN antes de implementar.**

- [X] T009 [P] [US2] Agregar pruebas unitarias de videos verticales (`9:16`) en `vision_pipeline/tests/test_geometry.py` cubriendo: recorte de espacio vertical sobrante con relleno horizontal ≤ 43.8 %, desplazamiento vertical dentro de `[0, H]` antes de rellenar, caso de ampliación vertical + horizontal simultánea (`lado > H > W`) que descarta la ampliación vertical y ocupa toda la altura `H` para formar el cuadrado (`crop = (0, 0, W, H)`, `pad = [pad_x, 0]`, ≤ 43.8 %) e invariante estricto `pad_x == 0 or pad_y == 0`

### Implementation for User Story 2

- [X] T010 [US2] Implementar la rama de videos verticales (`alto > ancho`) en `calcular_ventana_adaptable` con parámetro `max_relleno_vertical_px: int = 30`: desplazamiento vertical dentro de `[0, H]` cuando `W < lado <= H`, y cuando se requiera ampliación vertical y horizontal simultánea (`lado > H > W`), descartar la ampliación vertical y ocupar toda la altura disponible `H` para formar el cuadrado (`crop = (0, 0, W, H)` con relleno exclusivamente horizontal `pad = [pad_x, 0]`), preservando siempre `pad_x == 0 or pad_y == 0` en `vision_pipeline/src/vision_pipeline/geometry.py`

**Checkpoint**: User Stories 1 y 2 funcionan y se validan de forma independiente para `16:9` y `9:16`.

---

## Phase 5: User Story 3 - Estabilidad temporal desde el primer cuadro y normalización coherente de puntos clave (Priority: P3)

**Goal**: Inicializar el suavizado EMA directamente desde el cuadro 0 (o primer cuadro válido `k > 0`) sin salto brusco de escala, sostener el último encuadre válido ante fallos intermedios, aplicar filtros sobre el cuadro RGB ya encuadrado a `640×640` y extraer puntos clave a `480×480` normalizados al nuevo encuadre.

**Independent Test**: Ejecutar `pytest tests/test_dataset_conditioning.py tests/test_dataset_analyzer.py` comprobando que `transforms[0].mode == "adaptive_signer"` cuando el cuadro 0 tiene persona detectable, que en cuadro `k > 0` tras respaldo inicial el EMA se inicializa directamente sin interpolar desde cuadro completo, que un cuadro intermedio sin hombros sostiene la última ventana válida, y que los keypoints extraídos a `480×480` coinciden espacialmente con el lienzo encuadrado y filtrado.

### Tests for User Story 3 ⚠️

> **NOTE: Escribir estas pruebas PRIMERO y verificar que FALLAN antes de implementar.**

- [X] T011 [P] [US3] Actualizar y agregar pruebas en `vision_pipeline/tests/test_dataset_conditioning.py` para inicialización directa de EMA en cuadro 0 (`ema_inicializado == True`), degradación a `full_frame_fallback` si el cuadro 0 no tiene detección e inicialización directa en primer cuadro válido `k > 0`, retención del último encuadre válido en fallo intermedio, paso de `vertical_pad_max_px` y ausencia de relleno bidimensional (`pad[0] == 0 or pad[1] == 0`)
- [X] T012 [P] [US3] Agregar pruebas de integración con detector simulado en `vision_pipeline/tests/test_dataset_analyzer.py` verificando: detección semilla única en cuadro 0 (o hasta primer cuadro válido `k`), aplicación de encuadre RGB -> filtros -> redimensionado a `480×480` -> extracción de keypoints, `transforms[0]["mode"] == "adaptive_signer"` y alineación normalizada de coordenadas en `[0, 1]`

### Implementation for User Story 3

- [X] T013 [US3] Actualizar `AcondicionadorGeometria` en `vision_pipeline/src/vision_pipeline/dataset/conditioning.py` para gestionar `ema_inicializado: bool`, `encuadrar_semilla(frame)`, `set_landmarks(..., referencia_transform=None)`, inicialización directa de EMA en el primer cuadro válido (`0` o `k > 0`), retención de la última transformación suavizada válida cuando falten referencias en un cuadro intermedio y propagación de `crop_config.vertical_pad_max_px`
- [X] T014 [US3] Actualizar `VideoAnalyzer._analyze_once` en `vision_pipeline/src/vision_pipeline/dataset/analyzer.py` para ejecutar la detección semilla sobre `conditioner.encuadrar_semilla(frame)` (redimensionada a `analysis_size`) mientras `conditioner.adaptativo and not conditioner.ema_inicializado`, registrar los landmarks semilla con `full_frame_transform` antes de `conditioner.apply(frame, index, timestamp_ms)` y mantener el orden encuadre RGB -> filtros -> análisis en `480×480` -> `LandmarkSmoother`

**Checkpoint**: El pipeline completo opera con encuadre anatómico desde el cuadro 0, filtros post-encuadre y análisis en `480×480` normalizado.

---

## Phase 6: User Story 4 - Regeneración del conjunto de datos con compatibilidad contractual y rendimiento operativo (Priority: P4)

**Goal**: Garantizar 100 % de conformidad con `framing.schema.json` y `metadata.schema.json`, regenerar `dataset_out/` completo con el nuevo encuadre y `480×480`, y comprobar empíricamente `SC-001` a `SC-006` (activación ≥ 95 %, relleno `16:9` ≤ 25 %, `9:16` ≤ 43.8 % en un eje, 0 % saltos en cuadro 0, mediana ≤ `4.43 s/video` y compatibilidad de consumidores).

**Independent Test**: Ejecutar `pytest tests/test_dataset_contracts.py` y luego la validación sobre muestra controlada + regeneración completa de `dataset_out/`, auditando los 910 `metadata.json` contra los esquemas JSON y los umbrales `SC-001..SC-006`.

### Tests for User Story 4 ⚠️

- [X] T015 [P] [US4] Agregar pruebas contractuales en `vision_pipeline/tests/test_dataset_contracts.py` verificando que el `metadata.json` generado con el nuevo encuadre adaptativo (en `16:9` y `9:16`) cumple `specs/005-encuadre-video/contracts/framing.schema.json`, `specs/004-filtro-mediapipe/contracts/metadata.schema.json`, `output_size == [640, 640]`, `transforms[0]["mode"] == "adaptive_signer"` y `pad[0] == 0 or pad[1] == 0`

### Validation & Dataset Regeneration for User Story 4

- [X] T016 [US4] Validar la configuración actualizada (`python -m vision_pipeline validate-config --config config/dataset.json`) y ejecutar una prueba controlada sobre 10 muestras (`python -m vision_pipeline build-dataset --config config/dataset.json --max-videos 10 --output-root ../out/validacion_015 --force`) más videos móviles `9:16` en `test_videos/` verificando ausencia de recorte de cabeza/manos, `pad` en un solo eje y relleno `9:16` ≤ 43.8 % (`SC-003`)
- [X] T017 [US4] Regenerar el conjunto de datos completo ejecutando `python -m vision_pipeline build-dataset --config config/dataset.json --force` desde `vision_pipeline/` hacia `../dataset_out`
- [X] T018 [US4] Auditar el `dataset_out/` regenerado ejecutando `python -m vision_pipeline inspect-dataset --root ../dataset_out`, verificando los 910 `metadata.json` (`SC-001` ≥ 95 % `adaptive_signer`, `SC-002` mediana relleno `16:9` ≤ 25 %, `SC-004` 0 % saltos cuadro 0, `SC-005` mediana ≤ `4.43 s/video`, `SC-006` 100 % conformidad contractual) y comprobando lectura sin errores en consumidores con `python -m vision_pipeline.clasificacion.cli auditar` y una prueba de carga de muestra desde `002-modelo-lstm/src/modelo_lstm/preprocessing.py`

**Checkpoint**: Conjunto de datos regenerado, auditado y validado con todos los criterios de éxito cumplidos.

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Regresión completa, limpieza de salidas temporales y verificación de privacidad en Git.

- [X] T019 Ejecutar la suite completa de regresión y compilación (`python -m compileall -q src tests` y `pytest`) en `vision_pipeline/` verificando cero regresiones
- [X] T020 [P] Limpiar salidas temporales de validación (`out/validacion_015`), verificar `git status` para asegurar que ningún video, frame, keypoint ni `dataset_out/` quede rastreado y confirmar los pasos de `specs/015-encuadre-adaptativo/quickstart.md`

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1 (Setup)**: Sin dependencias; inicia de inmediato.
- **Phase 2 (Foundational)**: Depende de Phase 1; **BLOQUEA** todas las historias de usuario (`T002` se ejecuta primero; luego `T003` y `T004` pueden ejecutarse en paralelo; `T005` define el extractor anatómico base).
- **Phase 3 (US1 - P1, MVP)**: Depende de Phase 2 (`T006` → `T007`, `T008`).
- **Phase 4 (US2 - P2)**: Depende de Phase 2 y comparte `geometry.py` con US1, por lo que conviene secuenciar `T009` → `T010` tras `T007`.
- **Phase 5 (US3 - P3)**: Depende de Phase 3 y Phase 4 para integrar la geometría completa en `conditioning.py` y `analyzer.py` (`T011` y `T012` en paralelo → `T013` → `T014`).
- **Phase 6 (US4 - P4)**: Depende de Phase 5 (`T015` → `T016` → `T017` → `T018`).
- **Phase 7 (Polish)**: Depende de Phase 6 (`T019`, `T020`).

### Parallel Opportunities

- **Phase 2**: `T002` se ejecuta primero (Principio III: pruebas antes de implementación); luego `T003` (`config.py`) y `T004` (`config/dataset.json`) pueden ejecutarse en paralelo.
- **Phase 5**: `T011` (`test_dataset_conditioning.py`) y `T012` (`test_dataset_analyzer.py`) pueden escribirse en paralelo antes de `T013` y `T014`.

### Parallel Example: Phase 2 & Phase 5

```text
# Phase 2 en paralelo (tras completar T002):
- T003 [P] Campo vertical_pad_max_px en vision_pipeline/src/vision_pipeline/config.py
- T004 [P] analysis_size=[480, 480] en vision_pipeline/config/dataset.json

# Phase 5 pruebas en paralelo:
- T011 [P] [US3] Pruebas EMA cuadro 0 y hold en vision_pipeline/tests/test_dataset_conditioning.py
- T012 [P] [US3] Pruebas detección semilla y 480x480 en vision_pipeline/tests/test_dataset_analyzer.py
```

---

## Implementation Strategy

### MVP First (User Story 1)

1. Completar Phase 1 (Setup) y Phase 2 (Foundational).
2. Completar Phase 3 (US1: encuadre anatómico en `16:9` de medio cuerpo y unimanual).
3. **DETENER y VALIDAR**: `pytest tests/test_geometry.py`.

### Incremental Delivery

1. Phase 1 + Phase 2 → Configuración `640×640` / `480×480` y extractor anatómico listos.
2. Phase 3 (US1) → Encuadre anatómico `16:9` validado (MVP).
3. Phase 4 (US2) → Reglas de acotación `9:16` (30 px / mayor lado / single-axis) validadas.
4. Phase 5 (US3) → Inicialización EMA en cuadro 0, orden encuadre → filtros → `480×480` y normalización validados.
5. Phase 6 (US4) → Contratos validados, regeneración completa de `dataset_out/` y auditoría `SC-001..SC-006`.
6. Phase 7 (Polish) → Suite completa de regresión y verificación de privacidad.

---

## Phase 8: Convergence

- [X] T021 [CRITICAL] Actualizar la aserción de tamaño de análisis de `(256, 256)` a `(480, 480)` en `vision_pipeline/tests/test_mediapipe_tester_video.py` para restablecer las pruebas de regresión con `vision_pipeline/config/dataset.json` per Constitution IV, FR-010 (contradicts)
- [X] T022 Completar la regeneración de las 910 muestras en `../dataset_out` con `processed.mp4`, `frames/`, `keypoints.json` y `metadata.json` actualizados ejecutando `vision_pipeline/src/vision_pipeline/cli.py` (`build-dataset --config config/dataset.json`) desde `vision_pipeline/` per FR-013, T017 (partial)
- [X] T023 Ejecutar la auditoría integral sobre las 910 muestras regeneradas en `../dataset_out` (`inspect-dataset`, métricas `SC-001..SC-006` y lectura de consumidores en `vision_pipeline/src/vision_pipeline/clasificacion/cli.py` y `002-modelo-lstm/src/modelo_lstm/preprocessing.py`) per FR-012, SC-001..SC-006, T018 (missing)
- [X] T024 Validar el invariante de relleno en un solo eje (`pad[0] == 0 or pad[1] == 0`) en `vision_pipeline/src/vision_pipeline/dataset/inspect.py` con su prueba unitaria en `vision_pipeline/tests/test_dataset_contracts.py` per FR-004, FR-006, SC-003 (missing)
- [X] T025 Retirar el helper obsoleto `_puntos_fiables` en `vision_pipeline/src/vision_pipeline/geometry.py`, limpiar `out/validacion_015*`, ejecutar compilación/regresión en `vision_pipeline/tests/` y verificar privacidad con `git status` per Constitution IV, T019, T020 (partial)

---

## Phase 9: Convergence

- [X] T026 [CRITICAL] Excluir `dataset_out.*` en `.gitignore` y limpiar los artefactos temporales `dataset_out.incompleto.json`, `dataset_out.lock`, `out/validacion_015*` y `out/auditoria_015.json` verificando `git status` limpio de artefactos de dataset per Constitution (Restricciones de privacidad), T020, T025 (partial)

## Phase 10: Convergence

- [X] T027 [CRITICAL] Actualizar los diagramas UML vigentes de encuadre, incluido `specs/005-encuadre-video/uml/encuadre.puml`, para representar la detección semilla y la inicialización anatómica en el cuadro 0 o k, conservando las referencias de componentes y despliegue per Constitution V, FR-007, FR-008 (contradicts)
- [X] T028 [CRITICAL] Ejecutar y registrar la regresión completa de `vision_pipeline/tests/` en un entorno Python compatible con las dependencias requeridas, corregir las regresiones que aparezcan y repetir las pruebas per Constitution IV, T019 (partial)
- [X] T029 Corregir el suavizado de puntos clave al variar el recorte en `vision_pipeline/src/vision_pipeline/dataset/analyzer.py` y `landmarks/smoothing.py`, con una prueba de un punto fijo en el origen bajo dos transformaciones per FR-011 (partial)
- [X] T030 Resolver la pérdida de manos ante desplazamientos rápidos en `vision_pipeline/src/vision_pipeline/dataset/conditioning.py` y `analyzer.py`, y añadir una prueba con movimiento brusco que verifique la contención per FR-003, caso límite de movimiento rápido (partial)
- [X] T031 Reproyectar las referencias previas al recorte actual antes de generar la máscara de filtros en `vision_pipeline/src/vision_pipeline/dataset/conditioning.py` y verificar su alineación en una prueba con recortes distintos per FR-009, plan: filtros sobre el cuadro encuadrado (partial)
- [X] T032 Añadir en `vision_pipeline/tests/test_geometry.py` una prueba explícita de desbordamiento vertical superior a 30 px en video vertical que compruebe el desplazamiento y la solución de un solo eje o del mayor lado según corresponda per FR-005, FR-014 (partial)

## Phase 11: Convergence

- [X] T033 [CRITICAL] Medir y documentar latencia y tasa de procesamiento del pipeline y de la inferencia con las condiciones de evaluación en `specs/015-encuadre-adaptativo/quickstart.md` per Constitution IV (partial)
- [X] T034 Corregir la reproyección de referencias cuando una semilla no contiene ambos hombros y la reutilización de máscaras al cambiar el recorte en `vision_pipeline/src/vision_pipeline/dataset/conditioning.py`, con pruebas de ambos casos per FR-009, T031 (partial)
- [X] T035 Regenerar y auditar las 910 muestras con el código actualizado mediante el flujo configurado, verificando contratos, consumidores y métricas SC-001, SC-002, SC-005 y SC-006 per FR-013, T022, T023 (partial)
- [X] T036 Unificar en `specs/015-encuadre-adaptativo/plan.md` la descripción de la detección semilla inicial y las detecciones adicionales por movimiento per plan: detección semilla (partial)

## Phase 12: Convergence

- [X] T037 Regenerar las variantes configuradas sin fijar `motion` en `vision_pipeline/scripts/regenerar_encuadre.py`, verificar las 910 muestras y auditar el clasificador con su configuración predeterminada per FR-013, SC-006, T035 (contradicts)
- [X] T038 Garantizar que el encuadre adaptativo preserve la relación de aspecto cuando `crop.letterbox` sea falso, mantener el comportamiento de los modos ajenos al encuadre adaptativo y añadir una prueba de regresión per FR-003, FR-004 (contradicts)
- [X] T039 Establecer 480×480 como resolución predeterminada de análisis de `DatasetConfig` cuando falte `landmarks.analysis_size` y probar configuraciones omitidas y parciales per FR-010 (partial)
- [X] T040 Medir y documentar la mediana de tiempo completo por muestra, incluida la exportación, durante la regeneración y precisar su comparabilidad con la línea base de 3,85 s/video per SC-005, Constitution IV (partial)
- [X] T041 Verificar la contención de cabeza y manos visibles con referencias autorizadas en casos horizontales y corregir recortes detectados, registrando el método y sus límites per FR-003, SC-002 (partial)
