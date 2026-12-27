# Tasks: Encuadre adaptable de video para LSEC

**Input**: Documentos de diseño en `specs/005-encuadre-video/`

**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md` y `contracts/`

**Tests**: Se incluyen tareas de prueba porque el plan y la constitución requieren definirlas y
ejecutarlas antes de implementar, además de regresión, usabilidad y medición de rendimiento.

**Organization**: Tareas agrupadas por historia para entregar incrementos verificables.

## Format: [ID] [P?] [Story] Description

- **[P]**: Puede ejecutarse en paralelo porque usa archivos distintos y no depende de tareas pendientes.
- **[Story]**: Historia de usuario de `spec.md` asociada a la tarea.
- Cada tarea incluye las rutas concretas que debe crear o modificar.

## Phase 1: Setup

**Purpose**: Congelar el conjunto de aceptación y capturar la línea base antes de cualquier cambio funcional.

- [X] T001 Crear `specs/005-encuadre-video/acceptance-set.json` como manifiesto JSON versionado (`version`, `clips`) con al menos ocho clips autorizados (cuatro por orientación: nominal, límite inferior, límite superior de tolerancia y rotación por metadatos); registrar IDs no personales, orientación, dimensiones, rotación, proporción y hash, y mantener videos/anotaciones fuera de Git.
- [X] T002 Ejecutar siete veces `vision_pipeline/benchmarks/benchmark_dataset.py` por clip del `specs/005-encuadre-video/acceptance-set.json` con la configuración existente; registrar duración total, latencia total, p50/p95 por cuadro y de inferencia, FPS de pipeline/análisis e inferencia, equipo, versiones, resolución y configuración en `specs/005-encuadre-video/benchmark-baseline.md` antes del código.

---

## Phase 2: Foundational

**Purpose**: Preparar datos sintéticos reutilizables para las pruebas de todas las historias.

- [X] T003 Crear en `vision_pipeline/tests/conftest.py` fixtures sintéticos de cuadros 16:9 y 9:16, variaciones de rotación y secuencias deterministas de landmarks de pose y manos, sin incluir videos personales o datos reales.

**Checkpoint**: Las pruebas pueden compartir entradas reproducibles sin depender de modelos descargados ni de datos sensibles.

---

## Phase 3: User Story 1 - Procesar videos horizontales y verticales (Priority: P1) 🎯 MVP

**Goal**: Aceptar 16:9 y 9:16 después de normalizar orientación, producir cuadros de tamaño común sin deformación y conservar el comportamiento anterior para otras proporciones.

**Independent Test**: Procesar una muestra de cada proporción y comprobar orientación visible, dimensiones comunes, ausencia de deformación y consumo exitoso por el análisis existente.

### Tests for User Story 1

> Escribir primero y comprobar que fallan antes de implementar.

- [X] T004 [P] [US1] Añadir pruebas en `vision_pipeline/tests/test_geometry.py` para clasificar 16:9 y 9:16 dentro de ±2%, rechazar la clasificación objetivo fuera de tolerancia y mantener el comportamiento geométrico anterior para otras proporciones.
- [X] T005 [P] [US1] Añadir pruebas en `vision_pipeline/tests/test_dataset_conditioning.py` y `vision_pipeline/tests/test_dataset_analyzer.py` para rotaciones 0°, 90°, 180° y 270°, dimensiones visibles intercambiadas para 90°/270°, normalización sin doble rotación, salida uniforme 640×640 sin distorsión y consumo por Analyzer de clips 16:9 y 9:16 incluidos en `specs/005-encuadre-video/acceptance-set.json`.

### Implementation for User Story 1

- [X] T006 [US1] Implementar en `vision_pipeline/src/vision_pipeline/geometry.py` la clasificación en español de proporción visible, con tolerancia relativa del 2% para 16:9 y 9:16, y mantener el cálculo del transformado existente para proporciones no objetivo.
- [X] T007 [US1] Actualizar `vision_pipeline/src/vision_pipeline/dataset/conditioning.py` para normalizar la rotación antes de calcular el transformado y usar ancho/alto visibles ya corregidos; garantizar una sola rotación y salida sin deformación en 640×640.
- [X] T008 [US1] Compilar `vision_pipeline/src/vision_pipeline/` con `python -m compileall -q src`, ejecutar las pruebas de US1 y regresión de geometría/orientación, y registrar comandos y resultados en `specs/005-encuadre-video/quickstart.md` antes de iniciar US2.

**Checkpoint**: La historia procesa ambas orientaciones con geometría válida, aunque aún use el encuadre central existente.

---

## Phase 4: User Story 2 - Mantener visible a la persona y sus señas (Priority: P1)

**Goal**: Adaptar y suavizar el recorte con pose y manos, ampliarlo o conservar el cuadro completo antes de cortar una mano o mover la imagen bruscamente.

**Independent Test**: Con landmarks sintéticos en ambos formatos, verificar que cabeza, torso y manos quedan dentro del cuadro, el encuadre sigue desplazamientos y activa el fallback cuando faltan datos fiables.

### Tests for User Story 2

> Escribir primero y comprobar que fallan antes de implementar.

- [X] T009 [P] [US2] Añadir pruebas en `vision_pipeline/tests/test_geometry.py` para calcular una ventana que contiene pose, brazos y ambas manos, respeta los límites del video, mantiene escala uniforme y convierte landmarks de salida a coordenadas de origen.
- [X] T010 [P] [US2] Añadir pruebas en `vision_pipeline/tests/test_dataset_conditioning.py` para manos próximas al borde, landmarks ausentes o fuera de cuadro, fallback a imagen completa y transiciones de recorte sin saltos repentinos; usar el margen de seguridad configurado en el `crop_rect` para etiquetar transiciones near_edge; registrar esa configuración para medir SC-002/SC-004 de manera reproducible.

### Implementation for User Story 2

- [X] T011 [US2] Implementar en `vision_pipeline/src/vision_pipeline/geometry.py` y `vision_pipeline/src/vision_pipeline/dataset/conditioning.py` el cálculo de ventanas adaptables y suavizadas; cada `crop_rect` debe tener dimensiones positivas y quedar dentro del cuadro fuente, la escala debe ser uniforme y un riesgo de recortar manos debe ampliar la ventana o activar cuadro completo.
- [X] T012 [US2] Integrar en `vision_pipeline/src/vision_pipeline/dataset/analyzer.py` el uso de landmarks del último cuadro analizado para transformar el siguiente, iniciar con cuadro completo y registrar por índice la transformación aplicada; no añadir una segunda inferencia por cada cuadro.
- [X] T013 [US2] Compilar `vision_pipeline/src/vision_pipeline/` con `python -m compileall -q src`, ejecutar pruebas de US2 y regresión de conditioning/analyzer, y registrar comandos y resultados en `specs/005-encuadre-video/quickstart.md` antes de iniciar US3.

**Checkpoint**: La historia mantiene visibles signante y área de señas, y el mismo análisis puede consultar la transformación por cuadro.

---

## Phase 5: User Story 3 - Revisar y utilizar una salida consistente (Priority: P2)

**Goal**: Exportar video, cuadros y metadata con la geometría analizada, registrar orientación y transformaciones y seguir leyendo metadata 1.0.

**Independent Test**: Validar la muestra exportada contra metadata 1.1, comprobar la equivalencia de geometría entre detección y exportación y confirmar lectura de una muestra previa 1.0.

### Tests for User Story 3

> Escribir primero y comprobar que fallan antes de implementar.

- [X] T014 [P] [US3] Añadir pruebas de contrato y errores en `vision_pipeline/tests/test_dataset_contracts.py` y `vision_pipeline/tests/test_dataset_errors.py` para metadata 1.1, `preprocess.framing`, enums y límites, traza ordenada, compatibilidad metadata 1.0 y mensaje comprensible sin salida válida para video dañado, orientación inválida o contenido visual ilegible.
- [X] T015 [P] [US3] Añadir pruebas de integración en `vision_pipeline/tests/test_dataset_builder.py` para verificar que los frames usados por MediaPipe, keyframes y `processed.mp4` comparten transformaciones, que la exportación repite la traza determinísticamente y que la metadata declara orientación y fallbacks.

### Implementation for User Story 3

- [X] T016 [US3] Añadir en `vision_pipeline/src/vision_pipeline/dataset/models.py` los modelos con las reglas del data model: `rotation_degrees` ∈ {0, 90, 180, 270}; `source_orientation` ∈ {landscape, portrait, other}; `method` y `mode` ∈ {adaptive_signer, full_frame_fallback, legacy_center}; `source_aspect` y `scale` positivos; `source_size` y `output_size` como dos enteros positivos; `frame_index` entero no negativo; `timestamp_ms` no negativo y monotónico; `crop_rect` [x,y,width,height] con x/y no negativos, width/height positivos y rectángulo dentro de la fuente; `pad` [x,y] con enteros no negativos; `source_landmarks_frame` entero no negativo o nulo; `fallback_frames` entero no negativo; transforms ordenados por `frame_index`.
- [X] T017 [US3] Actualizar `vision_pipeline/src/vision_pipeline/dataset/export.py` para emitir `preprocess.framing` con orientación, rotación, proporción visible, dimensiones de origen y salida, método, cantidad de fallbacks y transformaciones serializadas bajo schema_version 1.1.
- [X] T018 [US3] Actualizar `vision_pipeline/src/vision_pipeline/dataset/inspect.py` y `vision_pipeline/src/vision_pipeline/cli.py` para validar metadata 1.0 con el esquema previo y metadata 1.1 con `specs/005-encuadre-video/contracts/metadata.schema.json`, conservar los esquemas previos de keypoints e índice y propagar errores legibles sin exportar una muestra válida ante video dañado, orientación inválida o ausencia de cuadros legibles.
- [X] T019 [US3] Actualizar `vision_pipeline/src/vision_pipeline/dataset/builder.py` para reproducir entre cuadros analizados la secuencia de transformaciones registrada, y usar el mismo cuadro acondicionado para el video y los keyframes exportados sin volver a inferir landmarks durante la exportación.
- [X] T020 [US3] Compilar `vision_pipeline/src/vision_pipeline/` con `python -m compileall -q src`, ejecutar pruebas de US3 y regresión de analyzer/builder/contratos, validar la compatibilidad metadata 1.0 y registrar resultados en `specs/005-encuadre-video/quickstart.md` antes de Polish.

**Checkpoint**: Las muestras nuevas son auditables en metadata 1.1 y las antiguas continúan validándose.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Completar documentación, usabilidad, rendimiento y regresión de extremo a extremo.

- [X] T021 [P] Documentar en `vision_pipeline/README.md` el soporte 16:9/9:16, la normalización de orientación, el fallback de encuadre, metadata 1.1, compatibilidad metadata 1.0 y la responsabilidad de la app móvil respecto a selección/advertencias, fuera del alcance del filtro.
- [X] T022 [P] Actualizar `specs/005-encuadre-video/uml/encuadre.puml` para mostrar normalización de orientación, encuadre adaptable/fallback, errores de entrada y reutilización de transformaciones durante la exportación; verificar componentes e interacciones con `specs/005-encuadre-video/plan.md`.
- [X] T023 [P] Ejecutar siete benchmarks pareados por clip del conjunto de aceptación en el mismo entorno de T002; comparar mediana de duración total (≤15%), latencia total y p50/p95 por cuadro y de inferencia, además de FPS efectivo de pipeline/análisis e inferencia; documentar CPU, versiones, resolución, configuración y resultados en `specs/005-encuadre-video/benchmark-results.md`.
- [ ] T024 [P] Evaluar con al menos diez personas y clips autorizados 16:9 y 9:16 la revisión de encuadre al primer intento y confirmar SC-005; además, medir SC-002/SC-004 sobre cuadros y transiciones anotados, reportando numeradores, denominadores y casos near_edge en `specs/005-encuadre-video/usability-results.md` siguiendo el protocolo de anotación y revisión ciega definido en `specs/005-encuadre-video/quickstart.md`, aplicando el umbral de SC-004 (≥95% sin salto brusco adjudicado) con al menos dos revisores ciegos por transición y adjudicación de desacuerdos.
- [X] T025 Ejecutar `python -m compileall -q src` y `pytest` desde `vision_pipeline/`, inspeccionar salidas metadata 1.0 y 1.1 con `inspect-dataset`, corregir fallas y repetir compilación/regresión; registrar los resultados finales en `specs/005-encuadre-video/quickstart.md`.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: T001 define el manifiesto y T002 captura la baseline antes de cualquier cambio funcional.
- **Foundational (Phase 2)**: T003 prepara fixtures; depende de Setup y precede a las historias.
- **US1**: T004–T008; T008 es checkpoint obligatorio de compilación y regresión.
- **US2**: T009–T013 depende de US1; T013 es checkpoint obligatorio.
- **US3**: T014–T020 depende de US1 y US2; T020 es checkpoint obligatorio.
- **Polish (Phase 6)**: T021–T025 depende de los tres checkpoints y UML se actualiza antes de la validación final.

### User Story Dependencies

- **User Story 1 (P1)**: empieza después de T003, cuando existen fixtures, manifiesto y baseline; no depende de otra historia.
- **User Story 2 (P1)**: depende de US1 porque necesita orientación normalizada y geometría de salida.
- **User Story 3 (P2)**: depende de US1 y US2 para registrar y exportar la geometría dinámica aplicada.

### Within Each User Story

- Las pruebas de la historia se escriben antes de su implementación y deben fallar primero.
- Los modelos y transformaciones se completan antes de conectarlos al analizador o exportador.
- Cada historia pasa sus pruebas focalizadas y regresión antes de avanzar.
- La exportación nunca calcula un encuadre distinto al que recibió MediaPipe.

### Parallel Opportunities

- Tras T003, T004 y T005 pueden desarrollarse en paralelo.
- Tras T008, T009 y T010 pueden desarrollarse en paralelo.
- Tras T013, T014 y T015 pueden desarrollarse en paralelo.
- En Polish, T021 y T022 pueden ejecutarse en paralelo; T023 y T024 también son independientes. T025 espera a los cuatro.

### Dependency Graph

    T001 → T002 → T003 → (T004, T005) → T006 → T007 → T008
                                                      ↓
                               (T009, T010) → T011 → T012 → T013
                                                               ↓
                               (T014, T015) → T016 → T017 → T018 → T019 → T020
                                                                                 ↓
                               (T021, T022, T023, T024) → T025

## Parallel Example: User Story 1

    T004: pruebas de clasificación y límites de proporción en `vision_pipeline/tests/test_geometry.py`
    T005: pruebas de orientación e integración de analyzer en `vision_pipeline/tests/test_dataset_conditioning.py` y `vision_pipeline/tests/test_dataset_analyzer.py`

## Parallel Example: User Story 2

    T009: pruebas de ventana de pose/manos en `vision_pipeline/tests/test_geometry.py`
    T010: pruebas de fallback y estabilidad en `vision_pipeline/tests/test_dataset_conditioning.py`

## Parallel Example: User Story 3

    T014: pruebas de metadata e inspección en `vision_pipeline/tests/test_dataset_contracts.py`
    T015: pruebas de exportación consistente en `vision_pipeline/tests/test_dataset_builder.py`

## Implementation Strategy

### MVP First

US1 aporta aceptación de ambas orientaciones y salida sin deformación. Para un incremento utilizable
que conserve señas, completar US1 y US2 juntos antes de integrar la extracción de metadata y
exportación completa de US3.

### Incremental Delivery

1. Setup + Foundation: obtener baseline y preparar fixtures reproducibles.
2. US1: probar orientación y tamaño común para 16:9 y 9:16.
3. US2: seguir al signante con fallback seguro para manos y torso.
4. US3: exportar y validar metadata 1.1 sin perder lectura 1.0.
5. Polish: confirmar regresión, usabilidad y el límite de rendimiento.

## Notes

- `[P]` solo marca tareas que trabajan en archivos distintos sin dependencias pendientes.
- Cada tarea de historia incluye su etiqueta `[US1]`, `[US2]` o `[US3]`.
- T002 captura baseline antes del código; T004–T019 respetan el orden pruebas-rojo-implementación. T002 y T023 incluyen latencia y tasa de procesamiento (FPS); T009, T010 y T024 hacen verificables SC-002/SC-004 mediante anotaciones.
- Los clips y anotaciones de personas deben ser sintéticos o autorizados y mantenerse fuera de Git.
- Tras cada historia, su checkpoint requiere compilación y regresión antes de continuar. La selección de personas y las advertencias de brazos/rostro de la app móvil están fuera de alcance.

## Phase 7: Convergence

- [X] T026 CRITICAL: repetir `python -m compileall -q src`, las pruebas focalizadas y la suite completa `pytest`, validar con `inspect-dataset` una muestra metadata 1.0 y una 1.1, y registrar comandos y resultados en `specs/005-encuadre-video/quickstart.md` per T008/T013/T020/T025 y Constitution IV (partial).
- [X] T027 Regenerar los clips de rotación del conjunto de aceptación con metadatos reales de rotación (0°, 90°, 180°, 270°), actualizar `specs/005-encuadre-video/acceptance-set.json` con hashes, dimensiones visibles y proporciones correctas, mantener los videos fuera de Git y verificar que `CAP_PROP_ORIENTATION_META` los lea per SC-001/T001/T005/T023 (partial).
- [X] T028 Obtener o generar clips autorizados o sintéticos con una persona detectable para 16:9 y 9:16 que produzcan al menos una muestra válida por orientación con `metadata.json` 1.1, y validarlas con `inspect-dataset` per SC-001/T005/T023 (partial).
- [X] T029 Generar `specs/005-encuadre-video/benchmark-baseline.md` desde `benchmark-baseline.json` con equipo, CPU, versiones de Python/OpenCV/MediaPipe, resolución, configuración y medianas de duración total, latencia total, p50/p95 por cuadro y de inferencia y FPS de pipeline/análisis/inferencia, dejando constancia de que los clips sintéticos no contienen persona per T002/SC-006/plan: performance (missing).
- [X] T030 Completar las siete ejecuciones pareadas por clip del conjunto de aceptación en el mismo entorno y generar `specs/005-encuadre-video/benchmark-results.md` comparando medianas de duración total por clip y orientación (Δ≤15%), latencia total, p50/p95 por cuadro y de inferencia y FPS de pipeline/análisis/inferencia per T023/SC-006 (missing).
- [ ] T031 Ejecutar la evaluación de usabilidad con al menos diez personas sobre clips autorizados 16:9 y 9:16, registrar cuántas aceptan el encuadre al primer intento sin asistencia y actualizar `specs/005-encuadre-video/usability-results.md` con el resultado de SC-005 per SC-005/T024 (missing).
- [ ] T032 Anotar clips autorizados con dos anotadores, etiquetar transiciones `near_edge` con el margen configurado, realizar revisión ciega con al menos dos revisores por transición y adjudicación de desacuerdos, y actualizar `specs/005-encuadre-video/usability-results.md` con numeradores, denominadores y porcentajes de SC-002/SC-004 por orientación y en agregado per SC-002/SC-004/T024/quickstart §6 (partial).

## Phase 8: Convergence

- [ ] T033 Ejecutar la evaluación de usabilidad con al menos diez personas sobre clips autorizados 16:9 y 9:16, registrar cuántas aceptan el encuadre al primer intento sin asistencia y actualizar specs/005-encuadre-video/usability-results.md con el resultado de SC-005 per SC-005/T024/T031 (missing).
- [ ] T034 Anotar clips autorizados con dos anotadores, etiquetar transiciones 
ear_edge con el margen configurado, realizar revisión ciega con al menos dos revisores por transición y adjudicación de desacuerdos, y actualizar specs/005-encuadre-video/usability-results.md con numeradores, denominadores y porcentajes de SC-002/SC-004 por orientación y en agregado per SC-002/SC-004/T024/T032/quickstart §6 (partial).
