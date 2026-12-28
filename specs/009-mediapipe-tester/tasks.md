# Tasks: Mediapipe tester

**Input**: Documentos de diseño en `/specs/009-mediapipe-tester/` (`plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/mediapipe-tester-cli.md`, `quickstart.md`)

**Prerrequisitos**: `plan.md` (requerido), `spec.md` (requerido), `research.md`, `data-model.md`, `contracts/mediapipe-tester-cli.md`, `quickstart.md`

**Pruebas**: Obligatorias antes de la implementación por Principio III de `.specify/memory/constitution.md`.

**Entorno virtual**: Ejecutar desarrollo y pruebas reales de MediaPipe/OpenCV desde `vision_pipeline/` en `.venv-preprocesamiento` (recomendado) o en `.venv` con `pip install -e ".[preprocesamiento,dev]"` (sin mezclar extras de entrenamiento/TensorFlow).

**Regla de commits**: Al eliminar archivos o código heredado (Fase 6), incluir el trailer `Causa: requisito` conforme a `speckit-metricas`.

## Formato: `[ID] [P?] [Story] Descripción`

- **[P]**: Puede ejecutarse en paralelo (archivos distintos, sin dependencias sobre tareas incompletas).
- **[Story]**: Historia de usuario a la que pertenece (`[US1]`, `[US2]`, `[US3]`). Sin etiqueta en Setup, Foundational y Polish.
- Todas las tareas incluyen rutas exactas desde la raíz del repositorio.

---

## Phase 1: Setup (Infraestructura base del submódulo)

**Propósito**: Crear el esqueleto del paquete `mediapipe_tester` y preparar la reutilización de geometría compartida sin duplicar código.

- [ ] T001 Crear la estructura inicial del paquete y exportaciones en español en `vision_pipeline/src/vision_pipeline/mediapipe_tester/__init__.py`
- [ ] T002 [P] Exponer `AcondicionadorGeometria` (helper reutilizable de encuadre sin filtros: orientación con `normalize_orientation`, `mirror` y transformación `crop` adaptativa/estática) en `vision_pipeline/src/vision_pipeline/dataset/conditioning.py`

---

## Phase 2: Foundational (Prerrequisitos bloqueantes)

**Propósito**: Entidades, carga selectiva de `config/dataset.json`, validaciones compartidas y esqueleto del ejecutor que bloquean todas las historias de usuario.

**⚠️ CRÍTICO**: Ninguna historia de usuario debe implementarse antes de completar esta fase.

- [ ] T003 [P] Implementar el modelo `ResultadoPruebaMediapipe` (`modo`, `configuracion`, `esqueleto`, `entrada`, `video_salida`, `filtros_aplicados`, `fotogramas_procesados`, `fotogramas_con_deteccion`, `fotogramas_sin_deteccion`, `duracion_s`, `fps_medio`, `latencia_p95_ms`, `interrumpido`) en `vision_pipeline/src/vision_pipeline/mediapipe_tester/resultados.py`
- [ ] T004 [P] Implementar `ConfiguracionExtraccionTester` (validando `ruta_origen`, `landmarks` con `enabled=True`, `model="holistic"`, `analysis_size` positivo, umbrales en `[0, 1]` y `smoothing` en `[0, 1)`; `crop` con `output_size` positivo, `rect` > 0 si `mode="rect"`, `adaptive_margin` en `[0, 1]` y `adaptive_smoothing` en `(0, 1]`; `mask` con `every_n >= 1`, `feather >= 0` y `expand` en `[0, 2]`; `mirror`; `filters`; ignorando deliberadamente `dataset`, `sampling`, `face` y `debug`) y `SolicitudPruebaMediapipe` (`modo: Literal["camara", "video"]`, `indice_camara >= 0`, `ruta_video`, `ruta_config` por defecto `config/dataset.json`, `ruta_esqueleto` por defecto `config/skeleton/holistic_lsec.json` compatible con `holistic`, `ruta_salida` con defecto `out/mediapipe_tester/<stem>_procesado.mp4` prohibiendo coincidir con `ruta_video` o residir en `dataset`/`dataset_out`/`dataset_augmented`, `max_fotogramas > 0`, `mostrar_ventana`) en `vision_pipeline/src/vision_pipeline/mediapipe_tester/configuracion.py`
- [ ] T005 Implementar la estructura base de `EjecutorMediapipeTester`, verificación temprana de dependencias del perfil `preprocesamiento` (`cv2`, `mediapipe`) con error recuperable en español (indicando activar `.venv-preprocesamiento` o instalar `pip install -e ".[preprocesamiento,dev]"`), y liberación garantizada de recursos en `finally` en `vision_pipeline/src/vision_pipeline/mediapipe_tester/ejecutor.py`

**Checkpoint**: Base lista; las historias US1, US2 y US3 pueden avanzar de forma incremental o paralela.

---

## Phase 3: User Story 1 — Observar extracción de keypoints en un video grabado (Priority: P1) 🎯 MVP

**Goal**: Procesar un video grabado usando `config/dataset.json`, extrayendo keypoints Holistic sobre el fotograma encuadrado sin difuminar, aplicando todos los filtros habilitados y proyectando el esqueleto Holistic en un video de salida local no versionado sin ejecutar muestreo de keyframes ni aumentación.

**Independent Test**: Suministrar un video grabado sintético o de prueba en `test_videos/` y `config/dataset.json`, ejecutar `mediapipe-tester --video <ruta>` y verificar que genera `out/mediapipe_tester/<stem>_procesado.mp4` con igual número de fotogramas, filtros aplicados, esqueleto proyectado, tolerancia a fotogramas sin detección y directorios del dataset intactos.

### Pruebas para User Story 1 ⚠️

> **NOTA: Escribir estas pruebas PRIMERO y comprobar que FALLAN antes de implementar T007–T008.**

- [ ] T006 [P] [US1] Escribir pruebas unitarias y de integración del modo video grabado (filtros `gaussian`/`saturation`/`grayscale`/`focus` aplicados antes de proyectar esqueleto, extracción sobre geometría sin difuminar, conservación del 100 % de fotogramas sin keyframes ni aumentación, tolerancia a fotogramas sin detecciones parciales o totales, directorios `dataset/` y `dataset_out/` intactos, y métricas de `ResultadoPruebaMediapipe`) en `vision_pipeline/tests/test_mediapipe_tester_video.py`

### Implementación para User Story 1

- [ ] T007 [US1] Implementar el flujo de video grabado en `EjecutorMediapipeTester` (lectura con `FrameSource` en `drop_policy="block"`, rotación con `read_rotation` + `mirror` + encuadre sin filtros, extracción con `MediaPipeLandmarker` + `LandmarkSmoother`, máscara con `create_mask_provider` + filtros habilitados con `build_filter_chain`, proyección con `SkeletonRenderer`, escritura con `VideoFrameWriter` sin ventana por defecto, y métricas con `RunMetrics`) en `vision_pipeline/src/vision_pipeline/mediapipe_tester/ejecutor.py`
- [ ] T008 [US1] Integrar el subcomando CLI `mediapipe-tester` para modo video (`--video`, `--config`, `--esqueleto`, `--salida`, `--max-fotogramas`, salida JSON de `ResultadoPruebaMediapipe` + línea resumen en español, códigos de salida `0`/`2`/`130`) en `vision_pipeline/src/vision_pipeline/cli.py` y actualizar exportaciones en `vision_pipeline/src/vision_pipeline/mediapipe_tester/__init__.py`

**Checkpoint**: User Story 1 (MVP) completamente funcional y verificable de forma independiente.

---

## Phase 4: User Story 2 — Observar extracción de keypoints en vivo con la cámara (Priority: P1)

**Goal**: Capturar video desde la cámara en vivo aplicando el mismo encuadre, tamaño/letterbox y espejado de `config/dataset.json` (sin filtros de aclaración ni archivo de salida), proyectando el esqueleto Holistic en tiempo real con cierre limpio (`q`) y tolerancia a ausencia de persona o desconexión.

**Independent Test**: Ejecutar `mediapipe-tester --camara 0` (y pruebas automatizadas con `FrameSource`/ventana simulados), verificar que aplica encuadre/espejado del dataset sin filtros de aclaración, no crea archivo de video, tolera fotogramas sin persona, maneja desconexión/cámara no disponible y reporta FPS y latencia.

### Pruebas para User Story 2 ⚠️

> **NOTA: Escribir estas pruebas PRIMERO y comprobar que FALLAN antes de implementar T010–T011.**

- [ ] T009 [P] [US2] Escribir pruebas unitarias y de integración del modo cámara en vivo (encuadre/letterbox/mirror del dataset sin filtros de aclaración, sin generación de archivo de salida, proyección de esqueleto Holistic, cierre limpio con tecla `q`, tolerancia a fotogramas sin persona, error claro ante cámara no disponible, manejo de desconexión repentina y reporte de FPS/latencia) en `vision_pipeline/tests/test_mediapipe_tester_camara.py`

### Implementación para User Story 2

- [ ] T010 [US2] Implementar el flujo de cámara en vivo en `EjecutorMediapipeTester` (captura con `FrameSource` en `drop_policy="oldest"`, encuadre/letterbox/mirror sin filtros de aclaración, extracción con `MediaPipeLandmarker` + `LandmarkSmoother`, proyección con `SkeletonRenderer` sobre `fotograma_base`, ventana `cv2.imshow` con cierre por tecla `q` o cierre de ventana, detección de pérdida de flujo y liberación ordenada de recursos) en `vision_pipeline/src/vision_pipeline/mediapipe_tester/ejecutor.py`
- [ ] T011 [US2] Agregar el argumento excluyente `--camara [indice]` (`nargs="?"`, `const=0`) y la validación que rechaza combinar `--salida` con `--camara` en `vision_pipeline/src/vision_pipeline/cli.py`

**Checkpoint**: User Story 1 y User Story 2 completamente funcionales y verificables de forma independiente.

---

## Phase 5: User Story 3 — Reutilizar la configuración del dataset de forma fiel y segura (Priority: P2)

**Goal**: Garantizar fidelidad 100 % con `config/dataset.json` sin duplicar configuración, validaciones previas claras en español, protección contra sobrescritura de entrada o escritura en directorios del dataset, y alineación de `validate-config`.

**Independent Test**: Modificar parámetros de `landmarks`/`crop`/`filters` en `config/dataset.json` y comprobar propagación directa; probar escenarios de error (configuración inválida/inexistente, `landmarks.enabled=false`, video inexistente, `--salida == --video`, salida dentro de `dataset/`, dependencias faltantes) y verificar código `2` + mensaje en español en < 3 s sin archivos corruptos.

### Pruebas para User Story 3 ⚠️

> **NOTA: Escribir estas pruebas PRIMERO y comprobar que FALLAN antes de implementar T014–T015.**

- [ ] T012 [P] [US3] Escribir pruebas de configuración compartida y validaciones de seguridad (propagación automática de cambios en `config/dataset.json`, ejecución sin que exista `../dataset` en disco, exclusión de `sampling`/`face`/`debug`, rechazo de `landmarks.enabled=false` o `model!="holistic"`, rechazo de sobrescritura `ruta_salida == ruta_video`, rechazo de salidas dentro de `dataset/`/`dataset_out/`/`dataset_augmented/`, rechazo de esqueleto incompatible y error accionable ante ausencia de `mediapipe`/`cv2`) en `vision_pipeline/tests/test_mediapipe_tester_config.py`
- [ ] T013 [P] [US3] Escribir pruebas de contrato CLI (códigos de salida `0`/`2`/`130`, exclusividad `--video`/`--camara`, formato JSON de salida, mensajes claros en español con tiempo de respuesta `< 3 s` en escenarios de error conforme a `SC-004`, y `validate-config` con defecto `config/dataset.json`) en `vision_pipeline/tests/test_mediapipe_tester_cli.py`

### Implementación para User Story 3

- [ ] T014 [US3] Reforzar validaciones de integridad, mensajes de error recuperables en español y limpieza de archivos de salida incompletos ante fallos iniciales en `vision_pipeline/src/vision_pipeline/mediapipe_tester/configuracion.py` y `vision_pipeline/src/vision_pipeline/mediapipe_tester/ejecutor.py`
- [ ] T015 [US3] Actualizar el subcomando `validate-config` para tomar `config/dataset.json` por defecto y validar `DatasetConfig` junto con el esqueleto Holistic en `vision_pipeline/src/vision_pipeline/cli.py`

**Checkpoint**: Todas las historias de usuario (US1, US2, US3) cumplen sus criterios de aceptación de forma independiente.

---

## Phase 6: Polish, limpieza de artefactos aislados y verificación transversal

**Propósito**: Eliminar artefactos heredados aislados del flujo de entrenamiento, actualizar pruebas de regresión, documentar la estrategia de `.venv` y ejecutar verificación integral.

- [ ] T016 Retirar los subcomandos `run` y `benchmark` de `vision_pipeline/src/vision_pipeline/cli.py` y eliminar los archivos aislados del flujo de entrenamiento: `vision_pipeline/config/app.json`, `vision_pipeline/config/app_holistic.json`, `vision_pipeline/src/vision_pipeline/pipeline.py`, `vision_pipeline/src/vision_pipeline/io/jsonl_writer.py` y `vision_pipeline/benchmarks/benchmark_pipeline.py` (conservando `vision_pipeline/src/vision_pipeline/records.py` y `vision_pipeline/tests/test_records.py` por su uso de `WorldPoint` en `dataset/analyzer.py`)
- [ ] T017 [P] Retirar `AppConfig`, `OutputConfig`, `RuntimeConfig`, `SkeletonRefConfig` y `load_config` de `vision_pipeline/src/vision_pipeline/config.py` (conservando `SourceConfig`, `CropConfig`, `MaskConfig`, `LandmarksConfig` y `FilterConfig`), y actualizar exportaciones en `vision_pipeline/src/vision_pipeline/__init__.py` y `vision_pipeline/src/vision_pipeline/io/__init__.py`
- [ ] T018 [P] Actualizar pruebas existentes afectadas por la eliminación de artefactos aislados y verificar la ausencia de los subcomandos `run`/`benchmark` tras `T016` en `vision_pipeline/tests/test_mediapipe_tester_cli.py`, `vision_pipeline/tests/test_config.py`, `vision_pipeline/tests/test_flujos_cli.py`, `vision_pipeline/tests/test_landmarks_3d.py` y `vision_pipeline/tests/test_clasificacion_rendimiento.py`
- [ ] T019 [P] Documentar el uso de `mediapipe-tester`, la eliminación de `run`/`benchmark`/`app.json` y la estrategia de entornos virtuales (`.venv-preprocesamiento` recomendado y `.venv` con `pip install -e ".[preprocesamiento,dev]"`, sin `.venv` dedicado) en `vision_pipeline/README.md`
- [ ] T020 Ejecutar validación final desde `vision_pipeline/`: compilación (`python -m compileall -q src tests`), suite completa `pytest`, escenarios de `specs/009-mediapipe-tester/quickstart.md` en `.venv-preprocesamiento` y verificación de aislamiento de entornos con `python scripts/verificar_entornos.py --perfil preprocesamiento`

---

## Dependencies & Execution Order

### Dependencias entre fases

- **Phase 1 (Setup)**: Sin dependencias; inicia de inmediato.
- **Phase 2 (Foundational)**: Depende de Phase 1; **bloquea** US1, US2 y US3.
- **Phase 3 (US1 — P1, MVP)**: Depende de Phase 2.
- **Phase 4 (US2 — P1)**: Depende de Phase 2 (independiente de US1, salvo edición coordinada en `ejecutor.py` y `cli.py`).
- **Phase 5 (US3 — P2)**: Depende de Phase 2 (sus pruebas CLI T013 validan la interfaz completa tras T008/T011/T015).
- **Phase 6 (Polish y limpieza)**: Depende de completar US1, US2 y US3.

### Orden dentro de cada historia de usuario

1. Pruebas primero (verificar que fallan — Principio III).
2. Implementación del núcleo (`ejecutor.py` / `configuracion.py`).
3. Integración en CLI (`cli.py`).
4. Validación independiente de la historia antes de pasar a la siguiente.

### Oportunidades de paralelismo

- **Phase 1**: `T001` y `T002` en paralelo.
- **Phase 2**: `T003` y `T004` en paralelo (antes de `T005`).
- **Phase 5**: `T012` y `T013` en paralelo.
- **Phase 6**: `T017`, `T018` y `T019` en paralelo tras `T016` (antes de `T020`).

---

## Parallel Example: Phase 2 (Foundational) y Phase 5 (US3)

```text
# Phase 2 — Modelos en paralelo:
T003: Implementar ResultadoPruebaMediapipe en vision_pipeline/src/vision_pipeline/mediapipe_tester/resultados.py
T004: Implementar ConfiguracionExtraccionTester y SolicitudPruebaMediapipe en vision_pipeline/src/vision_pipeline/mediapipe_tester/configuracion.py

# Phase 5 — Pruebas de contrato y configuración en paralelo:
T012: Escribir pruebas de configuración compartida en vision_pipeline/tests/test_mediapipe_tester_config.py
T013: Escribir pruebas de contrato CLI en vision_pipeline/tests/test_mediapipe_tester_cli.py
```

---

## Implementation Strategy

### MVP First (User Story 1)
1. Completar Phase 1 (Setup) y Phase 2 (Foundational).
2. Completar Phase 3 (US1: modo video grabado con pruebas primero).
3. **DETENER y VALIDAR**: ejecutar `pytest tests/test_mediapipe_tester_video.py` y probar sobre un video en `test_videos/`.

### Entrega incremental
1. Setup + Foundational → infraestructura compartida lista.
2. US1 (video grabado con filtros y esqueleto) → MVP verificable.
3. US2 (cámara en vivo con encuadre del dataset y esqueleto) → inspección en tiempo real.
4. US3 (fidelidad de configuración, errores en español y `validate-config`) → robustez operativa.
5. Phase 6 (limpieza de `app.json`/`pipeline.py`/`jsonl_writer.py`/`benchmark_pipeline.py`/`run`/`benchmark`, actualización de `README.md` y regresión completa) → cierre limpio de la funcionalidad.
