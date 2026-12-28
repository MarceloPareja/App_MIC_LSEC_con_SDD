# Implementation Plan: Mediapipe tester

**Branch**: `009-mediapipe-tester` | **Date**: 2026-12-28 | **Spec**: [spec.md](file:///c:/Users/marpa/Documents/App_MIC_LSEC_con_SDD/specs/009-mediapipe-tester/spec.md)

**Input**: Feature specification from `/specs/009-mediapipe-tester/spec.md`, directriz de planificación del usuario para reutilizar infraestructura compartida y eliminar submódulos/configuraciones de prueba o benchmarking aislados del flujo de entrenamiento, y consideración técnica sobre integración de dependencias/entornos virtuales (`.venv` general vs. entornos aislados).

## Summary

Incorporar el submódulo `vision_pipeline.mediapipe_tester` (expuesto vía `python -m vision_pipeline mediapipe-tester`) para observar visualmente la extracción de keypoints de MediaPipe Holistic a partir de cámara en vivo o de un video grabado, consumiendo exclusivamente la configuración principal del dataset de entrenamiento (`config/dataset.json`: `landmarks`, `crop`, `mask`, `mirror` y `filters`) y omitiendo por completo el muestreo de keyframes y la aumentación de datos. En modo cámara en vivo se proyecta el esqueleto Holistic LSEC sobre el fotograma encuadrado en tiempo real; en modo video grabado se genera un video procesado en un directorio local no versionado (`out/mediapipe_tester/`) aplicando además todos los filtros habilitados en `config/dataset.json`. En paralelo, se reutilizan `capture.py`, `metrics.py`, `records.py` (`WorldPoint`), `io/frame_writer.py`, `dataset/conditioning.py`, `landmarks/` y `render/skeleton.py`, y se eliminan los artefactos heredados aislados del flujo de entrenamiento (`config/app.json`, `config/app_holistic.json`, `pipeline.py`, `io/jsonl_writer.py`, `benchmarks/benchmark_pipeline.py` y los subcomandos CLI `run` y `benchmark`), retirando además `SkeletonRefConfig`, `AppConfig`, `OutputConfig`, `RuntimeConfig` y `load_config` de `config.py`. A nivel de entorno Python, **no requiere un `.venv` propio**: sus dependencias coinciden al 100 % con el perfil `preprocesamiento` (`.venv-preprocesamiento`, recomendado para paridad exacta con la extracción del dataset) y también puede ejecutarse sin conflictos en el `.venv` general instalando `pip install -e ".[preprocesamiento,dev]"` (sin mezclar extras de entrenamiento/TensorFlow).

## Technical Context

**Language/Version**: Python 3.11–3.13.

**Virtual Environment & Dependency Strategy**:
- **Sin `.venv` dedicado**: `mediapipe_tester` no introduce ninguna dependencia nueva y no justifica crear un entorno adicional ni un nuevo `.lock`.
- **Entorno recomendado (operación y paridad con entrenamiento)**: `.venv-preprocesamiento` (`requirements/preprocesamiento.lock` + `pip install --no-deps -e .`), ya que comparte el 100 % de sus dependencias con la Etapa 1 (`etapa extraer` / `build-dataset`) y evita conflictos con TensorFlow / `numpy<2.2` de `.venv-entrenamiento` o `.venv-clasificacion`.
- **Entorno general (`vision_pipeline/.venv`)**: compatible sin conflictos si se instala con `pip install -e ".[preprocesamiento,dev]"` (sin añadir `entrenamiento-cpu`, `entrenamiento-gpu` ni `clasificacion`). Un `.venv` instalado únicamente con `pip install -e ".[dev]"` solo contiene `numpy` y `pydantic` (dependencias base de `pyproject.toml`), por lo que únicamente puede ejecutar pruebas con dobles/fakes y omitirá/rechazará la ejecución real con MediaPipe/OpenCV.
- **No mover a `dependencies` base**: agregar `mediapipe` u `opencv-contrib-python` a las dependencias base de `pyproject.toml` rompería el aislamiento de perfiles validado por `scripts/verificar_entornos.py`.

**Primary Dependencies**: OpenCV (`opencv-contrib-python>=4.9,<5.0`), MediaPipe (`mediapipe>=0.10.14,<2.0`), NumPy (`>=1.26,<3.0`), Pydantic v2 (`>=2.6,<3.0`), `argparse` (stdlib). Exactamente el perfil `[preprocesamiento]` de `pyproject.toml`.

**Storage**: Archivos locales de video y JSON de configuración (`config/dataset.json`, `config/skeleton/holistic_lsec.json`); salidas de video procesado en `vision_pipeline/out/mediapipe_tester/` (ignorado por Git).

**Testing**: `pytest` (unitarias, integración y regresión con dobles/fakes para cámara y detector MediaPipe para ejecución determinista y sin hardware) + `python -m compileall -q src tests`.

**Target Platform**: Windows / Linux local (cámara en vivo requiere entorno con pantalla y cámara; modo video grabado soporta ejecución sin pantalla).

**Project Type**: Submódulo Python + subcomando CLI dentro del paquete `vision_pipeline`.

**Performance Goals**: Inicio en cámara en vivo < 5 s y fluidez ≥ 15 FPS en hardware de referencia (`SC-002`); mensajes de error en < 3 s (`SC-004`).

**Constraints**:
- Cero duplicación de configuración respecto a `config/dataset.json` (`SC-003`).
- Exclusión total de muestreo de keyframes, aumentación de datos y modificación de directorios de dataset (`FR-002`, `FR-003`, `FR-008`).
- Privacidad: videos de prueba y salidas fuera del control de versiones (`FR-011`).
- Todo código nuevo, mensajes y documentación en español (Constitución II).
- Respetar el aislamiento de entornos de `pyproject.toml` y `scripts/verificar_entornos.py` (no agregar `mediapipe`/`cv2` a dependencias base ni mezclar con TensorFlow); si falta `mediapipe` o `cv2` en el entorno activo, informar error recuperable en español indicando usar `.venv-preprocesamiento` o `pip install -e ".[preprocesamiento,dev]"`.

**Scale/Scope**: Un paquete nuevo (`vision_pipeline/mediapipe_tester/`), integración en `cli.py`, eliminación controlada de 5 archivos/artefactos aislados (`app.json`, `app_holistic.json`, `pipeline.py`, `jsonl_writer.py`, `benchmark_pipeline.py`) y actualización de pruebas afectadas.

## Constitution Check

*GATE: Evaluado antes de Phase 0 y re-verificado tras Phase 1.*

| Principio / Regla | Estado | Evidencia / Cumplimiento |
|-------------------|--------|--------------------------|
| **I. Arquitectura cliente-servidor y MVC** | PASS | El submódulo vive encapsulado en `vision_pipeline/` (lado de procesamiento) separando configuración, captura, extracción, acondicionamiento y renderizado; no altera la app móvil Android ni los contratos cliente-servidor. |
| **II. Código y documentación en español** | PASS | Todos los módulos (`configuracion.py`, `ejecutor.py`, `resultados.py`), funciones, mensajes de error y documentación se redactan en español. |
| **III. Pruebas antes de implementación** | PASS | Se definen pruebas unitarias, de integración y de regresión antes de implementar la lógica (`test_mediapipe_tester_*.py`), cubriendo funcionalidad, usabilidad (mensajes claros) y rendimiento (FPS/latencia). |
| **IV. Calidad, regresión y rendimiento** | PASS | Se exige compilación limpia (`compileall`), suite `pytest` completa en verde (actualizando pruebas de artefactos aislados eliminados por requisito) y reporte de FPS/latencia p95 en `ResultadoPruebaMediapipe`. |
| **V. Diseño trazable con UML** | PASS | Diagramas UML de componentes, despliegue y secuencia incluidos abajo en `plan.md`, con trazabilidad directa a `FR-001..FR-012` y `SC-001..SC-005`. |
| **Restricciones de privacidad** | PASS | Salidas por defecto en `out/mediapipe_tester/` (ignorado) y pruebas con clips sintéticos temporales o `test_videos/` (ignorado). |

## Diseño UML (Trazabilidad — Principio V)

### Diagrama de componentes

```mermaid
flowchart TD
    CLI["CLI: vision_pipeline mediapipe-tester (cli.py)"] --> CFG["mediapipe_tester/configuracion.py"]
    CLI --> EXE["mediapipe_tester/ejecutor.py"]
    CFG --> DSJSON["config/dataset.json (fuente única)"]
    CFG --> MODELS["config.py (LandmarksConfig, CropConfig, MaskConfig, FilterConfig)"]
    EXE --> CAP["capture.py (FrameSource)"]
    EXE --> COND["dataset/conditioning.py (orientación, crop, máscara, filtros)"]
    EXE --> MP["landmarks/ (MediaPipeLandmarker, LandmarkSmoother)"]
    EXE --> SK["render/skeleton.py (SkeletonRenderer + holistic_lsec.json)"]
    EXE --> WR["io/frame_writer.py (VideoFrameWriter)"]
    EXE --> MET["metrics.py (RunMetrics)"]
    EXE --> RES["mediapipe_tester/resultados.py (ResultadoPruebaMediapipe)"]
```

### Diagrama de despliegue

```mermaid
flowchart LR
    subgraph Host["Estación de trabajo local (Windows / Linux)"]
        subgraph Venv["Entorno Python (.venv-preprocesamiento recomendado o .venv con .[preprocesamiento,dev])"]
            CLI["CLI: python -m vision_pipeline mediapipe-tester"]
            TESTER["Submódulo vision_pipeline.mediapipe_tester"]
            MP["MediaPipe Tasks Holistic + OpenCV"]
            CLI --> TESTER --> MP
        end

        subgraph Inputs["Entradas locales"]
            CAM["Cámara local (dispositivo / índice 0..N)"]
            VID["Video grabado (test_videos/*.mp4, no versionado)"]
            CFG["config/dataset.json + config/skeleton/holistic_lsec.json"]
            MOD["models/holistic_landmarker.task (no versionado)"]
        end

        subgraph Outputs["Salidas locales"]
            WIN["Ventana GUI en tiempo real (modo cámara)"]
            OUT["out/mediapipe_tester/*_procesado.mp4 (no versionado)"]
        end

        CAM --> TESTER
        VID --> TESTER
        CFG --> TESTER
        MOD --> MP
        TESTER --> WIN
        TESTER --> OUT
    end
```

### Diagrama de secuencia (flujo por fotograma)

```mermaid
sequenceDiagram
    participant U as Usuario / CLI
    participant E as EjecutorMediapipeTester
    participant F as FrameSource
    participant C as Acondicionamiento (Crop/Filtros)
    participant M as MediaPipeLandmarker
    participant R as SkeletonRenderer
    participant S as Salida (Ventana o VideoFrameWriter)

    U->>E: ejecutar(SolicitudPruebaMediapipe)
    E->>E: Validar configuración, esqueleto y rutas (FR-007, FR-008)
    E->>F: start() (camera o file)
    loop Cada fotograma capturado
        F-->>E: CapturedFrame
        E->>C: encuadrar_sin_filtros(frame) [rotación + mirror + crop]
        C-->>E: fotograma_base
        E->>M: detect(resize(fotograma_base, analysis_size)) + smoothing
        M-->>E: landmarks (puede ser vacío — FR-009)
        alt Modo cámara en vivo (FR-004)
            E->>R: draw(fotograma_base, landmarks)
            E->>S: imshow("Mediapipe tester", fotograma)
        else Modo video grabado (FR-005, FR-006)
            E->>C: aplicar_filtros(fotograma_base, landmarks)
            C-->>E: fotograma_filtrado
            E->>R: draw(fotograma_filtrado, landmarks)
            E->>S: write(fotograma_filtrado)
        end
    end
    E->>F: stop() y liberar recursos
    E-->>U: ResultadoPruebaMediapipe (FR-010)
```

## Project Structure

### Documentation (this feature)

```text
specs/009-mediapipe-tester/
├── spec.md                              # Especificación funcional y aclaraciones
├── plan.md                              # Este plan de implementación
├── research.md                          # Auditoría de reutilización/eliminación y decisiones técnicas
├── data-model.md                        # Entidades y reglas de validación
├── quickstart.md                        # Escenarios ejecutables de validación
├── checklists/
│   └── requirements.md                  # Checklist de calidad de especificación
├── contracts/
│   └── mediapipe-tester-cli.md          # Contrato del subcomando CLI y limpieza de comandos aislados
└── tasks.md                             # Generado posteriormente por /speckit-tasks
```

### Source Code (`vision_pipeline/`)

```text
vision_pipeline/
├── README.md                            # MODIFICAR: documentar uso de mediapipe-tester y estrategia de .venv (.venv-preprocesamiento / .venv con .[preprocesamiento,dev])
├── config/
│   ├── dataset.json                     # Reutilizado como fuente única de configuración
│   ├── skeleton/
│   │   └── holistic_lsec.json           # Reutilizado como esqueleto por defecto
│   ├── [ELIMINAR] app.json              # Aislado del entrenamiento
│   └── [ELIMINAR] app_holistic.json     # Aislado del entrenamiento
├── benchmarks/
│   ├── benchmark_dataset.py             # Conservado (conectado a DatasetConfig/DatasetBuilder)
│   └── [ELIMINAR] benchmark_pipeline.py # Aislado del entrenamiento (usaba app.json/VideoPipeline)
├── src/vision_pipeline/
│   ├── cli.py                           # MODIFICAR: agregar `mediapipe-tester`, quitar `run`/`benchmark`, ajustar `validate-config`
│   ├── __init__.py                      # MODIFICAR: exponer API de mediapipe_tester y retirar VideoPipeline/AppConfig
│   ├── config.py                        # MODIFICAR: conservar modelos compartidos (SourceConfig, CropConfig, MaskConfig, LandmarksConfig, FilterConfig); retirar AppConfig, OutputConfig, RuntimeConfig, SkeletonRefConfig y load_config
│   ├── capture.py                       # REUTILIZAR sin cambios de contrato
│   ├── metrics.py                       # REUTILIZAR sin cambios de contrato
│   ├── records.py                       # CONSERVAR: reutilizado por dataset/analyzer.py (WorldPoint) y contrato FrameRecord
│   ├── io/
│   │   ├── __init__.py                  # MODIFICAR: retirar JsonlWriter
│   │   ├── frame_writer.py              # REUTILIZAR
│   │   └── [ELIMINAR] jsonl_writer.py   # Solo usado por pipeline.py
│   ├── dataset/
│   │   ├── config.py                    # REUTILIZAR
│   │   └── conditioning.py              # REUTILIZAR (exponer AcondicionadorGeometria para encuadre sin filtros)
│   ├── landmarks/                       # REUTILIZAR
│   ├── render/skeleton.py               # REUTILIZAR (SkeletonConfig y SkeletonRenderer)
│   ├── mediapipe_tester/                # NUEVO SUBMÓDULO
│   │   ├── __init__.py
│   │   ├── configuracion.py             # Carga/validación selectiva de config/dataset.json y solicitud
│   │   ├── resultados.py                # Dataclass/modelo ResultadoPruebaMediapipe
│   │   └── ejecutor.py                  # EjecutorMediapipeTester (cámara en vivo y video grabado)
│   └── [ELIMINAR] pipeline.py           # Reemplazado por mediapipe_tester/
└── tests/
    ├── test_mediapipe_tester_config.py  # NUEVO: validación de configuración compartida, exclusión de sampling/dataset y rutas
    ├── test_mediapipe_tester_video.py   # NUEVO: flujo de video grabado con filtros + esqueleto + sin keyframes/aumentación
    ├── test_mediapipe_tester_camara.py  # NUEVO: flujo de cámara en vivo sin filtros + encuadre del dataset + desconexión/sin persona
    ├── test_mediapipe_tester_cli.py     # NUEVO: contrato CLI, códigos de salida, tiempo de error < 3 s y ausencia de comandos aislados
    ├── test_config.py                   # ACTUALIZAR: retirar pruebas de app.json/app_holistic.json y SkeletonRefConfig
    ├── test_flujos_cli.py               # ACTUALIZAR: verificar comandos vigentes sin run/benchmark
    ├── test_landmarks_3d.py             # ACTUALIZAR: retirar prueba acoplada a VideoPipeline._landmark_records
    ├── test_clasificacion_rendimiento.py# ACTUALIZAR: retirar prueba acoplada a benchmarks/benchmark_pipeline.py
    └── test_records.py                  # CONSERVAR junto con records.py
```

**Structure Decision**: Se mantiene un único paquete Python en `vision_pipeline/src/vision_pipeline/`, incorporando el submódulo cohesivo `mediapipe_tester/` en español que reutiliza la infraestructura existente (`capture.py`, `metrics.py`, `records.py`, `io/frame_writer.py`, `dataset/conditioning.py`, `landmarks/`, `render/skeleton.py`) y elimina las piezas aisladas del flujo de entrenamiento (`app.json`, `app_holistic.json`, `pipeline.py`, `jsonl_writer.py`, `benchmark_pipeline.py`), retirando además `SkeletonRefConfig`, `AppConfig`, `OutputConfig`, `RuntimeConfig` y `load_config` de `config.py`. Al eliminar código durante la implementación se incluirá el trailer `Causa: requisito` en los commits conforme a `speckit-metricas`.

## Complexity Tracking

Sin violaciones a la Constitución; no se requieren excepciones arquitectónicas.
