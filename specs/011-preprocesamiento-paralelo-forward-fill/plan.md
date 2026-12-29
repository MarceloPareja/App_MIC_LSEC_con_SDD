# Implementation Plan: Optimización paralela y relleno temporal (`forward_fill`) en preprocesamiento

**Branch**: `011-preprocesamiento-paralelo-forward-fill` | **Date**: 2026-12-28 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/011-preprocesamiento-paralelo-forward-fill/spec.md` + requisito explícito del usuario de establecer un umbral seguro de recursos (RAM y CPU) para la paralelización.

## Summary

Acelerar la etapa 1 de preprocesamiento (`vision_pipeline`) mediante paralelización multiproceso de CPU a nivel de muestra (homóloga a la etapa de aumentación) con límites seguros de uso de CPU y RAM disponible para evitar saturación de memoria o CPU en lotes grandes (como los 910 videos de `dataset_limpio`), e incorporar la opción configurable `forward_fill` (desactivada por defecto) que completa keypoints individuales o grupos anatómicos faltantes/de baja confianza sobre los 10–15 keyframes seleccionados copiando desde el keyframe anterior más reciente de la misma muestra sin romper el esquema `1.1` ni la transición hacia la etapa de aumentación.

## Technical Context

**Language/Version**: Python 3.11–3.13 (entorno aislado de etapa `preprocesamiento` dentro de `vision_pipeline/`)  
**Primary Dependencies**: `pydantic`, `numpy`, `opencv-python` / `opencv-contrib-python`, `mediapipe` + biblioteca estándar (`concurrent.futures`, `ctypes`, `os`, `math`); cero dependencias externas nuevas.  
**Storage**: Sistema de archivos local (`dataset_out/` con reemplazo atómico desde directorio temporal hermano, `index.csv`, `summary.json`, `manifest.json`, `keypoints.json`, `metadata.json`, `frames/`, `processed.mp4`).  
**Testing**: `pytest` (pruebas unitarias puras sin MediaPipe/cv2 para `forward_fill` y cálculo de recursos + pruebas de integración/equivalencia serie vs paralelo y regresión en `vision_pipeline/tests/`).  
**Target Platform**: Windows 10/11 (principal) y Linux (compatible en consulta de RAM `/proc/meminfo` y `ProcessPoolExecutor`).  
**Project Type**: Paquete Python CLI + pipeline local en etapas (`vision_pipeline/`).  
**Performance Goals**: Reducción de al menos 40% en tiempo total de preprocesamiento en equipos con ≥ 4 núcleos y lotes de ≥ 8 videos (`SC-001`); métricas de latencia por muestra y tasa efectiva registradas en `manifest.json` (`FR-014`).  
**Constraints**:
- Límite seguro de recursos: `max_uso_cpu` (default `0.75`), `max_workers_auto` (default `4`), `ram_por_worker_mb` (default `768`), `ram_libre_reserva_mb` (default `2048`), y `cv2.setNumThreads(1)` + `OMP/OPENBLAS/MKL_NUM_THREADS=1` en workers paralelos.
- Esquema `Keypoint3D` / `FrameKeypoints` 1.1 intacto (`extra="forbid"`, `FR-012`).
- Compatibilidad 100% hacia atrás: `forward_fill` desactivado por defecto y `workers=1` por defecto en `DatasetBuilder.build` (`SC-003`).
- Política de fallos: completar el lote paralelo, recopilar todos los fallos y abortar sin reemplazar `dataset_out` (`FR-004`).

**Scale/Scope**: Lotes de hasta ~1,000 videos `.mp4` (ej. `dataset_limpio`: 910 videos, 10–15 keyframes por muestra, 4 grupos anatómicos Holistic).

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- **I. Arquitectura cliente-servidor y MVC**: **PASS** — La funcionalidad opera exclusivamente en la etapa 1 de preprocesamiento del pipeline local (`vision_pipeline`), preservando los contratos y límites claros con aumentación, entrenamiento e inferencia.
- **II. Código y documentación en español**: **PASS** — Todos los nuevos módulos, clases, funciones, parámetros de configuración, mensajes de error y documentos (`research.md`, `data-model.md`, `quickstart.md`, `contracts/`) están en español.
- **III. Pruebas antes de implementación**: **PASS** — El plan exige crear las pruebas unitarias, de contrato, de equivalencia serie/paralelo y de rendimiento antes de implementar los cambios en `src/`.
- **IV. Calidad, regresión y rendimiento**: **PASS** — Se validan pruebas de regresión (`forward_fill` desactivado, `workers=1`), compilación (`python -m compileall -q src tests`), medición de latencia media/p95 y tasa efectiva de procesamiento con condiciones documentadas en `manifest.json`.
- **V. Diseño trazable con UML**: **PASS** — Se documenta diagrama UML de flujo y componentes en [data-model.md](./data-model.md) y diagrama de secuencia abajo, trazables a `FR-001`..`FR-014`.
- **Privacidad y Git**: **PASS** — Todas las pruebas usan fixtures sintéticos; se verificará que `dataset_limpio/` esté ignorado en `.gitignore`.

*Re-evaluación post-diseño (Fase 1)*: **PASS** sin violaciones ni desviaciones.

## Diagrama UML de secuencia (ejecución paralela + `forward_fill`)

```mermaid
sequenceDiagram
    actor Usuario
    participant Etapa1 as etapas/preprocesamiento.py
    participant Rec as dataset/recursos.py
    participant Builder as dataset/builder.py
    participant Pool as ProcessPoolExecutor (N workers)
    participant FF as dataset/forward_fill.py
    participant Tx as transaccion_etapa

    Usuario->>Etapa1: ejecutar_preprocesamiento(config)
    Etapa1->>Tx: abrir bloqueo + dir temporal
    Etapa1->>Rec: resolver_plan_recursos(workers, recursos, total_muestras)
    Rec-->>Etapa1: PlanRecursosPreprocesamiento (workers_efectivos, limite)
    Etapa1->>Builder: build(..., workers=workers_efectivos, forward_fill=...)
    alt workers_efectivos == 1
        Builder->>Builder: procesar muestras en serie + aplicar_forward_fill
    else workers_efectivos > 1
        Builder->>Pool: inicializar workers (cv2 threads=1) y despachar muestras
        loop Por cada muestra (aislada)
            Pool->>Pool: VideoAnalyzer.analyze + select_frames
            Pool->>FF: aplicar_forward_fill(frames, umbral)
            FF-->>Pool: frames_completados + ResumenForwardFill
            Pool->>Pool: escribir paquete en dir temporal/muestra
        end
        Pool-->>Builder: resultados de todas las muestras (éxitos y fallos)
    end
    Builder-->>Etapa1: BuildResult (orden determinista + latencias + resumen_ff)
    alt Existen muestras fallidas
        Etapa1->>Tx: lanzar ErrorEtapa(muestra_fallida) -> descartar temporal
    else Lote válido
        Etapa1->>Tx: escribir manifest.json (recursos, forward_fill, rendimiento) y promover atómicamente
    end
```

## Project Structure

### Documentation (this feature)

```text
specs/011-preprocesamiento-paralelo-forward-fill/
├── plan.md              # Este documento (/speckit-plan)
├── research.md          # Decisiones técnicas y límites de recursos (Fase 0)
├── data-model.md        # Entidades, invariantes y UML de componentes (Fase 1)
├── quickstart.md        # Guía ejecutable de validación (Fase 1)
├── contracts/
│   └── preprocesamiento-config.schema.json
├── checklists/
│   └── requirements.md
└── tasks.md             # Pendiente (/speckit-tasks)
```

### Source Code (repository root)

```text
vision_pipeline/
├── config/
│   └── etapas.json                                  # Extender sección preprocesamiento (defaults retrocompatibles)
├── src/vision_pipeline/
│   ├── dataset/
│   │   ├── forward_fill.py                          # [NUEVO] Lógica pura de forward_fill + ResumenForwardFill
│   │   ├── recursos.py                              # [NUEVO] Cálculo portable de RAM/CPU y PlanRecursosPreprocesamiento
│   │   ├── builder.py                               # [EDITAR] Soporte paralelo (ProcessPoolExecutor), forward_fill y latencias
│   │   └── __init__.py                              # [EDITAR] Exportar utilidades si aplica
│   └── etapas/
│       ├── configuracion.py                         # [EDITAR] RecursosPreprocesamientoConfig, ForwardFillConfig, workers
│       ├── preprocesamiento.py                      # [EDITAR] Integrar plan de recursos, forward_fill, métricas y manifest
│       └── comun.py                                 # [EDITAR] Soporte opcional duracion_total_ms y condiciones extra en rendimiento
└── tests/
    ├── test_forward_fill.py                         # [NUEVO] Pruebas unitarias exhaustivas de forward_fill (Q1:A, Q2:B, Clarify Q1:A)
    ├── test_preprocesamiento_recursos.py            # [NUEVO] Pruebas unitarias de límites seguros de CPU/RAM y validación config
    └── test_preprocesamiento_paralelo.py            # [NUEVO] Equivalencia serie vs paralelo, fallos en lote, manifest y rendimiento
```

**Structure Decision**: Se mantiene la arquitectura modular existente de `vision_pipeline/` separando la lógica pura (`dataset/forward_fill.py`, `dataset/recursos.py`) de la orquestación (`dataset/builder.py`, `etapas/preprocesamiento.py`), lo que permite probar de forma rápida y determinista sin dependencias pesadas y conservar intactos los cuatro entornos aislados de `008-pipeline-cuatro-etapas`.

## Complexity Tracking

No existen violaciones a la constitución que requieran justificación.
