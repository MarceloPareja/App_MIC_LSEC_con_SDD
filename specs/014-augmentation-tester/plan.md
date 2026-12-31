# Plan de Implementación: Probador Visual de Aumentación (`augmentation_tester`)

**Branch**: `feature/013-bistream-mobilnet-lstm` | **Date**: 2026-12-31 | **Spec**: [spec.md](file:///c:/Users/marpa/Documents/App_MIC_LSEC_con_SDD/specs/014-augmentation-tester/spec.md)

**Input**: Feature specification from `/specs/014-augmentation-tester/spec.md` + indicación del usuario: consumir exactamente las mismas transformaciones que usa la aumentación *on-the-fly* y soportar nuevas transformaciones con mínimo o nulo cambio en el módulo probador.

## Summary

Se implementará el módulo `augmentation_tester` dentro de `002-modelo-lstm` junto con una refactorización mínima y retrocompatible de `src/modelo_lstm/aumentacion.py` hacia un **registro declarativo unificado de técnicas** (`REGISTRO_TECNICAS`). Cada técnica registrada declara su `alcance` (`imagen_y_keypoints`, `solo_imagen` o `solo_keypoints`) y sus funciones exactas de transformación. Tanto el entrenamiento *on-the-fly* (`aplicar_pool_aleatorio` / `aplicar_pool_aleatorio_tensor`) como `augmentation_tester` consumirán exclusivamente este registro, de modo que agregar una transformación nueva en `aumentacion.py` la habilitará automáticamente en el probador sin modificar `augmentation_tester.py`.

El probador aceptará videos de `dataset_out` mediante dos modos mutuamente excluyentes (rutas directas o catálogo `dataset_out` + `sample_id`), seleccionará automáticamente el frame con mayor confianza promedio sobre los 83 puntos LSEC, lo preprocesará al formato exacto del modelo (`224×224` escala de grises), aplicará individualmente cada técnica registrada habilitada y generará: imagen aumentada + composición lado a lado (para `imagen_y_keypoints` y referencia original), gráfico independiente sobre fondo blanco (para futuras técnicas `solo_keypoints`), o únicamente la imagen aumentada sin gráfico de keypoints (para `solo_imagen` como `cambio_contraste`), junto con un `resumen_aumentacion.json` validado por esquema.

## Technical Context

**Language/Version**: Python 3.11–3.13 (entorno actual de `002-modelo-lstm`)  
**Primary Dependencies**: `numpy`, `opencv-python` (`cv2`), `matplotlib` (backend `Agg`), `pydantic>=2.6`, `jsonschema` (tests) — cero dependencias nuevas respecto a `002-modelo-lstm/pyproject.toml`  
**Storage**: Archivos locales en disco (`dataset_out` de solo lectura; artefactos PNG y JSON en `002-modelo-lstm/out/augmentation_tester/<sample_id>/`, ignorado por `.gitignore`)  
**Testing**: `pytest` (unitarias, integración CLI, contrato JSON Schema y regresión de `test_aumentacion.py`), `python -m compileall -q src tests`  
**Target Platform**: Entorno local de desarrollo (Windows/Linux, ejecución headless con backend `Agg`)  
**Project Type**: Biblioteca Python + subcomando CLI dentro del paquete `modelo-lstm` (`002-modelo-lstm/`)  
**Performance Goals**: Ejecución completa sobre un video de 10–15 frames (selección + 5 técnicas + renderizado PNG) en < 10 s (objetivo interno < 3 s)  
**Constraints**: Reproducibilidad 100% determinista por semilla; salidas excluidas de Git por privacidad; código, mensajes y documentación en español (preservando el nombre `augmentation_tester`); cero duplicación de lógica de transformación  
**Scale/Scope**: 1 video por ejecución (10–15 frames, 83 keypoints LSEC por frame, N técnicas registradas)

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principio / Regla | Estado Pre-Diseño | Estado Post-Diseño | Evidencia / Cumplimiento |
|---|---|---|---|
| **I. Arquitectura cliente-servidor y MVC** | PASS | PASS | Herramienta de diagnóstico local del componente `002-modelo-lstm`; no altera contratos cliente-servidor ni la app móvil. |
| **II. Código y documentación en español** | PASS | PASS | Funciones internas, modelos Pydantic, mensajes de error, pruebas y documentación en español; se conserva `augmentation_tester` por requisito explícito del usuario y los nombres técnicos existentes del paquete. |
| **III. Pruebas antes de implementación** | PASS | PASS | Se definirán pruebas unitarias, de contrato (`resumen_augmentation_tester.schema.json`), de extensibilidad y de regresión antes de implementar el módulo. |
| **IV. Calidad, regresión y rendimiento** | PASS | PASS | Se mantiene 100% de retrocompatibilidad en `aumentacion.py` (regresión verificada con `test_aumentacion.py`), se valida compilación con `compileall`, se mide `duracion_seg` en el resumen (<10 s) y todos los errores recuperables son claros en español. |
| **V. Diseño trazable con UML** | PASS | PASS | Diagrama de componentes y flujo incluido abajo y diagrama de clases en [data-model.md](file:///c:/Users/marpa/Documents/App_MIC_LSEC_con_SDD/specs/014-augmentation-tester/data-model.md). |
| **Restricción de privacidad** | PASS | PASS | Salida por defecto bajo `out/augmentation_tester/` (ignorado en `.gitignore`); las pruebas automatizadas usarán únicamente datos sintéticos en `tmp_path`. |

Sin violaciones constitucionales.

## Diseño de Arquitectura y Flujo (UML)

### Diagrama de Componentes

```mermaid
flowchart LR
    CLI["cli.py / __main__<br/>(subcomando augmentation-tester)"] --> AT["augmentation_tester.py<br/>(selección, ejecución, render)"]
    AT --> REG["aumentacion.py<br/>(REGISTRO_TECNICAS + aplicar_tecnica)"]
    TRAIN["train.py / sequences.py<br/>(entrenamiento on-the-fly)"] --> REG
    AT --> DS["dataset.py<br/>(discover_samples, _parsear_grupos)"]
    AT --> PP["preprocessing.py<br/>(confianza_efectiva, _nombre_canonico)"]
    AT --> CFG["config.py<br/>(TrainConfig, ConfiguracionAumentacion)"]
    AT --> OUT["out/augmentation_tester/<sample_id>/<br/>(PNGs + resumen_aumentacion.json)"]
```

### Diagrama de Secuencia

```mermaid
sequenceDiagram
    actor U as Usuario / CLI
    participant AT as augmentation_tester
    participant DS as dataset / preprocessing
    participant REG as aumentacion (REGISTRO_TECNICAS)
    participant FS as Disco (out/)

    U->>AT: ejecutar_prueba_aumentacion(config)
    AT->>DS: cargar_muestra_entrada (directo o catálogo)
    DS-->>AT: sample_id, frames[FrameRecord]
    AT->>DS: calcular_confianza_frame (83 pts LSEC) por frame
    AT->>AT: seleccionar_mejor_frame (máx confianza, desempate min index)
    AT->>AT: preprocesar frame a gris uint8 (image_size)
    AT->>FS: guardar original_frame.png y original_comparacion.png
    loop Por cada técnica en config.aumentacion.tecnicas
        AT->>REG: aplicar_tecnica(tecnica, frame_uint8, grupos, config, sub_semilla)
        REG-->>AT: img_aug, grupos_aug, DefinicionTecnica(alcance)
        alt alcance == "imagen_y_keypoints"
            AT->>FS: guardar <tecnica>_frame.png y <tecnica>_comparacion.png
        else alcance == "solo_keypoints"
            AT->>FS: guardar <tecnica>_keypoints.png
        else alcance == "solo_imagen"
            AT->>FS: guardar <tecnica>_frame.png (sin plot de keypoints)
        end
    end
    AT->>FS: guardar resumen_aumentacion.json
    AT-->>U: ResumenPruebaAumentacion
```

## Project Structure

### Documentation (this feature)

```text
specs/014-augmentation-tester/
├── plan.md                                      # Este archivo
├── research.md                                  # Decisiones técnicas y extensibilidad
├── data-model.md                                # Entidades, validaciones y UML de clases
├── quickstart.md                                # Guía de validación de punta a punta
├── contracts/
│   ├── augmentation_tester_cli.md               # Contrato CLI, API y layout de salida
│   └── resumen_augmentation_tester.schema.json  # JSON Schema del resumen
├── checklists/
│   └── requirements.md                          # Checklist de calidad de especificación
└── tasks.md                                     # Generado en fase /speckit-tasks
```

### Source Code (repository root)

```text
002-modelo-lstm/
├── src/modelo_lstm/
│   ├── aumentacion.py             # Refactorización mínima: REGISTRO_TECNICAS + DefinicionTecnica + aplicar_tecnica
│   ├── config.py                  # Sincronizar validación de técnicas con REGISTRO_TECNICAS
│   ├── augmentation_tester.py     # Nuevo módulo: carga, selección de frame, ejecución por registro y renderizado PNG
│   ├── cli.py                     # Nuevo subcomando `augmentation-tester`
│   └── __init__.py                # Exportar símbolos públicos si aplica
└── tests/
    ├── test_augmentation_tester.py # Nuevas pruebas unitarias, CLI, extensibilidad y rendimiento (<10s)
    ├── test_aumentacion.py         # Pruebas existentes + cobertura del registro unificado
    └── test_contracts.py           # Validación de resumen_aumentacion.json contra el schema
```

**Structure Decision**: Todo el código reside dentro del paquete existente `002-modelo-lstm/src/modelo_lstm/` y sus pruebas en `002-modelo-lstm/tests/`, sin crear subproyectos nuevos ni introducir dependencias externas.

## Complexity Tracking

No aplica: el diseño cumple todos los principios constitucionales sin excepciones ni complejidad adicional injustificada.
