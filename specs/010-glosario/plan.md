# Implementation Plan: Generador de oraciones coherentes desde glosas LSEC

**Branch**: `feature/010-glosario` | **Date**: 2026-12-28 | **Spec**: [spec.md](file:///c:/Users/gmlop/Desktop/ESPE/Octavo/GestionProyectosSoftware/Proyecto/App_MIC_LSEC_con_SDD/specs/010-glosario/spec.md)

**Input**: Feature specification from `/specs/010-glosario/spec.md`

## Summary

Desarrollar el paquete Python independiente `generador_oraciones/` que transforma las respuestas JSON producidas por los modelos entrenados (`002-modelo-lstm` y `vision_pipeline`) en oraciones coherentes en español, utilizando un diccionario léxico-gramatical completo de las **324 glosas** del dataset `dataset_podado.rar` (`309` de `lsec_lexical_level_1.0.0` + `16` de `LSecFruits_subset`, con solapamiento en `limon`/`LIMÓN`). El diseño implementa un motor morfosintáctico determinista offline con ventana de hasta 4 glosas, reinicio por cambio de contexto, reintento ante errores recuperables, contrato desacoplado `RefinadorOracion`, salida JSON validada por esquema (incluyendo compatibilidad con `inference-api.md` de la app móvil) y CLI reproducible con evaluación de rendimiento.

## Technical Context

**Language/Version**: Python 3.11–3.13 (entorno verificado: Python 3.13.5)

**Primary Dependencies**: `pydantic>=2.6,<3.0` (ya instalado: 2.14.1); desarrollo/pruebas: `pytest>=8.0` (8.4.2), `jsonschema>=4.0` (4.26.0). Sin dependencias pesadas (no requiere TensorFlow, OpenCV ni red).

**Storage**: Archivo JSON versionado en el paquete (`src/generador_oraciones/datos/diccionario_glosas.json`) y salida opcional a archivos JSON/JSONL en disco.

**Testing**: `pytest` con TDD estricto (pruebas de contrato, unidad, integración, ventana/contexto, CLI y rendimiento).

**Target Platform**: Estación local / servidor backend Python (Windows y Linux), 100 % offline.

**Project Type**: Paquete Python instalable + CLI (`generador_oraciones/`).

**Performance Goals**: Latencia p95 < 20 ms por oración en CPU local; tasa ≥ 200 oraciones/s en modo determinista offline.

**Constraints**: 100 % offline por defecto; código y documentación en español; cobertura del 100 % de las 324 glosas del dataset; límite de 4 glosas por ventana (RQF 3); sin datos personales ni videos versionados.

**Scale/Scope**: 324 glosas canónicas únicas, 4 formatos JSON de entrada soportados, 2 formatos JSON de salida (`canonico` y `movil`), 4 subcomandos CLI.

## Constitution Check

*GATE: Comprobación antes de investigación y tras diseño de Fase 1.*

| Principio | Estado | Cumplimiento en `010-glosario` |
|---|---|---|
| **I. Arquitectura cliente-servidor y MVC** | CUMPLE | Paquete backend desacoplado (`generador_oraciones/`) que separa adaptación de entrada, diccionario, motor morfosintáctico, refinador opcional y formato de respuesta compatible con el cliente móvil (`inference-api.md`). |
| **II. Código y documentación en español** | CUMPLE | Todos los módulos, clases, funciones, variables, pruebas, contratos y documentación se escriben en español (respetando solo campos literales exigidos por contratos externos como `prediction.schema.json` o `inference-api.md`). |
| **III. Pruebas antes de implementación** | CUMPLE | En `tasks.md` todas las pruebas de contrato, unidad, integración y rendimiento se escriben y se verifica que fallan antes de implementar los módulos de producción. |
| **IV. Calidad, regresión y rendimiento** | CUMPLE | Se compila con `python -m compileall`, se ejecutan pruebas propias y pruebas de regresión del repositorio, y se incluye `evaluar-rendimiento` con latencia media/p95, tasa y condiciones del entorno. |
| **V. Diseño trazable con UML** | CUMPLE | Se incluyen diagramas PlantUML de componentes (`componentes.puml`), despliegue (`despliegue.puml`) y secuencia (`flujo-oraciones.puml`) en `specs/010-glosario/diagrams/` enlazados a FR-001..FR-015. |
| **Restricción de glosario y privacidad** | CUMPLE | El módulo acumula palabras/conceptos interpretados, aplica reglas documentadas de sintaxis del español y utiliza únicamente metadatos léxicos y fixtures sintéticos (cero videos o datos personales). |

## Project Structure

### Documentation (this feature)

```text
specs/010-glosario/
├── spec.md                                   # Especificación funcional y escenarios
├── plan.md                                   # Este plan de implementación
├── research.md                               # Inventario de 324 glosas y decisiones técnicas
├── data-model.md                             # Entidades, invariantes y máquina de estados
├── quickstart.md                             # Guía de instalación, uso y verificación
├── checklists/
│   └── requirements.md                       # Lista de calidad de especificación
├── contracts/
│   ├── diccionario-glosas.schema.json        # Esquema JSON del diccionario (324 glosas)
│   ├── entrada-modelo.schema.json            # Esquema JSON de entradas de modelo aceptadas
│   ├── oracion-salida.schema.json            # Esquema JSON de salida canónica RQF 3
│   └── cli.md                                # Contrato de CLI
├── diagrams/
│   ├── componentes.puml                      # Diagrama UML de componentes
│   ├── despliegue.puml                       # Diagrama UML de despliegue
│   └── flujo-oraciones.puml                  # Diagrama UML de secuencia del flujo
├── tasks.md                                  # Lista de tareas (Fase tareas)
└── puntos-tarea.csv                          # Línea base de Puntos de Tarea SDD (PTS)
```

### Source Code (repository root)

```text
generador_oraciones/
├── pyproject.toml
├── README.md
├── src/
│   └── generador_oraciones/
│       ├── __init__.py                       # API pública del paquete
│       ├── __main__.py                       # Punto de entrada python -m generador_oraciones
│       ├── modelos.py                        # Modelos Pydantic v2 y excepciones de dominio
│       ├── diccionario.py                    # Normalización, carga y validación de las 324 glosas
│       ├── adaptadores.py                    # Adaptadores para 002-modelo-lstm, vision_pipeline y canónico
│       ├── morfologia.py                     # Conjugación, artículos, plurales, concordancia, puntuación
│       ├── sintaxis.py                       # Planificador sintáctico LSEC -> español (SVO, tiempos, negación)
│       ├── refinador.py                      # Protocolo RefinadorOracion y RefinadorNulo offline
│       ├── motor.py                          # GeneradorOraciones, VentanaOracion, reintentos y rendimiento
│       ├── formato_salida.py                 # Serialización canónica (RQF 3) y móvil (inference-api.md)
│       ├── cli.py                            # Subcomandos generar, validar-diccionario, listar-glosas, evaluar-rendimiento
│       └── datos/
│           └── diccionario_glosas.json       # Diccionario léxico-gramatical curado de las 324 glosas
└── tests/
    ├── conftest.py                           # Fixtures sintéticos y carga de esquemas JSON
    ├── test_contratos.py                     # Validación JSON Schema de diccionario, entradas y salidas
    ├── test_diccionario.py                   # Cobertura 324/324, normalización de tildes/+/(1h) y alias
    ├── test_adaptadores.py                   # Adaptación de 002-modelo-lstm, vision_pipeline, lotes y JSONL
    ├── test_morfologia_sintaxis.py           # 40+ escenarios lingüísticos (frutas, compras, tiempos, negación, preguntas, compuestos)
    ├── test_ventana_y_resiliencia.py         # Límite 4 glosas, cambio de contexto, duplicados, reintento y respaldo
    ├── test_formato_movil.py                 # Conformidad con inference-api.md (/v1/translate)
    └── test_cli_y_rendimiento.py             # CLI extremo a extremo y benchmark p95 < 20 ms
```

**Structure Decision**: Se adopta un paquete Python independiente `generador_oraciones/` en la raíz de `App_MIC_LSEC_con_SDD/` (análogo a `002-modelo-lstm/` y `vision_pipeline/`) para evitar acoplarlo a TensorFlow o MediaPipe, mantener una instalación liviana y permitir su consumo directo desde cualquiera de los dos pipelines de inferencia o desde una futura capa API.

## Complexity Tracking

No existen violaciones a la constitución; no se requieren excepciones.
