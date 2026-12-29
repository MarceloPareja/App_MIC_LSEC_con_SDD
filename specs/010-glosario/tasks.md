# Tasks: Generador de oraciones coherentes desde glosas LSEC (`010-glosario`)

**Input**: Design documents from `/specs/010-glosario/`

**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/`, `diagrams/`

**Tests**: Obligatorias antes de implementación (Principio III de `.specify/memory/constitution.md` — TDD estricto).

**Organization**: Tareas agrupadas por fase y por historia de usuario (`US1`–`US4`) para permitir desarrollo y validación independientes.

## Phase 1: Setup (Infraestructura del paquete)

**Purpose**: Inicializar la estructura del paquete Python independiente `generador_oraciones/` y su entorno de pruebas.

- [ ] T001 Crear la estructura de carpetas de `generador_oraciones/` (`src/generador_oraciones/datos/`, `tests/`) y configurar `generador_oraciones/pyproject.toml` con dependencias `pydantic` y extras `dev` (`pytest`, `jsonschema`).
- [ ] T002 [P] Configurar `generador_oraciones/tests/conftest.py` con fixtures sintéticos de los 4 formatos JSON de entrada y cargadores de los esquemas de `specs/010-glosario/contracts/`.

---

## Phase 2: Foundational (Contratos base y modelos de dominio)

**Purpose**: Modelos de datos Pydantic v2, excepciones recuperables y diccionario completo de las 324 glosas del dataset.

- [ ] T003 [P] Escribir pruebas de contrato de esquemas JSON (`diccionario-glosas.schema.json`, `entrada-modelo.schema.json`, `oracion-salida.schema.json`) en `generador_oraciones/tests/test_contratos.py` (TDD: deben fallar inicialmente).
- [ ] T004 Implementar los modelos de dominio Pydantic v2 y excepciones en español (`EntradaDiccionario`, `GlosaDetectada`, `ConfiguracionGenerador`, `OracionGenerada`, `ErrorEntradaInvalida`, `ErrorRecuperableGeneracion`) en `generador_oraciones/src/generador_oraciones/modelos.py`.

**Checkpoint**: Modelos base y contratos de validación listos.

---

## Phase 3: User Story 2 - Diccionario de las 324 glosas y adaptadores multi-contrato (Priority: P1)

**Goal**: Garantizar cobertura del 100 % de las 324 glosas del dataset `dataset_podado.rar` y adaptación exacta desde todos los formatos JSON de respuesta del modelo (`002-modelo-lstm`, `vision_pipeline`, lotes y JSONL).

**Independent Test**: Ejecutar `pytest tests/test_diccionario.py tests/test_adaptadores.py` verificando cobertura 324/324, normalización de tildes/`+`/`(1h)` y adaptación sin pérdida de orden ni confianza.

### Tests for User Story 2 (TDD — escribir primero)

- [ ] T005 [P] [US2] Escribir pruebas de cobertura 324/324, normalización de variantes (`LIMÓN`, `TOMATE_DE_ÁRBOL`, `ACTUAR+AGENTE`, `BARATO+(1h)MÁS`, `AH,CLARO`) y validación del diccionario en `generador_oraciones/tests/test_diccionario.py`.
- [ ] T006 [P] [US2] Escribir pruebas de adaptación para `002-modelo-lstm`, `vision_pipeline` individual, lote `resultados.json`, JSONL en streaming y manejo de JSON inválido en `generador_oraciones/tests/test_adaptadores.py`.

### Implementation for User Story 2

- [ ] T007 [US2] Construir el diccionario léxico-gramatical versionado de las 324 glosas del dataset (`309` léxicas + `16` frutas, consolidando `limon`/`LIMÓN`) en `generador_oraciones/src/generador_oraciones/datos/diccionario_glosas.json`.
- [ ] T008 [US2] Implementar normalización, carga, búsqueda por alias y validación contra esquema del diccionario en `generador_oraciones/src/generador_oraciones/diccionario.py`.
- [ ] T009 [US2] Implementar adaptadores con autodetección de contrato, ordenamiento temporal y extracción de alternativas `top3` en `generador_oraciones/src/generador_oraciones/adaptadores.py`.

**Checkpoint**: Diccionario 324/324 y adaptadores verificados en verde.

---

## Phase 4: User Story 1 - Motor morfosintáctico determinista de oraciones coherentes (Priority: P1) 🎯 MVP

**Goal**: Transformar secuencias de 1 a 4 glosas normalizadas en oraciones coherentes en español con expansión de compuestos, tiempos verbales, negación, interrogación, concordancia y puntuación.

**Independent Test**: Ejecutar `pytest tests/test_morfologia_sintaxis.py` sobre ≥40 escenarios lingüísticos verificando oraciones naturales sin artefactos crudos y esquema JSON válido.

### Tests for User Story 1 (TDD — escribir primero)

- [ ] T010 [P] [US1] Escribir suite de ≥40 escenarios lingüísticos (glosas individuales, pares, 3–4 glosas, frutas, compras, pasado/futuro, negación, preguntas, compuestos, glosas desconocidas y ruidosas) en `generador_oraciones/tests/test_morfologia_sintaxis.py`.

### Implementation for User Story 1

- [ ] T011 [P] [US1] Implementar realizador morfológico en español (artículos, pluralización regular/irregular, concordancia de adjetivos, contracciones `al`/`del`, conjugación verbal presente/pasado/futuro/reflexiva y puntuación) en `generador_oraciones/src/generador_oraciones/morfologia.py`.
- [ ] T012 [US1] Implementar planificador sintáctico LSEC→español (expansión de compuestos, detección de tiempo, negación, interrogación, reordenamiento SVO y composición de frases hechas) en `generador_oraciones/src/generador_oraciones/sintaxis.py`.

**Checkpoint**: Motor determinista genera oraciones coherentes en todos los escenarios MVP.

---

## Phase 5: User Story 3 - Ventana de 4 glosas, cambio de contexto, reintentos y contrato móvil (Priority: P2)

**Goal**: Implementar la máquina de estados `VentanaOracion` (límite 4 glosas, deduplicación, reinicio por cambio de contexto), el protocolo `RefinadorOracion` con reintento/respaldo y la serialización compatible con `inference-api.md`.

**Independent Test**: Ejecutar `pytest tests/test_ventana_y_resiliencia.py tests/test_formato_movil.py`.

### Tests for User Story 3 (TDD — escribir primero)

- [ ] T013 [P] [US3] Escribir pruebas de ventana de 4 glosas, deduplicación consecutiva, reinicio por pausa o cambio de contexto, reintentos ante error recuperable y respaldo determinista en `generador_oraciones/tests/test_ventana_y_resiliencia.py`.
- [ ] T014 [P] [US3] Escribir pruebas de conformidad del serializador móvil con `specs/001-app-movil-lsec/contracts/inference-api.md` (`ok`, `low_confidence`, `warnings`, `timing`) en `generador_oraciones/tests/test_formato_movil.py`.

### Implementation for User Story 3

- [ ] T015 [P] [US3] Implementar protocolo `RefinadorOracion` e implementación offline `RefinadorNulo` en `generador_oraciones/src/generador_oraciones/refinador.py`.
- [ ] T016 [US3] Implementar `GeneradorOraciones` (orquestación, filtrado de confianza, reintentos y métricas de latencia) y `VentanaOracion` en `generador_oraciones/src/generador_oraciones/motor.py`.
- [ ] T017 [P] [US3] Implementar serializadores de salida canónica RQF 3 y sobre compatible con app móvil (`inference-api.md`) en `generador_oraciones/src/generador_oraciones/formato_salida.py`.

**Checkpoint**: Resiliencia, ventana RQF 3 y contrato móvil en verde.

---

## Phase 6: User Story 4 - CLI, evaluación de rendimiento y documentación (Priority: P3)

**Goal**: Exponer la CLI completa (`generar`, `validar-diccionario`, `listar-glosas`, `evaluar-rendimiento`), verificar objetivo p95 < 20 ms y entregar documentación de operación en español.

**Independent Test**: Ejecutar `pytest tests/test_cli_y_rendimiento.py` y los comandos de `specs/010-glosario/quickstart.md`.

### Tests for User Story 4 (TDD — escribir primero)

- [ ] T018 [P] [US4] Escribir pruebas CLI extremo a extremo (`generar`, `validar-diccionario`, `listar-glosas`, `evaluar-rendimiento`) y validación de rendimiento p95 < 20 ms en `generador_oraciones/tests/test_cli_y_rendimiento.py`.

### Implementation for User Story 4

- [ ] T019 [US4] Implementar la interfaz CLI (`cli.py`), el punto de entrada `__main__.py` y las exportaciones públicas de `__init__.py` en `generador_oraciones/src/generador_oraciones/`.
- [ ] T020 [P] [US4] Redactar la documentación de instalación, uso, contratos y arquitectura en español en `generador_oraciones/README.md`.

---

## Phase 7: Polish, Regresión y Métricas SDD

**Purpose**: Verificación integral de compilación, regresión del repositorio, cumplimiento constitucional y cierre de métricas `speckit-metricas`.

- [ ] T021 Ejecutar `python -m compileall`, suite completa `pytest`, benchmark de rendimiento (`evaluar-rendimiento`) y pruebas de regresión existentes en `002-modelo-lstm/` y `vision_pipeline/`.
- [ ] T022 Cerrar la sesión de métricas de implementación, ejecutar `recolectar.ps1` y verificar la actualización de `metricas/salidas/` y `specs/010-glosario/puntos-tarea.csv`.
