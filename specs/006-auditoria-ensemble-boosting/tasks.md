# Tasks: Auditoría de modelos 002 vs vision_pipeline y verificación del ensamble boosting

**Input**: Design documents from `specs/006-auditoria-ensemble-boosting/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/

**Organization**: Tareas agrupadas por historia de usuario. La iteración es de auditoría documental:
no se modifica el código de `002-modelo-lstm` ni de `vision_pipeline`.

## Phase 1: Setup

- [x] T001 [P] Crear la estructura documental de `specs/006-auditoria-ensemble-boosting/` (`contracts/`, `checklists/`) según `plan.md`.

## Phase 2: Foundational

- [x] T002 Definir en `research.md` la distinción entre modelo neuronal, modelo preentrenado y contrato de datos, y los criterios de boosting y paralelismo.

## Phase 3: User Story 1 - Inventario comparativo (P1)

**Goal**: Inventariar modelos de 002 y vision_pipeline y comparar similitudes/diferencias.

- [x] T003 [P] [US1] Inventariar los modelos y contratos de `002-modelo-lstm` con archivo y propósito en `audit-002-vs-vision-pipeline.md`.
- [x] T004 [P] [US1] Inventariar los modelos y contratos de `vision_pipeline` con archivo y propósito en `audit-002-vs-vision-pipeline.md`.
- [x] T005 [US1] Redactar la tabla de similitudes y diferencias entre 002 y vision_pipeline en `audit-002-vs-vision-pipeline.md`.

## Phase 4: User Story 2 - Verificación del ensamble boosting (P2)

**Goal**: Evaluar la técnica de ensamble de boosting y el proceso paralelo LSTM + convolucional + softmax.

- [x] T006 [US2] Construir la matriz de conformidad de boosting (estimadores base, reponderación, combinación ponderada, pesos, comparación) con evidencia en `audit-002-vs-vision-pipeline.md`.
- [x] T007 [US2] Construir la matriz de conformidad del procesamiento paralelo LSTM + convolucional + softmax y su correspondencia con `plan sistema/propuesta_arquitectura.md` en `audit-002-vs-vision-pipeline.md`.
- [x] T008 [US2] Emitir el veredicto y listar las brechas con severidad en `audit-002-vs-vision-pipeline.md`.

## Phase 5: User Story 3 - Remediación y seguimiento (P3)

**Goal**: Dejar la remediación priorizada y las métricas de la iteración.

- [x] T009 [US3] Agregar la sección de remediación priorizada en `specs/006-auditoria-ensemble-boosting/plan.md` cuando el veredicto sea ausente o parcial.
- [x] T010 [US3] Verificar todas las referencias archivo:línea y la ausencia de boosting con búsquedas reproducibles.

## Phase 6: Polish

- [x] T011 [P] Crear la checklist de requisitos en `specs/006-auditoria-ensemble-boosting/checklists/requirements.md`.
- [x] T012 Registrar las sesiones de métricas de la iteración con horas humanas y de agente y fijar los Puntos de Tarea SDD.

## Dependencies

- T001 antes de T003–T011.
- T002 antes de T006–T008.
- T003 y T004 antes de T005.
- T006–T008 antes de T009.
- T010 y T011 antes de T012.
