# Implementation Plan: Auditoría de modelos 002 vs vision_pipeline y verificación del ensamble boosting

**Branch**: `006-auditoria-ensemble-boosting` | **Date**: 2026-12-26 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/006-auditoria-ensemble-boosting/spec.md`

## Summary

Producir una auditoría técnica reproducible que inventaría los modelos de `002-modelo-lstm` y
`vision_pipeline`, compara similitudes y diferencias, y evalúa mediante una matriz de conformidad si
está implementado un ensamble de boosting para el procesamiento paralelo LSTM + convolucional +
softmax. La salida principal es `audit-002-vs-vision-pipeline.md`; el código existente no se modifica.
Si la brecha existe, `plan.md` deja la remediación priorizada para una iteración posterior.

## Technical Context

**Language/Version**: Markdown + PowerShell 5.1; auditoría de código Python 3.11–3.13 existente.

**Primary Dependencies**: Sin dependencias nuevas. Se inspeccionan `tensorflow/keras`,
`pydantic`, `mediapipe` y los scripts de `.specify/extensions/metricas`.

**Storage**: Archivos del repositorio (`specs/006-auditoria-ensemble-boosting/`).

**Testing**: Verificación documental con `grep`/inspección de archivo y línea; pytest existente como
evidencia del comportamiento actual del modelo.

**Target Platform**: Repositorio local Windows/Linux.

**Project Type**: Documentación técnica / auditoría (no librería ni servicio).

**Performance Goals**: Auditoría ejecutable en minutos; sin entrenamiento ni inferencia.

**Constraints**: No modificar `002-modelo-lstm` ni `vision_pipeline`; mantener métricas SDD
(sesiones, factores, tareas y puntos) en cada fase.

**Scale/Scope**: ~30 archivos fuente relevantes de ambos componentes, 3 historias de usuario.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Gate | Evidence | Result |
|---|---|---|
| I. Reproducibilidad | Evidencia por archivo/línea; auditoría sin estado | PASS |
| II. Integridad y alcance | Solo lectura sobre el código existente; sin cambios de dataset/splits | PASS |
| III. Contratos versionados | Informe estructurado y matriz de conformidad | PASS |
| IV. Evaluación multicriterio | Matriz de criterios de boosting y paralelismo | PASS |
| V. Reutilización y offline | Reutiliza código y métricas existentes; sin red | PASS |

Sin violaciones.

## Project Structure

### Documentation (this feature)

```text
specs/006-auditoria-ensemble-boosting/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── audit-002-vs-vision-pipeline.md
├── contracts/
│   └── audit-finding.schema.json
├── checklists/
│   └── requirements.md
└── tasks.md
```

### Source Code (repository root)

```text
002-modelo-lstm/src/modelo_lstm/model.py        # evidencia: ramas ConvLSTM2D + CNN + softmax
002-modelo-lstm/src/modelo_lstm/train.py        # evidencia: entrenamiento end-to-end
002-modelo-lstm/src/modelo_lstm/glossary.py     # evidencia: value = bias, no peso de boosting
vision_pipeline/src/vision_pipeline/models.py   # evidencia: modelos MediaPipe
vision_pipeline/src/vision_pipeline/dataset/models.py  # evidencia: contratos Pydantic
plan sistema/propuesta_arquitectura.md          # requisito origen de paralelismo
specs/005-modelo-lstm/research.md               # decision D4 vigente
```

**Structure Decision**: La auditoría vive como documentación de la funcionalidad 006 y referencia,
sin copiar, los archivos de 002 y vision_pipeline.

## Implementation Phases

### Phase 0 — Research (`research.md`)

Definir los criterios de ensamble de boosting (estimadores base independientes, reponderación de
errores/residuos, combinación ponderada, pesos registrados) frente a los de procesamiento paralelo
(ramas paralelas, LSTM + convolución, softmax). Documentar qué se entiende por "modelo" en ambos
componentes.

### Phase 1 — Design & Contracts

1. `data-model.md`: hallazgo, modelo inventariado, criterio de conformidad y brecha.
2. `contracts/audit-finding.schema.json`: estructura mínima de cada hallazgo.
3. `quickstart.md`: pasos para reproducir la auditoría y revisar la matriz.
4. `audit-002-vs-vision-pipeline.md`: inventario, comparación, matriz y veredicto (tarea de
   implementación documental).

### Phase 2 — Implementation (`/speckit.implement`)

1. Inventariar archivos de modelos en 002 y vision_pipeline.
2. Redactar tabla comparativa similitudes/diferencias.
3. Evaluar los criterios de boosting y de procesamiento paralelo.
4. Emitir veredicto y brechas con remediación.
5. Verificar referencias y ejecutar `puntos.ps1` para la línea base.

## Data Flow

```text
002-modelo-lstm/*.py + vision_pipeline/*.py + plan sistema/*.md
  → inventario y citas archivo:línea
  → matriz de conformidad (boost/paralelismo)
  → veredicto + brechas
  → sección de remediación en el plan
  → sesiones y puntos en metricas/
```

## Key Technical Decisions

- Se distingue **paralelismo de ramas** (dos ramas ConvLSTM2D concatenadas) de **ensamble de
  boosting** (múltiples estimadores entrenados con reponderación y combinados ponderadamente).
- `vision_pipeline` aporta modelos MediaPipe y contratos de datos, no un clasificador LSEC.
- La auditoría no modifica el modelo; la remediación se propone como siguiente iteración.

## Risks & Mitigations

| Riesgo | Mitigación |
|---|---|
| Confundir contratos Pydantic con modelos neuronales | El informe separa "modelos neuronales", "modelos preentrenados" y "contratos de datos" |
| Código evolucione y citas queden obsoletas | Citar archivo y línea de la revisión actual `523c25d` |
| Métricas sin horas de agente | Registrar `-HorasAgente` medido en cada sesión |

## Remediation Plan (si el veredicto es ausente o parcial)

La auditoría concluye `boosting_implementado = false` y procesamiento paralelo `parcial`. La
remediación se propone como siguiente iteración (no ejecutada en 006):

1. **R1 — Contrato de ensamble**: definir `EnsembleConfig` (`n_estimators`, `algorithm`,
   `weights`, `combine`) y `schema_version` de corrida; extender `metrics.schema.json` con métricas
   por estimador y del ensamble.
2. **R2 — Estimadores base independientes**: factorizar `build_base_learner()` con la arquitectura
   LSTM+CNN+softmax actual; entrenar K instancias con semillas/pliegues distintos.
3. **R3 — Algoritmo de boosting**: implementar SAMME/AdaBoost.M1 con softmax o Gradient Boosting
   sobre logits; registrar reponderación y pesos aprendidos.
4. **R4 — Agregación y predicción**: combinar probabilidades con pesos; conservar compatibilidad con
   `predict` y `glosario.json`.
5. **R5 — Evaluación comparativa**: ablación ensamble vs. rama única vs. modelo 005 (macro-F1,
   precisión, top-3, BLEU) y registro de pesos.
6. **R6 — Verificación de la propuesta**: documentar la neurona personalizada con multiplicadores o
   formalizar la desviación aceptada (capas ConvLSTM2D estándar).
