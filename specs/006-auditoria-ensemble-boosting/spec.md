# Feature Specification: Auditoría de modelos 002 vs vision_pipeline y verificación del ensamble boosting

**Feature Branch**: `006-auditoria-ensemble-boosting`

**Created**: 2026-12-26

**Status**: Draft

**Input**: User description: "Revisar qué de diferente tienen los modelos en 002 y en vision_pipeline, y qué es similar, para poder revisar si está realizada la técnica de ensamble de boosting para el procesamiento paralelo LSTM + convolucional + softmax y que está igual. Generar el plan y mantener las métricas de speckit."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Inventario comparativo de modelos 002 vs vision_pipeline (Priority: P1)

Como responsable técnico quiero un inventario que compare los modelos de `002-modelo-lstm` y de `vision_pipeline` para saber qué aporta cada componente, qué tienen en común y qué los diferencia antes de decidir cambios de arquitectura.

**Why this priority**: Sin inventario no se puede evaluar si la técnica solicitada existe ni dónde debería implementarse.

**Independent Test**: Ejecutar la auditoría y verificar que el informe lista todos los modelos de ambos componentes con tablas de similitudes, diferencias y referencias a archivo/línea.

**Acceptance Scenarios**:

1. **Given** el repositorio en la rama 006, **When** se consulta el informe de auditoría, **Then** incluye inventario de modelos de `002-modelo-lstm` y de `vision_pipeline` con rol, tipo, entrenamiento, entradas y salidas.
2. **Given** el inventario, **When** se compara 002 con vision_pipeline, **Then** el informe distingue explícitamente similitudes y diferencias con evidencia verificable.

---

### User Story 2 - Verificación de la técnica de ensamble de boosting (Priority: P2)

Como responsable técnico quiero una matriz de conformidad que responda si está implementado el ensamble de boosting para el procesamiento paralelo LSTM + convolucional + softmax, con veredicto claro y brechas.

**Why this priority**: Permite decidir si el modelo actual cumple la propuesta arquitectónica o si se requiere una iteración de implementación.

**Independent Test**: Revisar la matriz de conformidad y el veredicto; cada criterio de boosting y de procesamiento paralelo tiene evidencia y estado.

**Acceptance Scenarios**:

1. **Given** el código de `002-modelo-lstm/src/modelo_lstm/model.py`, **When** se evalúa contra los criterios de boosting, **Then** la matriz indica qué criterios cumple, cuáles no y por qué.
2. **Given** la matriz, **When** se emite el veredicto, **Then** se concluye si la técnica está implementada, parcialmente implementada o ausente, con citas a archivos y líneas.

---

### User Story 3 - Plan de remediación y seguimiento (Priority: P3)

Como responsable de proyecto quiero un plan de remediación priorizado con tareas y puntos SDD para convertir la brecha en una siguiente iteración si el veredicto es que falta boosting.

**Why this priority**: Cierra la auditoría con acción concreta y métricas.

**Independent Test**: Consultar el plan y las tareas de la iteración 006; las brechas tienen tarea asociada y el tamaño en Puntos de Tarea SDD está registrado.

**Acceptance Scenarios**:

1. **Given** una brecha de implementación, **When** se consulta `plan.md`, **Then** existe una fase de remediación con alcance y contratos propuestos.
2. **Given** las tareas de la iteración, **When** se ejecuta `puntos.ps1`, **Then** se genera `puntos-tarea.csv` con la línea base de puntos.

---

### Edge Cases

- `vision_pipeline` no contiene un modelo neuronal LSEC: el informe debe decirlo explícitamente y no confundir contratos Pydantic con modelos de clasificación.
- Si un modelo se descarga externamente (MediaPipe), se registra como modelo preentrenado no entrenado por el proyecto.
- Si la propuesta arquitectónica menciona "neuronas en paralelo" sin definir boosting, se distingue "procesamiento paralelo de ramas" de "ensamble de boosting".

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: El sistema MUST producir un informe de auditoría en `specs/006-auditoria-ensemble-boosting/audit-002-vs-vision-pipeline.md`.
- **FR-002**: El informe MUST inventariar los modelos y contratos de `002-modelo-lstm` y `vision_pipeline`, indicando archivo y propósito.
- **FR-003**: El informe MUST incluir una tabla de similitudes y diferencias entre ambos componentes.
- **FR-004**: El informe MUST evaluar la presencia de los componentes de ensamble de boosting: estimadores base independientes, reponderación de errores/residuos, combinación ponderada y pesos registrados.
- **FR-005**: El informe MUST evaluar los componentes de procesamiento paralelo LSTM + convolucional + softmax y su correspondencia con la propuesta arquitectónica.
- **FR-006**: El informe MUST emitir un veredicto explícito y una matriz de conformidad con evidencia de archivo y línea.
- **FR-007**: El plan MUST incluir un plan de remediación si existen brechas.
- **FR-008**: La iteración MUST registrar las métricas SDD (sesiones, factores, tareas y puntos) mediante la extensión `metricas`.

### Key Entities

- **Hallazgo de auditoría**: observación con evidencia, componente afectado y estado de conformidad.
- **Modelo inventariado**: componente de `002-modelo-lstm` o `vision_pipeline` con rol, tipo y entrenamiento.
- **Matriz de conformidad**: criterio de boosting/paralelismo con estado (`cumple`, `parcial`, `no cumple`) y evidencia.
- **Brecha**: diferencia entre la propuesta y la implementación, con remediación propuesta.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: El informe cubre el 100 % de los modelos y contratos relevantes de ambos componentes.
- **SC-002**: El 100 % de los criterios de boosting y paralelismo de la matriz tiene estado y evidencia.
- **SC-003**: El veredicto responde de forma binaria y justificada si el ensamble de boosting está implementado.
- **SC-004**: El 100 % de las brechas identificadas tiene una tarea o recomendación asociada.
- **SC-005**: Las métricas de la iteración quedan registradas por fase en `metricas/sesiones/` con horas humanas y de agente.

## Assumptions

- La auditoría es documental y de solo lectura sobre el código existente; no modifica el modelo 002 ni `vision_pipeline`.
- La implementación de un ensamble de boosting real, si falta, se planifica como remediación y no se ejecuta en esta iteración.
- "Modelos" incluye tanto redes neuronales como contratos de datos y modelos preentrenados de MediaPipe.
