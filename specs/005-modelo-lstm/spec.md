# Feature Specification: Modelo LSTM–CNN para interpretación LSEC

**Feature Branch**: `005-modelo-lstm`

**Created**: 2026-12-11

**Status**: Draft

**Input**: User description: "Construir en `002-modelo-lstm` un paquete Python que entrene un modelo híbrido ConvLSTM2D → CNN → softmax usando el dataset filtrado de `vision_pipeline` (`dataset_out`, variante `uniform`, subsets `lexical_level` y `fruits_subset`), manteniendo un `glosario.json` con nombre y valor aprendido por palabra actualizado durante el entrenamiento, con CLI de `train`/`evaluate`/`predict`, splits sin fuga y métricas reproducibles. Además de precisión, evaluar con BLEU qué tan cercana es la interpretación a la referencia real en el contexto de las muestras de prueba."

## Clarifications

### Session 2026-12-11

- Q: ¿Cómo se agrupa el contexto para el BLEU contextual? → A: con un `contexts.json` opcional que mapea `sample_id → context_id`; si no existe, se agrupa por `subset` y siempre se reporta además el BLEU por muestra.
- Q: ¿Qué fuente define el split de entrenamiento/validación/prueba? → A: `metadata.split` cuando existe; si no, split 70/15/15 estratificado por clase y agrupado por `sample_id`.
- Q: ¿Qué nombre usa el glosario y cómo se valida contra el modelo? → A: `name` es el `class_label` legible e `index` es el orden estable de clases; la validación exige correspondencia exacta por `index` y `name`.
- Q: ¿De qué checkpoint sale el glosario final? → A: del mejor checkpoint según macro-F1 de validación; los snapshots por época solo se escriben si se activan explícitamente.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Entrenar el modelo y generar el glosario (Priority: P1)

Como responsable del modelo, quiero entrenar el modelo híbrido con el paquete de imágenes ya filtradas para obtener un modelo guardado y un glosario JSON con el valor aprendido de cada palabra.

**Why this priority**: Es el núcleo de la funcionalidad; sin modelo ni glosario no existe nada que evaluar ni usar.

**Independent Test**: Ejecutar `train` sobre el fixture sintético (2 clases, 2 muestras, 10 frames) y verificar que se generan el modelo entrenado, el historial, el glosario, el split, la configuración de la corrida y las métricas, y que el glosario tiene una entrada por clase.

**Acceptance Scenarios**:

1. **Given** un `dataset_out` válido con variante `uniform`, **When** se ejecuta `train`, **Then** el entrenamiento termina sin errores y escribe todos los artefactos de la corrida.
2. **Given** un glosario generado, **When** se valida contra las clases del modelo, **Then** cada clase tiene exactamente una entrada con `name` y `value` finitos.
3. **Given** dos ejecuciones con la misma semilla y configuración, **When** se comparan sus métricas, **Then** la diferencia de macro-F1 es menor al 1 %.

---

### User Story 2 - Evaluar precisión y cercanía contextual con BLEU (Priority: P2)

Como evaluador, quiero medir la precisión por clase y el BLEU de las interpretaciones sobre el conjunto de prueba para saber si el modelo no solo acierta la clase, sino que su interpretación es cercana a la referencia real.

**Why this priority**: Permite decidir si el modelo es utilizable y comparar versiones; sin evaluación no hay control de calidad.

**Independent Test**: Ejecutar `evaluate` sobre el split de prueba y verificar que `metrics.json` incluye accuracy, precisión, recall, macro-F1, top-3, BLEU-1 a BLEU-4 por muestra y de corpus, reporte por clase y matriz de confusión.

**Acceptance Scenarios**:

1. **Given** un modelo entrenado y el split de prueba, **When** se ejecuta `evaluate`, **Then** se reportan precisión, macro-F1 y BLEU-1 a BLEU-4 con suavizado.
2. **Given** muestras de prueba con un identificador de contexto, **When** se evalúa en modo contextual, **Then** el BLEU se calcula sobre la secuencia de interpretaciones agrupadas por contexto y se reporta junto al BLEU por muestra.
3. **Given** una clase con muy pocas muestras, **When** se evalúa, **Then** sus métricas y su BLEU se reportan por separado y se advierte sobre la baja representatividad.

---

### User Story 3 - Predecir una muestra individual (Priority: P3)

Como desarrollador, quiero ejecutar una predicción sobre una muestra del dataset para verificar el modelo y consultar el valor de la palabra en el glosario.

**Why this priority**: Facilita pruebas manuales e integración futura con la app, sin bloquear el entrenamiento ni la evaluación.

**Independent Test**: Ejecutar `predict` con un modelo y una muestra válidos y verificar que devuelve un JSON con la palabra, su valor de glosario, la probabilidad y el top-3.

**Acceptance Scenarios**:

1. **Given** una muestra con frames y keypoints, **When** se ejecuta `predict`, **Then** se devuelve la palabra predicha, su `value` de glosario y la probabilidad en un JSON válido.
2. **Given** una muestra incompleta o corrupta, **When** se ejecuta `predict`, **Then** se devuelve un error claro y no se corrompe ningún artefacto.

---

### Edge Cases

- Secuencias con menos de 10 frames o frames faltantes: se aplica padding determinista y se registra la incidencia.
- `keypoints.json` sin alguno de los grupos (`pose`, `left_hand`, `right_hand`): el canal del grupo se rellena con ceros y se marca la muestra como parcial.
- Imágenes en escala de grises o RGB: el cargador adapta el número de canales sin fallar.
- Clases desbalanceadas: se aplican pesos de clase y se reportan métricas macro.
- Glosario con clases faltantes, duplicadas o valores no finitos: la validación falla con un mensaje explícito.
- Muestra cuyo `sample_id` aparece en varios subsets: se agrupa por `sample_id` para evitar fuga.
- Etiqueta vacía o muestra con estado `failed`: se excluye del entrenamiento y se registra en el informe.
- Contexto no disponible en el conjunto de prueba: el BLEU contextual degrada a BLEU por muestra sin abortar.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: El sistema MUST leer el dataset filtrado desde una ruta configurable (`dataset_out/`), usando `index.csv` cuando exista y recorriendo `keypoints.json`, `metadata.json` y `frames/` cuando no.
- **FR-002**: El sistema MUST filtrar por variante `uniform` y por los subsets `lexical_level` y `fruits_subset`, excluyendo muestras `failed` o sin etiqueta.
- **FR-003**: El sistema MUST construir secuencias de 10 a 15 frames por muestra, con padding determinista cuando haya menos frames.
- **FR-004**: El sistema MUST preprocesar cada frame (redimensionado y normalización) y generar mapas de landmarks de pose y manos a partir de `keypoints.json`.
- **FR-005**: El sistema MUST agrupar todas las variantes de un mismo `sample_id` en el mismo split, usando `metadata.split` si existe y, en su defecto, un split 70/15/15 estratificado por clase, evitando fuga entre entrenamiento, validación y prueba.
- **FR-006**: El sistema MUST entrenar un modelo híbrido con procesamiento convolucional recurrente (LSTM con convolución), una etapa CNN de refinamiento y una salida softmax por palabra.
- **FR-007**: El sistema MUST mantener un `glosario.json` versionado con exactamente una entrada por palabra, con `index`, `name` (el `class_label` legible) y `value`.
- **FR-008**: El sistema MUST actualizar el `value` de cada palabra a partir del peso aprendido de la capa final: MUST exportar el glosario final desde el mejor checkpoint y MAY escribir snapshots por época cuando se active `glossary_snapshots`.
- **FR-009**: El sistema MUST guardar como artefactos de cada corrida: modelo, historial, métricas, matriz de confusión, glosario, split y configuración de la corrida.
- **FR-010**: El sistema MUST registrar semilla, commit, hiperparámetros y rutas de datos para garantizar reproducibilidad.
- **FR-011**: El sistema MUST evaluar accuracy, precisión, recall, macro-F1, top-3, reporte por clase y matriz de confusión sobre el split de prueba.
- **FR-012**: El sistema MUST calcular BLEU-1, BLEU-2, BLEU-3 y BLEU-4 con suavizado, comparando la interpretación predicha con la referencia real de cada muestra de prueba.
- **FR-013**: El sistema MUST soportar evaluación BLEU contextual agrupando las muestras de prueba por un identificador de contexto leído de un `contexts.json` opcional (`sample_id → context_id`); si no existe, MUST agrupar por `subset` y reportar además el BLEU por muestra, documentando la limitación.
- **FR-014**: El sistema MUST exponer una CLI con los comandos `train`, `evaluate`, `predict` y `validate-glossary`, con parámetros para ruta del dataset, variante, subsets, semilla y directorio de salida.
- **FR-015**: El comando `predict` MUST devolver un JSON con la palabra predicha, su `value` de glosario, la probabilidad y el top-3.
- **FR-016**: El sistema MUST validar el glosario contra las clases del modelo por `index` y `name`, y fallar con un mensaje explícito ante duplicados, faltantes o valores no finitos.
- **FR-017**: El sistema MUST aplicar pesos de clase para mitigar el desbalance entre `lexical_level` y `fruits_subset`.
- **FR-018**: Una muestra corrupta o incompleta MUST registrarse y omitirse sin abortar el entrenamiento ni la evaluación completos.

### Key Entities

- **Muestra**: unidad `sample_id` con clase, subset, variante y secuencia de frames/keypoints; todas sus variantes comparten split.
- **Secuencia**: tensor ordenado de 10 a 15 frames con imagen preprocesada y mapas de landmarks.
- **Entrada de glosario**: palabra con `index`, `name` y `value` aprendido.
- **Corrida**: ejecución identificable con configuración, split, modelo, historial y métricas.
- **Informe de evaluación**: métricas de clasificación, BLEU por muestra y contextual, reporte por clase y matriz de confusión.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Una corrida de entrenamiento completa genera los siete artefactos esperados sin errores.
- **SC-002**: El glosario cubre el 100 % de las clases del modelo, sin duplicados ni valores no finitos.
- **SC-003**: Ningún `sample_id` aparece en más de un split (0 % de fuga).
- **SC-004**: Dos ejecuciones con la misma semilla difieren menos de 1 % en macro-F1.
- **SC-005**: En el split de prueba, el modelo alcanza al menos 0.70 de macro-F1 y 0.70 de precisión macro (umbral inicial calibrable tras la primera corrida).
- **SC-006**: En el split de prueba, el corpus alcanza al menos 0.75 de BLEU-1 y 0.40 de BLEU-4 con suavizado (umbral inicial calibrable), y el BLEU se reporta también por clase.
- **SC-007**: La predicción de una muestra individual tarda menos de 2 segundos en CPU.
- **SC-008**: Una muestra corrupta no impide completar el entrenamiento ni la evaluación; la incidencia queda registrada.

## Assumptions

- El paquete `dataset_out/` es producido por la funcionalidad 004 y conserva su contrato `schema_version = 1.0`.
- Cada muestra de entrenamiento tiene una etiqueta de palabra (`class_label`); las interpretaciones a frase quedan para una fase posterior.
- El BLEU contextual es plenamente significativo cuando exista el interpretador a oración; en v1 se soporta por agrupación de contexto y se reporta el BLEU por muestra.
- Los valores del glosario se derivan del peso aprendido de la capa final, no de una probabilidad de validación.
- La versión 1 corre offline en CPU y no exporta el modelo a Android.
