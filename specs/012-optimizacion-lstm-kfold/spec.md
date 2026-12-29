# Feature Specification: Optimización del modelo LSTM con k-folds y aumentación dirigida on-the-fly

**Feature Branch**: `012-optimizacion-lstm-kfold`

**Created**: 2026-12-29

**Status**: Draft

**Input**: User description: "Optimiza el modelo en @002-modelo-lstm, permitiendo que consuma datos directamente de /dataset_out/, que aplique aumentación de datos dirigida, usando las técnicas existentes para aumentación de datos (excluyendo al espejado) sumadas al uso de ruido gaussiano y cambios de contrastes, tanto en keyframes como en los keypoints para generar un pool aleatorio de transformaciones que permitan realizar aumentación de datos dirigida y on-the-fly para el entrenamiento. El entrenamiento ya no manejará splits fijos, usará k-folds. Adicionalmente, se eliminará la doble validación final del modelo por época y se cachearán los datos aumentados para reducir el consumo de recursos."

## Clarifications

### Session 2026-12-29

- Q: ¿Qué significa "cachear los datos aumentados"? → A: se cachean solo los keyframes y keypoints base ya leídos; las transformaciones se generan nuevamente en cada época a partir de esa caché.
- Q: ¿Cuál es el modelo final de la corrida k-fold? → A: el modelo del pliegue con mejor macro-F1 de validación, junto con su glosario.
- Q: ¿Se reserva un conjunto de prueba externo fijo? → A: no; la evaluación final de la corrida usa las predicciones fuera de pliegue.
- Q: ¿Cómo se define el objetivo de secuencias por clase en el entrenamiento de cada pliegue? → A: un número fijo configurable, 4 por defecto; las clases que ya lo alcanzan no reciben secuencias sintéticas.
- Q: ¿Cuántas transformaciones del pool se combinan como máximo en una secuencia sintética? → A: entre 1 y 2 transformaciones elegidas al azar, sin repetir.
- Q: ¿Qué intensidad máxima tienen el ruido gaussiano y el cambio de contraste? → A: leve: ruido en imagen con desviación ≤ 5 % de la intensidad, contraste entre 0.8 y 1.2 y ruido en keypoints ≤ 1 % del ancho/alto del cuadro.
- Q: ¿En qué entorno y con qué datos se miden las mejoras de tiempo y memoria? → A: GPU de Google Colab, `dataset_out` completo (910 videos, 325 clases), 1 pliegue y 3 épocas, comparando la versión actual con la nueva bajo la misma configuración.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Entrenar con validación cruzada k-fold directamente desde `dataset_out` (Priority: P1)

Como responsable del modelo, quiero entrenar el modelo de `002-modelo-lstm` apuntando directamente a `dataset_out` (sin generar antes `dataset_augmented`) y que el entrenamiento se organice en `k` pliegues agrupados por video original, para obtener una estimación honesta del desempeño con un dataset que tiene muy pocos videos por clase.

**Why this priority**: Es la base de toda la funcionalidad: sin consumo directo de `dataset_out` ni particionado k-fold sin fuga no tiene sentido aplicar la aumentación dirigida ni comparar el modelo.

**Independent Test**: Ejecutar el entrenamiento sobre un fixture sintético de `dataset_out` (3 clases, entre 2 y 4 videos por clase) con `k = 3` y verificar que se producen 3 pliegues, que ningún video original aparece a la vez en entrenamiento y validación de un mismo pliegue, y que se generan métricas por pliegue y agregadas.

**Acceptance Scenarios**:

1. **Given** un `dataset_out` válido con su índice de muestras, **When** se ejecuta el entrenamiento indicando esa raíz, **Then** el sistema descubre las muestras sin requerir `dataset_augmented` ni carpetas de split previas.
2. **Given** un número de pliegues `k` igual a 3 o 4, **When** se ejecuta el entrenamiento, **Then** se generan exactamente `k` pliegues estratificados por clase y agrupados por video original, y cada video original aparece en validación exactamente en un pliegue.
3. **Given** una clase con exactamente 2 videos originales, **When** se construyen los pliegues, **Then** sus videos nunca comparten pliegue de validación y la clase queda evaluada en las predicciones fuera de pliegue.
4. **Given** una clase con menos de 2 videos originales, **When** se prepara el entrenamiento, **Then** la clase se excluye del entrenamiento k-fold y aparece listada en el reporte de la corrida con el motivo de exclusión.
5. **Given** dos ejecuciones con la misma semilla, configuración y dataset, **When** se comparan sus particiones, **Then** la asignación de videos a pliegues es idéntica.
6. **Given** un valor de `k` fuera del rango admitido (distinto de 3 o 4), **When** se valida la configuración, **Then** el sistema rechaza la ejecución con un mensaje en español que indica los valores permitidos.

---

### User Story 2 - Aumentación dirigida on-the-fly con un pool aleatorio de transformaciones (Priority: P1)

Como responsable del modelo, quiero que durante el entrenamiento de cada pliegue se generen secuencias sintéticas para las clases con menos videos, eligiendo transformaciones al azar de un pool que combina las técnicas geométricas existentes (sin espejado) con ruido gaussiano y cambios de contraste, aplicadas de forma coherente a los keyframes y a sus keypoints, para equilibrar las clases sin inflar el disco.

**Why this priority**: Es la principal palanca contra el sobreajuste con ~2 videos por clase y el objetivo central de la optimización.

**Independent Test**: Entrenar un pliegue sobre el fixture con clases desbalanceadas y verificar que el número de secuencias entregadas por clase en entrenamiento alcanza el objetivo configurado, que las secuencias sintéticas solo provienen de videos del conjunto de entrenamiento del pliegue, que la validación nunca recibe secuencias aumentadas y que no se escriben archivos aumentados en el dataset.

**Acceptance Scenarios**:

1. **Given** un pliegue donde una clase tiene menos videos que el objetivo por clase, **When** se arma el conjunto de entrenamiento, **Then** se generan tantas secuencias sintéticas como videos le falten para alcanzar el objetivo, a partir de sus videos de entrenamiento.
2. **Given** una clase que ya alcanza o supera el objetivo por clase, **When** se arma el conjunto de entrenamiento, **Then** no se generan secuencias sintéticas para esa clase.
3. **Given** una secuencia sintética, **When** se aplica una transformación geométrica (rotación ligera, traslación o escala), **Then** el mismo cambio se aplica a la imagen de cada keyframe y a las coordenadas de sus keypoints, y es constante en toda la secuencia.
4. **Given** una secuencia sintética, **When** se aplica ruido gaussiano o cambio de contraste, **Then** el ruido o el contraste afectan la imagen de los keyframes y el ruido gaussiano perturba levemente las coordenadas de los keypoints, manteniendo los valores dentro de sus rangos válidos.
5. **Given** la configuración de aumentación, **When** se construye el pool, **Then** el espejado horizontal no forma parte del pool y no puede activarse en esta funcionalidad.
6. **Given** la misma semilla, pliegue, época y muestra, **When** se genera una secuencia sintética, **Then** se obtienen exactamente las mismas transformaciones y parámetros.
7. **Given** cualquier conjunto de validación de un pliegue, **When** se evalúa el modelo, **Then** las secuencias se entregan sin aumentación.

---

### User Story 3 - Entrenamiento con menor consumo de recursos (Priority: P2)

Como responsable del modelo que entrena en una GPU compartida (por ejemplo, Google Colab) o en CPU, quiero que cada época valide el modelo una sola vez y que los datos se reutilicen desde una caché en lugar de releerse y reprocesarse desde disco, para reducir el tiempo de entrenamiento y la memoria consumida al multiplicar las corridas por `k` pliegues.

**Why this priority**: Con k-fold el costo se multiplica por `k`; sin estas mejoras el entrenamiento completo puede no caber en los recursos disponibles, pero la funcionalidad sigue siendo demostrable sin ellas.

**Independent Test**: Entrenar el fixture registrando cuántas veces se recorre el conjunto de validación por época y cuántas lecturas de imágenes desde disco ocurren tras la primera época, y comparar contra la versión actual.

**Acceptance Scenarios**:

1. **Given** una época de entrenamiento, **When** termina la época, **Then** el conjunto de validación se recorre una sola vez y de ese único recorrido salen tanto la pérdida de validación como el macro-F1 usado para guardar el mejor modelo.
2. **Given** la segunda y siguientes épocas de un pliegue, **When** se preparan los datos, **Then** las imágenes y keypoints base no se vuelven a leer ni decodificar desde disco.
3. **Given** dos épocas consecutivas de un pliegue, **When** se generan las secuencias sintéticas, **Then** se producen a partir de los datos base cacheados con transformaciones nuevas en cada época, sin releer disco.
4. **Given** un dataset cuyo tamaño en caché supera el límite de memoria configurado, **When** se inicia el entrenamiento, **Then** el sistema advierte en español y continúa con una estrategia que no supere ese límite.

---

### User Story 4 - Reporte agregado de la validación cruzada y modelo final (Priority: P2)

Como evaluador, quiero un reporte consolidado de los `k` pliegues (métricas por pliegue, media, desviación estándar y métricas sobre las predicciones fuera de pliegue) y un modelo final con su glosario, para comparar esta versión con las líneas base y seguir usando `evaluate`, `predict` y `validate-glossary`.

**Why this priority**: Sin reporte agregado no se puede decidir si la optimización mejora el modelo; sin modelo final no hay artefacto utilizable.

**Independent Test**: Tras entrenar el fixture con `k = 3`, verificar que existe un reporte con métricas por pliegue y agregadas, que cada video original evaluado tiene exactamente una predicción fuera de pliegue y que `validate-glossary` acepta el modelo final y su glosario.

**Acceptance Scenarios**:

1. **Given** una corrida k-fold terminada, **When** se consulta su reporte, **Then** incluye accuracy, macro-F1, top-3 y BLEU-1 por pliegue, su media y desviación estándar, y las mismas métricas calculadas sobre las predicciones fuera de pliegue.
2. **Given** un pliegue en cuyo conjunto de validación faltan algunas clases, **When** se calcula su macro-F1, **Then** solo se promedian las clases presentes en esa validación y el reporte indica cuáles faltaron.
3. **Given** una corrida terminada, **When** se ejecuta `validate-glossary` sobre el modelo final, **Then** el glosario corresponde exactamente a las clases del modelo final, que es el modelo del pliegue con mejor macro-F1 de validación.
4. **Given** una corrida k-fold, **When** se usa `evaluate` sobre ella, **Then** se reportan las métricas sobre las predicciones fuera de pliegue, sin conjunto de prueba externo reservado.

---

### Edge Cases

- ¿Qué pasa si una clase tiene menos de `k` videos originales (p. ej. 2 videos con `k = 4`)? Sus videos aparecen en validación solo en algunos pliegues; en los demás la clase falta en validación, se excluye del macro-F1 de ese pliegue y se evalúa en las predicciones fuera de pliegue.
- ¿Qué pasa si una clase tiene un único video original? Se excluye del entrenamiento k-fold y se reporta como clase sin soporte suficiente.
- ¿Qué pasa si todas las clases quedan excluidas o hay menos de 2 clases utilizables? El entrenamiento se detiene con un error en español antes de construir el modelo.
- ¿Qué pasa si `dataset_out` contiene muestras con estado `failed` o sin frames? Se omiten y se listan en los errores de descubrimiento, como hoy.
- ¿Qué pasa si `dataset_out` contiene muestras con estado `partial`? Se usan normalmente si tienen frames y keypoints válidos.
- ¿Qué pasa si un video tiene varias variantes de extracción en `dataset_out`? Todas sus variantes comparten pliegue porque se agrupan por video original.
- ¿Qué pasa si una transformación geométrica saca keypoints fuera del cuadro? Esos puntos se marcan como fuera de cuadro y no aportan señal a sus mapas de calor.
- ¿Qué pasa si el ruido o el contraste saturan los valores de imagen? Se recortan al rango válido de intensidad.
- ¿Qué pasa si una imagen de keyframe no puede leerse al llenar la caché? La muestra se omite con una advertencia y se registra en el reporte del pliegue.
- ¿Qué pasa si la ejecución se interrumpe a mitad de los pliegues? Los pliegues terminados conservan sus artefactos y el reporte indica qué pliegues no se completaron.

## Requirements *(mandatory)*

### Functional Requirements

**Consumo de datos**

- **FR-001**: El sistema MUST aceptar `dataset_out` como raíz de datos de entrenamiento, descubriendo sus muestras a partir de su estructura y de su índice, sin requerir `dataset_augmented` ni carpetas de split.
- **FR-002**: El sistema MUST identificar el video original de cada muestra y agrupar bajo él todas sus variantes de extracción.
- **FR-003**: El sistema MUST omitir muestras con estado fallido, sin etiqueta o sin frames, registrándolas en los errores de descubrimiento.

**Validación cruzada k-fold**

- **FR-004**: El entrenamiento MUST reemplazar los splits fijos de entrenamiento/validación/prueba por validación cruzada con `k` pliegues, con `k` configurable y valores admitidos 3 o 4 (valor por defecto 3).
- **FR-005**: Los pliegues MUST estar estratificados por clase y agrupados por video original, de modo que ningún video original aparezca en entrenamiento y validación de un mismo pliegue.
- **FR-006**: El sistema MUST exigir un mínimo de 2 videos originales por clase para incluirla en la validación cruzada; las clases por debajo de ese mínimo MUST excluirse y listarse en el reporte con su número de videos.
- **FR-007**: La asignación de videos a pliegues MUST ser determinista para una misma semilla, configuración y dataset, y MUST guardarse como artefacto de la corrida.
- **FR-008**: Cada pliegue MUST entrenarse desde un modelo recién inicializado.

**Aumentación dirigida on-the-fly**

- **FR-009**: El sistema MUST ofrecer un pool de transformaciones compuesto por: rotación ligera, traslación, escala (técnicas existentes con sus rangos vigentes), ruido gaussiano y cambio de contraste.
- **FR-010**: El espejado horizontal MUST quedar excluido del pool.
- **FR-011**: Las transformaciones geométricas MUST aplicarse de forma idéntica a la imagen de cada keyframe y a las coordenadas de sus keypoints, con los mismos parámetros en todos los keyframes de la secuencia.
- **FR-012**: El ruido gaussiano MUST aplicarse a la imagen de los keyframes (desviación estándar máxima del 5 % del rango de intensidad) y como perturbación leve a las coordenadas de los keypoints (desviación estándar máxima del 1 % del ancho/alto del cuadro); el cambio de contraste MUST aplicarse a la imagen de los keyframes con un factor entre 0.8 y 1.2, constante en toda la secuencia; ambos rangos MUST ser configurables sin superar esos límites por defecto salvo cambio explícito, y los valores resultantes MUST mantenerse dentro de sus rangos válidos.
- **FR-013**: Para cada pliegue, el sistema MUST calcular cuántas secuencias le faltan a cada clase del conjunto de entrenamiento para alcanzar un objetivo por clase fijo y configurable (por defecto 4, entero ≥ 2) y MUST generar exactamente esa cantidad de secuencias sintéticas por clase; las clases que ya lo alcanzan o superan no reciben secuencias sintéticas.
- **FR-014**: Cada secuencia sintética MUST originarse en un video del conjunto de entrenamiento del pliegue y combinar entre 1 y 2 transformaciones distintas elegidas al azar del pool (máximo configurable, 2 por defecto).
- **FR-015**: Las secuencias sintéticas MUST generarse durante el entrenamiento sin escribir archivos aumentados en `dataset_out` ni en otro directorio de datos.
- **FR-016**: La elección de transformaciones y sus parámetros MUST ser reproducible a partir de la semilla, el pliegue, la época y la muestra de origen.
- **FR-017**: Los conjuntos de validación MUST entregarse sin aumentación.
- **FR-018**: El sistema MUST registrar por pliegue cuántas secuencias sintéticas se generaron por clase y la frecuencia de uso de cada transformación.

**Optimización de recursos**

- **FR-019**: Cada época MUST recorrer el conjunto de validación una sola vez; la pérdida de validación, el macro-F1 y la decisión de guardar el mejor modelo MUST obtenerse de ese único recorrido.
- **FR-020**: El sistema MUST mantener en caché los keyframes y keypoints base ya leídos para no releerlos ni decodificarlos desde disco después de la primera época de cada corrida.
- **FR-021**: La caché MUST contener solo los datos base (keyframes y keypoints); las secuencias sintéticas MUST generarse nuevamente en cada época a partir de esa caché, sin persistirse entre épocas.
- **FR-022**: El sistema MUST respetar un límite de memoria de caché configurable y advertir en español cuando el dataset no quepa completo.
- **FR-023**: El sistema MUST dejar de reservar en memoria todo el conjunto de entrenamiento únicamente para barajarlo.

**Reportes y artefactos**

- **FR-024**: Cada pliegue MUST producir sus propios artefactos: mejor modelo, glosario, historial, partición y métricas de validación.
- **FR-025**: El macro-F1 de cada pliegue MUST calcularse solo sobre las clases presentes en su conjunto de validación, y el reporte MUST listar las clases ausentes.
- **FR-026**: La corrida MUST producir un reporte agregado con métricas por pliegue, media, desviación estándar y métricas sobre las predicciones fuera de pliegue (accuracy, macro-F1, top-3 y BLEU-1).
- **FR-027**: El modelo final de la corrida MUST ser el modelo del pliegue con mejor macro-F1 de validación, publicado junto con su glosario y compatible con `evaluate`, `predict` y `validate-glossary`; el reporte MUST indicar qué pliegue se eligió.
- **FR-028**: La tasa de aprendizaje configurada MUST aplicarse efectivamente al entrenamiento.
- **FR-029**: Todos los mensajes, nombres de configuración nuevos, documentación y comentarios MUST estar en español.
- **FR-030**: La corrida MUST NOT reservar un conjunto de prueba externo; la evaluación final MUST basarse en las predicciones fuera de pliegue, y `evaluate` MUST poder reportarlas para una corrida k-fold.

### Key Entities

- **Video original**: grabación fuente de una seña; agrupa todas sus variantes de extracción y es la unidad de particionado.
- **Pliegue**: partición de los videos originales en entrenamiento y validación; tiene índice, semilla, lista de videos por conjunto y clases ausentes en validación.
- **Pool de transformaciones**: catálogo de transformaciones disponibles (rotación ligera, traslación, escala, ruido gaussiano, contraste) con sus rangos de parámetros.
- **Secuencia sintética**: secuencia generada durante el entrenamiento a partir de un video de entrenamiento; registra video de origen, transformaciones aplicadas, parámetros y sub-semilla.
- **Objetivo por clase**: número fijo y configurable (4 por defecto) de secuencias que cada clase debe alcanzar en el entrenamiento de un pliegue; determina cuántas secuencias sintéticas se generan.
- **Reporte de validación cruzada**: métricas por pliegue, agregadas y fuera de pliegue, clases excluidas y estadísticas de aumentación.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: El 100 % de los videos originales de clases con al menos 2 videos aparece en validación exactamente en un pliegue y nunca en entrenamiento y validación del mismo pliegue.
- **SC-002**: En el entrenamiento de cada pliegue, el 100 % de las clases alcanza el objetivo por clase mediante secuencias sintéticas, y el 0 % de las secuencias de validación está aumentado.
- **SC-003**: El entrenamiento no escribe ningún archivo aumentado en disco: el tamaño de `dataset_out` antes y después de una corrida es idéntico.
- **SC-004**: El tiempo de las épocas segunda y siguientes de un pliegue se reduce al menos un 30 % frente a la versión actual, medido en GPU de Google Colab con el `dataset_out` completo (910 videos, 325 clases), 1 pliegue, 3 épocas y la misma configuración (128×128, 15 frames, mismo tamaño de lote) en ambas versiones.
- **SC-005**: El pico de memoria RAM de la sesión durante esa misma medición es al menos un 50 % menor que el de la versión actual.
- **SC-006**: Dos corridas con la misma semilla producen pliegues idénticos y una diferencia de macro-F1 fuera de pliegue menor al 1 %.
- **SC-007**: Una persona puede iniciar una corrida k-fold completa sobre `dataset_out` con un único comando, sin pasos previos de generación de dataset.
- **SC-008**: El reporte de la corrida permite comparar esta versión con las líneas base mediante el macro-F1 fuera de pliegue y su desviación estándar entre pliegues.

## Assumptions

- `dataset_out` lo genera `vision_pipeline` (incluido el que se genera en Google Colab) y conserva su estructura actual: subconjuntos, clases, muestras, variantes con `keypoints.json`, `metadata.json`, frames e `index.csv`.
- El `dataset_out` de referencia tiene 910 videos de 325 clases, todas con al menos 2 videos (170 clases con exactamente 2) y una sola variante de extracción (`motion`); 805 muestras tienen estado `partial` y se usan normalmente.
- Las mediciones de rendimiento y sus condiciones (tipo de GPU de Colab, versiones y configuración) se registran junto con los resultados para que puedan repetirse.
- El identificador de video original es el `sample_id` de la muestra en `dataset_out`; las variantes de extracción de una misma muestra no son videos independientes.
- Los rangos de las técnicas geométricas existentes se reutilizan tal como están definidos hoy en `vision_pipeline` (rotación < 15°, traslación ≤ 15 px, escala entre 0.85 y 1.15).
- Los rangos por defecto de ruido gaussiano (imagen ≤ 5 %, keypoints ≤ 1 %) y contraste (0.8–1.2) quedan fijados por la aclaración del 2026-12-29 y son configurables.
- La arquitectura de la red, la representación de entrada (imagen en gris más mapas de calor de pose y manos) y el formato del glosario no cambian en esta funcionalidad.
- La compatibilidad con `dataset_augmented` puede mantenerse, pero el flujo principal y las pruebas se centran en `dataset_out`.
- Se mantiene el objetivo de reproducibilidad existente (semilla 42 por defecto).
- Videos, frames, keypoints, cachés y modelos siguen fuera del control de versiones.
- Fuera de alcance: cambios de arquitectura (p. ej. capas de reducción espacial), exportación a TFLite, integración con la app Android y espejado horizontal.
