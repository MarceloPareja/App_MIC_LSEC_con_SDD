# Feature Specification: Clasificador de glosas individuales

**Feature Branch**: `feature/006-clasificador-glosa`

**Created**: 2026-12-23

**Status**: Draft

**Input**: User description: "Crear una red neuronal base para clasificar glosas individuales a partir de frames del pipeline de MediaPipe y devolver la clase de la seña del video, siguiendo plan sistema/propuesta_arquitectura.md. Esta iteración solo clasifica señas individuales."

## Clarifications

### Session 2026-12-23

- Q: ¿Qué clases deben contar para comprobar la meta de exactitud del 80%? → A: Evaluar clases con ejemplos independientes suficientes para entrenamiento, validación y prueba, usando únicamente lexical level y fruits subset; informar exclusiones y cobertura.

- Q: ¿Qué verificación deben tener las glosas de referencia antes de aceptar la exactitud? → A: Una persona competente en LSEC revisará una muestra por clase y se reportarán los desacuerdos.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Identificar una seña individual (Priority: P1)

El servicio de interpretación entrega una secuencia de cuadros de una sola seña, preparada por el pipeline visual. Recibe la glosa reconocida y puede relacionarla con el video de origen.

**Why this priority**: La glosa individual es la salida básica que necesitan los componentes posteriores.

**Independent Test**: Entregar secuencias etiquetadas reservadas y comparar la glosa devuelta con la referencia de cada video.

**Acceptance Scenarios**:

1. **Given** una secuencia válida de una sola seña y un modelo entrenado, **When** se solicita la clasificación, **Then** se devuelve una glosa del vocabulario, confianza e identificador de la secuencia.
2. **Given** cuadros con detecciones parciales y evidencia suficiente, **When** se clasifican, **Then** se conserva el orden temporal y se informa la cobertura.
3. **Given** una secuencia inválida o con evidencia insuficiente, **When** se procesa, **Then** se devuelve un error o estado indeterminado con un motivo, sin confirmar una glosa.

### User Story 2 - Entrenar y comprobar el clasificador (Priority: P2)

La persona responsable del modelo utiliza videos individuales etiquetados para entrenarlo y revisar su desempeño sobre muestras reservadas.

**Why this priority**: Permite comprobar que el resultado corresponde a la seña y conocer las clases con mayor error.

**Independent Test**: Entrenar con muestras autorizadas, recargar el modelo y contrastar predicciones y referencias de una partición reservada.

**Acceptance Scenarios**:

1. **Given** videos con etiquetas verificables, **When** se entrena el modelo, **Then** se conserva el vocabulario ordenado y la configuración necesaria para reproducir la inferencia.
2. **Given** varias versiones de muestreo del mismo video, **When** se crean las particiones, **Then** todas permanecen juntas.
3. **Given** etiquetas contradictorias para el mismo video o menos de tres videos independientes para una glosa, **When** se prepara la evaluación, **Then** se excluyen los conflictos y las clases insuficientes con motivo registrado.
4. **Given** una partición reservada válida, **When** se evalúa, **Then** se informan exactitud, precisión, exhaustividad, F1 y matriz de confusión, con resultados por clase.

### Edge Cases

- Una secuencia vacía, desordenada o incompatible se rechaza con un motivo identificable.
- La ausencia de una mano puede ser legítima. Los puntos ausentes se distinguen de coordenadas válidas; una cobertura insuficiente produce un resultado indeterminado.
- Una confianza inferior al umbral del modelo produce un resultado indeterminado.
- Las muestras sin glosa válida no se usan como referencias. La cobertura insuficiente de una muestra elegible produce una predicción indeterminada y cuenta como error en prueba.
- Los videos duplicados y las etiquetas contradictorias se auditan antes de dividir los datos. Las discrepancias sin resolver se excluyen con motivo registrado.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: El clasificador MUST consumir secuencias de cuadros de una sola seña producidas por el pipeline visual, con identidad, orden y marcas de tiempo verificables.
- **FR-002**: El modelo MUST utilizar la información disponible de manos, brazos, cara y torso, conservando la lateralidad y distinguiendo puntos ausentes.
- **FR-003**: El modelo MUST procesar la secuencia mediante una red recurrente LSTM con activación ReLU, regularización durante el entrenamiento y salida de probabilidades sobre el glosario.
- **FR-004**: La configuración base MUST contemplar diez unidades recurrentes, siete orientadas a manos y brazos y tres a cara y torso. Debe preparar diez pasos temporales reproducibles a partir de los cuadros disponibles.
- **FR-005**: El modelo MUST admitir puntos como entrada base y regiones de imagen asociadas como modo configurable, manteniendo la correspondencia espacial y temporal.
- **FR-006**: Cada resultado MUST incluir identificador de secuencia, glosa seleccionada cuando corresponda, confianza, estado y versión del modelo.
- **FR-007**: El sistema MUST permitir entrenar con glosas individuales etiquetadas de lexical level y fruits subset, conservar la correspondencia entre clases y etiquetas y guardar el modelo para reutilizarlo.
- **FR-008**: La evaluación MUST separar por video original y hash verificado, manteniendo juntas todas sus variantes. No se usará signer_id para particionar esta iteración. El informe MUST declarar que no se garantiza generalización entre intérpretes.
- **FR-009**: El sistema MUST registrar etiqueta original, etiqueta limpia y procedencia, detectar duplicados por hash y revisar colisiones entre subconjuntos antes de fusionar glosas. Los conflictos sin resolver quedan excluidos con motivo.
- **FR-010**: El sistema MUST reportar exactitud, precisión, exhaustividad, F1, soporte por clase y matriz de confusión. Los resultados indeterminados cuentan como errores en la exactitud.
- **FR-011**: El sistema MUST registrar configuración, semilla, particiones y umbrales de confianza y cobertura por grupo. Los umbrales se seleccionan solo con validación y se congelan antes de prueba.
- **FR-012**: El sistema MUST permitir consultar los identificadores de unidades, sus secciones y multiplicadores aprendidos.
- **FR-013**: La evaluación MUST usar solo lexical_level y fruits_subset y glosas con al menos tres videos originales independientes tras deduplicación, revisión de etiquetas y verificación de disponibilidad de uniform válido. Reservar aproximadamente 1/3 para prueba con tres videos y 1/4 con cuatro o más; obtener validación del conjunto de desarrollo, dejando al menos un video en cada partición. Informar exclusiones y cobertura de clases y muestras.

- **FR-014**: Una persona competente en LSEC MUST revisar una muestra de las etiquetas de referencia por clase. El informe MUST registrar el tamaño de la muestra y los desacuerdos; las discrepancias sin resolver se excluyen según FR-009.

## Key Entities

- **Secuencia de seña**: Cuadros ordenados de un video individual con tiempos, puntos y referencias de origen.
- **Glosa**: Clase del vocabulario asociada a una seña individual y a su fuente de etiquetado.
- **Modelo entrenado**: Versión de parámetros, vocabulario, preparación y umbrales.
- **Resultado**: Identidad de secuencia, glosa opcional, confianza, cobertura, estado y versión.
- **Partición**: Conjunto de videos originales asignados a entrenamiento, validación o prueba, con variantes y duplicados agrupados.
- **Informe**: Métricas, soporte, exclusiones y condiciones de evaluación.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: El 100% de las secuencias de prueba válidas produce una glosa o un estado indeterminado explícito y trazable.
- **SC-002**: La exactitud sobre muestras conocidas reservadas de las clases elegibles según FR-013 alcanza al menos 80%, contando las indeterminadas como errores. El informe incluye métricas por clase, soporte, exclusiones y cobertura.
- **SC-003**: Ningún video original, duplicado por hash o variante cruza las particiones de entrenamiento, validación y prueba. Cada glosa evaluada tiene al menos un video independiente en cada partición.
- **SC-004**: Al menos el 95% de las secuencias válidas recibe respuesta en menos de un segundo desde que MediaPipe entrega el último keyframe con sus keypoints hasta que el clasificador emite el resultado, en el entorno de referencia documentado.
- **SC-005**: En una revisión de diez resultados, los diez permiten identificar la glosa o el motivo de incertidumbre y el video de origen.

## Assumptions

- Cada video de entrada contiene una sola seña. La segmentación de video continuo, la composición de oraciones y WER quedan fuera de esta iteración.
- El pipeline existente proporciona entre 10 y 15 cuadros clave por muestra. La selección temporal para los diez pasos debe ser reproducible.
- El manifiesto léxico aporta etiquetas iniciales y fruits_subset usa nombres de carpeta. Revisar conflictos y documentar la revisión humana. No se requiere identificar intérpretes para esta evaluación por video. Las variantes de muestreo no son videos independientes.
- La arquitectura de referencia es [propuesta_arquitectura.md](../../plan%20sistema/propuesta_arquitectura.md). Este clasificador es un prototipo local de señas aisladas conectado únicamente a MediaPipe. No se desplegará en línea ni se conectará con la app móvil. El clasificador final se orientará a señas continuas.
- Se usarán datos autorizados o sintéticos para pruebas. Los videos identificables y datos personales permanecerán fuera del control de versiones.
- Los objetivos de exactitud y latencia son metas de aceptación pendientes de medición con un conjunto reservado representativo.
