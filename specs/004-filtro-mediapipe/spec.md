# Feature Specification: Filtro de video y extracción de esqueleto

**Feature Branch**: `004-filtro-mediapipe`

**Created**: 2026-12-06

**Status**: Draft

**Input**: User description: "Implementar un filtro de mediapipe que permita procesar un video para poder obtener información clave, aplicando filtros y extrayendo alrededor de 15 frames claves de video. De estos frames, se extrae el esqueleto de la parte superior (torso, brazos, y rasgos generales de la cara) y las manos y luego empaqueta esos datos para procesar."

## Clarifications

### Session 2026-12-06

- Q: ¿Cuál debe ser el entregable principal del filtro para que sirva directamente al entrenamiento del modelo? → A: Dataset estructurado por clase (Opción A), tomando las etiquetas de los archivos `.manifest` y las anotaciones `.eaf`/`.pfsx` de `dataset/` como guía para las clases de señas.
- Q: ¿Cómo se deben elegir los ~15 frames clave de cada video para que el conjunto de entrenamiento sea representativo y reproducible? → A: Se generan cuatro variantes de muestreo por video —uniforme temporal, por picos de movimiento, por calidad de detección y por histograma—, cada una en su propia carpeta, para comparar su calidad.
- Q: Cuando un video tiene anotaciones `.eaf`/`.pfsx`, ¿el filtro debe analizar solo los segmentos marcados como seña o el video completo? → A: Opción D: usar los segmentos anotados cuando existan; en su defecto, el video completo, marcando el origen de cada muestra.
- Q: ¿Cómo debe recibir el filtro los videos a procesar cuando se prepara el dataset de entrenamiento? → A: Procesar por manifiesto y, además, detectar en `dataset/` los videos no incluidos en ningún manifiesto e incorporarlos con procesamiento básico, solo para extracción de frames y keypoints.
- Q: ¿Qué artefactos debe guardar el filtro por cada muestra procesada? → A: Opción A (imágenes de frames clave, keypoints y metadatos), más un modo de video único para probar el funcionamiento que permite guardar el video con el esqueleto dibujado.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Obtener frames clave y esqueleto de una seña (Priority: P1)

Una persona responsable de preparar datos para entrenamiento entrega un video corto de lengua de señas al sistema. El sistema analiza el video, selecciona alrededor de quince frames representativos y, en cada uno, ubica el esqueleto de la parte superior del cuerpo (torso, brazos y rasgos generales de la cara) y las manos. Al finalizar, la persona recibe una muestra organizada bajo la clase de seña correspondiente —tomada de los manifiestos y anotaciones del dataset— con los frames y sus puntos de esqueleto, lista para incorporarse al conjunto de entrenamiento.

**Why this priority**: Es el resultado central de la funcionalidad. Sin la extracción de frames clave y esqueleto no existe materia prima para la etapa de interpretación de la seña.

**Independent Test**: Se puede probar entregando un video de una seña con una persona visible y verificando que se generen entre 13 y 17 frames clave, cada uno con puntos de torso, brazos, cara y manos, y que el paquete resultante esté completo y ordenado.

**Acceptance Scenarios**:

1. **Given** un video válido de una seña con una sola persona visible, **When** la persona solicita el análisis, **Then** el sistema devuelve alrededor de 15 frames clave ordenados temporalmente y el esqueleto de torso, brazos, cara y manos de cada frame.
2. **Given** un video ya analizado, **When** la persona consulta el resultado, **Then** el paquete incluye la referencia al video de origen, la marca de tiempo de cada frame y el estado de éxito del procesamiento.
3. **Given** un video en el que las manos no son detectables en algunos frames, **When** el sistema completa el análisis, **Then** el paquete indica qué frames tienen detección parcial y conserva el resto de los puntos detectados.
4. **Given** un video registrado en un manifiesto con su etiqueta y anotaciones de referencia, **When** se completa el análisis, **Then** la muestra se archiva bajo la clase indicada y conserva la referencia a la anotación de origen.
5. **Given** un video sin etiqueta en el manifiesto y sin anotaciones de referencia, **When** se analiza, **Then** el sistema lo marca como no etiquetado y no lo incorpora al conjunto de entrenamiento etiquetado.
6. **Given** un video válido de una seña, **When** se completa el análisis, **Then** se generan las variantes uniforme, movimiento, calidad e histograma en carpetas separadas, cada una con alrededor de quince frames y su tipo de muestreo declarado.
7. **Given** un video con anotaciones `.eaf`/`.pfsx`, **When** se analiza, **Then** las muestras provienen de los segmentos marcados como seña y declaran sus límites temporales.
8. **Given** un video sin anotaciones, **When** se analiza, **Then** las muestras provienen del video completo y se marcan explícitamente como tales.
9. **Given** un video presente en `dataset/` que no figura en ningún manifiesto, **When** se ejecuta el procesamiento, **Then** el sistema lo detecta, extrae sus frames y keypoints en modo básico y lo archiva como no etiquetado.
10. **Given** una ejecución completa, **When** termina, **Then** el reporte indica cuántos videos se procesaron por manifiesto, cuántos fuera de manifiesto y cuáles fallaron.
11. **Given** una prueba con un único video, **When** se solicita guardar el video con el esqueleto dibujado, **Then** el sistema genera ese video además de los frames y keypoints, sin incorporarlo al dataset de entrenamiento.

---

### User Story 2 - Acondicionar visualmente los frames para un análisis consistente (Priority: P2)

Antes de extraer el esqueleto, el sistema normaliza el aspecto de los frames: un tamaño único y estándar, escala de grises con contraste mejorado y un enfoque visual que resalta a la persona y sus manos. Esto permite que videos grabados con distintos dispositivos o iluminación produzcan resultados comparables.

**Why this priority**: La consistencia visual reduce la variabilidad entre videos y mejora la calidad de la detección de puntos, pero el valor principal (frames y esqueleto) ya existe sin este refinamiento.

**Independent Test**: Se puede probar procesando dos videos de la misma seña con distinta resolución e iluminación y verificando que todos los frames de salida tengan las mismas dimensiones, estén en escala de grises y presenten un contraste y enfoque equivalentes.

**Acceptance Scenarios**:

1. **Given** videos de entrada con distintas resoluciones, **When** se procesan, **Then** todos los frames de salida tienen exactamente las mismas dimensiones.
2. **Given** un video con fondo visible y desordenado, **When** se aplica el acondicionamiento, **Then** el fondo pierde detalle mientras la persona y sus manos se mantienen nítidos.
3. **Given** un video con baja iluminación, **When** se aplica el acondicionamiento, **Then** el contraste de la persona se incrementa sin perder los puntos de referencia del cuerpo.

---

### User Story 3 - Recibir el paquete de datos listo para la interpretación (Priority: P3)

La etapa de entrenamiento (y, más adelante, la de interpretación) recibe del filtro un paquete estructurado con los frames clave, los puntos de esqueleto, sus identificadores y metadatos de la sesión. El paquete debe ser autocontenido y validable para que el siguiente proceso pueda consumirlo sin pasos manuales.

**Why this priority**: Habilita la integración con el resto del sistema, pero depende de que la extracción (P1) y el acondicionamiento (P2) ya funcionen.

**Independent Test**: Se puede probar tomando un paquete generado y verificando que un consumidor externo identifique la versión del formato, el orden de los frames, la cantidad de puntos por frame y la referencia al video de origen sin información faltante.

**Acceptance Scenarios**:

1. **Given** un análisis completado, **When** el paquete se entrega a la etapa de interpretación, **Then** este contiene todos los frames clave en orden temporal y sus puntos de esqueleto asociados.
2. **Given** un paquete generado, **When** se valida contra el formato acordado, **Then** la validación es exitosa y reporta la versión del formato y la cantidad de frames incluidos.
3. **Given** un paquete con puntos faltantes por oclusión, **When** se consume, **Then** el paquete declara explícitamente qué puntos no fueron detectados en lugar de omitirlos en silencio.

---

### User Story 4 - Manejar videos problemáticos sin bloquear el flujo (Priority: P4)

Si el video no puede procesarse (formato no soportado, archivo dañino, ausencia de persona, detección fallida), el sistema informa el motivo con claridad y evita entregar un paquete incompleto o corrupto. Cuando la falla es transitoria, reintenta la detección hasta tres veces antes de cancelar.

**Why this priority**: Protege la integridad de los datos y la experiencia, aunque el camino feliz ya entrega valor sin este manejo.

**Independent Test**: Se puede probar con un archivo corrupto, con un video sin personas y con un video que fuerza un fallo transitorio, verificando que en todos los casos se reciba un mensaje claro y ningún paquete parcial.

**Acceptance Scenarios**:

1. **Given** un archivo con formato no soportado o corrupto, **When** se solicita el análisis, **Then** el sistema rechaza la solicitud con un mensaje que indica el motivo y no genera paquete.
2. **Given** un video sin ninguna persona visible, **When** se solicita el análisis, **Then** el sistema informa que no se detectó una persona y sugiere verificar la grabación.
3. **Given** una falla transitoria de detección, **When** el sistema reintenta, **Then** realiza como máximo tres intentos y, si persiste, cancela el procesamiento con un mensaje accionable.

---

### Edge Cases

- Video con menos frames que la cantidad objetivo: se entregan todos los frames disponibles y se indica que la selección fue reducida.
- Video de duración muy corta o muy larga: se ajusta la selección de frames al rango objetivo sin superar el límite de frames procesables.
- Más de una persona visible: se analiza a la persona principal (la de mayor presencia en el encuadre) y se advierte la ambigüedad.
- Persona parcialmente fuera del encuadre o de espaldas: se conservan los puntos detectables y se marcan como no disponibles los que queden fuera.
- Manos ocluidas o fuera de cuadro: el frame se conserva con detección parcial de manos.
- Video sin audio o con audio irrelevante: el análisis no depende del audio y continúa con normalidad.
- Rotación o espejado del video: la orientación se normaliza antes del análisis.
- Reintentos agotados: no se entrega paquete parcial; se reporta el fallo y se permite reintentar manualmente desde el inicio.
- Video con varios segmentos anotados: cada segmento se trata como una muestra independiente dentro de la misma clase.
- Video referenciado en un manifiesto pero ausente en disco: se reporta como no procesable sin detener el resto del lote.
- Video presente en disco y también referenciado en manifiesto: se procesa una sola vez como video listado, sin duplicar muestras.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: El sistema MUST aceptar un video de una seña como entrada y validar que sea legible antes de procesarlo.
- **FR-002**: El sistema MUST generar, para cada video válido, cuatro variantes de selección de frames clave, cada una con alrededor de quince frames: uniforme temporal, por picos de movimiento, por calidad de detección y por histograma.
- **FR-003**: El sistema MUST garantizar que, dentro de cada variante, los frames clave estén ordenados temporalmente y no se repitan.
- **FR-004**: El sistema MUST detectar y extraer, en cada frame clave, los puntos del esqueleto correspondientes a torso, brazos, rasgos generales de la cara y ambas manos.
- **FR-005**: El sistema MUST identificar cada punto extraído con un nombre estable y una posición normalizada respecto del frame.
- **FR-006**: El sistema MUST normalizar todos los frames clave a un tamaño único y estándar.
- **FR-007**: El sistema MUST convertir los frames clave a escala de grises con contraste mejorado.
- **FR-008**: El sistema MUST aplicar un enfoque visual que resalte a la persona y sus manos frente al fondo.
- **FR-009**: El sistema MUST conservar la correspondencia entre cada frame clave y su marca de tiempo en el video original.
- **FR-010**: El sistema MUST empaquetar el resultado en una estructura de datos autocontenida y versionada, lista para la etapa de interpretación.
- **FR-011**: El paquete MUST incluir la referencia al video de origen, la versión del formato, la cantidad de frames y los puntos de esqueleto de cada frame.
- **FR-012**: El paquete MUST declarar explícitamente los puntos o frames con detección parcial o no disponible.
- **FR-013**: El sistema MUST informar el motivo cuando un video no pueda procesarse y MUST NOT entregar un paquete incompleto.
- **FR-014**: El sistema MUST reintentar la detección hasta tres veces ante fallas transitorias antes de cancelar el procesamiento.
- **FR-015**: El sistema MUST registrar métricas básicas de la sesión de análisis, incluyendo frames procesados, frames clave seleccionados y tiempo total de procesamiento.
- **FR-016**: El sistema MUST procesar el video sin requerir intervención manual entre la entrega y la obtención del paquete.
- **FR-017**: El sistema MUST garantizar que el análisis no dependa del audio del video.
- **FR-018**: El sistema MUST organizar cada resultado como una muestra de entrenamiento dentro de la clase de seña correspondiente.
- **FR-019**: El sistema MUST obtener la etiqueta de clase de los archivos de manifiesto del dataset y MUST usar las anotaciones `.eaf` y `.pfsx` como referencia de segmentación y glosa cuando estén disponibles.
- **FR-020**: El sistema MUST conservar en cada muestra la trazabilidad al video de origen, al identificador de muestra del manifiesto y a la anotación de referencia utilizada.
- **FR-021**: El sistema MUST marcar como no etiquetadas aquellas muestras cuyo video no tenga etiqueta en el manifiesto ni anotación de referencia, sin incorporarlas al conjunto de entrenamiento etiquetado.
- **FR-022**: El sistema MUST operar de forma independiente de la aplicación móvil, sin requerir conexión ni integración con ella para producir el dataset.
- **FR-023**: El sistema MUST almacenar la salida de cada variante de muestreo en una carpeta separada por video y por tipo de muestreo.
- **FR-024**: El sistema MUST aplicar el mismo acondicionamiento visual, extracción de esqueleto y empaquetado a las cuatro variantes, de modo que sus resultados sean comparables.
- **FR-025**: El paquete de cada variante MUST declarar el tipo de muestreo utilizado y los criterios de selección aplicados.
- **FR-026**: El sistema MUST analizar únicamente los segmentos temporales anotados como seña cuando el video disponga de anotaciones `.eaf`/`.pfsx`.
- **FR-027**: Cuando el video no tenga segmentos anotados, el sistema MUST analizar el video completo y MUST marcar la muestra como originada en video completo.
- **FR-028**: El paquete MUST declarar si la muestra provino de un segmento anotado o del video completo, incluyendo los límites temporales del segmento cuando aplique.
- **FR-029**: El sistema MUST detectar los videos presentes en `dataset/` que no estén referenciados por ningún manifiesto.
- **FR-030**: Los videos no listados MUST procesarse en modo básico, que incluye únicamente la extracción de frames y keypoints, sin las cuatro variantes de muestreo ni el empaquetado completo del dataset etiquetado.
- **FR-031**: El sistema MUST almacenar las salidas de los videos no listados en un área separada e identificarlas como no etiquetadas y ajenas a los manifiestos.
- **FR-032**: El sistema MUST reportar cuántos videos procesó por manifiesto, cuántos detectó fuera de manifiesto y cuáles no pudo procesar.
- **FR-033**: El sistema MUST guardar, por cada muestra, las imágenes de los frames clave, el archivo de keypoints y los metadatos de la muestra.
- **FR-034**: El sistema MUST ofrecer un modo de ejecución con un único video para probar el filtro y, en ese modo, MUST permitir guardar opcionalmente el video con el esqueleto dibujado.
- **FR-035**: El video con el esqueleto dibujado MUST generarse solo en el modo de video único y MUST NOT formar parte del dataset de entrenamiento por lote.

### Key Entities *(include if feature involves data)*

- **Video de origen**: archivo de una seña entregado por la persona; atributos relevantes: identificador, duración, resolución, frecuencia de cuadros y orientación.
- **Frame clave**: imagen representativa seleccionada del video; atributos: identificador, índice, marca de tiempo y dimensiones normalizadas.
- **Conjunto de puntos de esqueleto**: agrupación de puntos detectados en un frame; incluye grupos de torso, brazos, cara y manos, con nombre, posición normalizada y estado de detección por punto.
- **Sesión de análisis**: ejecución del filtro sobre un video; atributos: identificador, estado (éxito, parcial, fallido), fecha, reintentos y métricas de procesamiento.
- **Paquete de análisis**: entregable final autocontenido y versionado que reúne la sesión, los frames clave y sus puntos de esqueleto para el consumo posterior (entrenamiento o interpretación).
- **Etiqueta de clase**: categoría de seña asignada a una muestra; proviene de los campos de etiqueta del manifiesto y se contrasta con las glosas de las anotaciones de referencia.
- **Anotación de referencia**: registro externo del dataset que describe la seña; incluye el manifiesto de muestras y las anotaciones de segmentación temporal y glosa (`.eaf` y `.pfsx`).
- **Muestra de entrenamiento**: unidad del dataset compuesta por los frames clave, sus puntos de esqueleto y la etiqueta de clase, asociada a un video y a su anotación de origen.
- **Variante de muestreo**: conjunto de frames clave obtenido con una estrategia de selección (uniforme, movimiento, calidad o histograma) para un video; se conserva en su propia carpeta y se compara con las demás variantes del mismo video.
- **Segmento anotado**: intervalo temporal de un video marcado como seña en las anotaciones `.eaf`/`.pfsx`; define el recorte que se analiza y su glosa asociada.
- **Video no listado**: archivo de video presente en `dataset/` que no aparece en ningún manifiesto; se procesa en modo básico y se conserva como material no etiquetado.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Para videos válidos de una seña con una persona visible, el 95% de las variantes generadas entrega entre 13 y 17 frames clave.
- **SC-002**: En al menos el 90% de los frames clave seleccionados se detectan los grupos de torso, brazos y manos cuando la persona está completa en el encuadre.
- **SC-003**: El 100% de los frames de salida de un mismo análisis comparte exactamente las mismas dimensiones, el mismo modo de color y el mismo tratamiento de contraste.
- **SC-004**: El 100% de los paquetes generados supera la validación de formato y declara versión, orden de frames y estado de detección.
- **SC-005**: Un video de hasta 10 segundos se procesa por completo en menos de 30 segundos en el entorno de referencia del proyecto.
- **SC-006**: El 100% de los videos inválidos o no procesables produce un mensaje de error comprensible en menos de 5 segundos y ningún paquete parcial.
- **SC-007**: Al menos el 80% de las fallas transitorias de detección se recupera dentro de los tres reintentos permitidos.
- **SC-008**: Una persona sin conocimientos técnicos puede completar el análisis de un video válido y obtener el paquete sin asistencia en el primer intento.
- **SC-009**: El 100% de las muestras incorporadas al conjunto de entrenamiento etiquetado tiene una clase asignada y trazabilidad verificable al manifiesto y a la anotación de origen.
- **SC-010**: Las muestras sin etiqueta o sin anotación de referencia se identifican como tales en el 100% de los casos y no contaminan el conjunto etiquetado.
- **SC-011**: El 100% de los videos listados en manifiesto genera las cuatro variantes de muestreo, cada una en su carpeta identificable y con su tipo de muestreo declarado.
- **SC-012**: Las cuatro variantes de un mismo video seleccionan al menos el 50% de frames distintos entre sí, de modo que la comparación de calidad aporte información.
- **SC-013**: El 100% de las muestras declara si provino de un segmento anotado o del video completo, y en el primer caso incluye sus límites temporales.
- **SC-014**: Para videos con anotaciones, el 100% de las muestras se genera dentro de los límites de un segmento marcado como seña, sin incluir pausas ni preparación.
- **SC-015**: El 100% de los videos presentes en `dataset/` se clasifica como listado en manifiesto o no listado, y esta condición queda declarada en su salida.
- **SC-016**: Los videos no listados producen frames y keypoints en el 95% de los casos procesables, sin exigir etiqueta ni anotación de referencia.
- **SC-017**: El 100% de las muestras del dataset guarda imágenes de frames clave, keypoints y metadatos.
- **SC-018**: En el modo de video único, el 100% de las ejecuciones que solicitan el video con esqueleto lo genera, y ese video nunca aparece en el dataset de entrenamiento.

## Assumptions

- El video de entrada es un archivo pregrabado; la captura en vivo desde cámara queda fuera del alcance de esta funcionalidad.
- El procesamiento ocurre del lado del servidor, coherente con la arquitectura cliente-servidor del proyecto.
- La cantidad objetivo es de alrededor de 15 frames por variante, con ajuste cuando la duración del video o los límites del segmento no permitan alcanzarla.
- "Rasgos generales de la cara" se refiere a puntos de referencia faciales de baja granularidad, no a identificación biométrica de la persona.
- Se analiza una sola persona por video; ante varias personas se toma la de mayor presencia en el encuadre.
- La detección de puntos se apoya en la capacidad de análisis de video ya disponible en el proyecto basada en MediaPipe; esta especificación describe el comportamiento esperado, no la implementación.
- La etapa de interpretación de la seña (red neuronal) es un consumidor posterior y no forma parte de esta funcionalidad.
- El filtro se usa para construir el conjunto de entrenamiento del modelo y opera de forma independiente de la aplicación móvil; el acople con la app queda fuera de esta funcionalidad.
- Las etiquetas de clase provienen de los archivos de manifiesto del dataset (`lsec_lexical_level_1.0.0` y `lsec_sentence_level_1.0.0`) y se validan contra las glosas de las anotaciones `.eaf` y `.pfsx` cuando están presentes.
- El dataset incluye colecciones con distinto nivel de anotación (`FrasesFrutas`, `LSecFruits_subset`, niveles léxico y de oración); los videos sin manifiesto ni anotación se tratan como no etiquetados.
- La estrategia de partición entrenamiento/validación/prueba se respeta si el manifiesto la define; en su defecto, la muestra se conserva sin partición asignada.
- El muestreo por histograma se interpreta como la selección de frames que maximizan la diversidad de la distribución de luminancia y contraste respecto del resto del video, evitando frames visualmente redundantes.
- Las cuatro variantes de muestreo se conservan para experimentación; la elección de la variante definitiva para entrenar el modelo es una decisión posterior basada en la comparación de calidad.
- El modo básico para videos no listados usa muestreo uniforme y entrega únicamente frames y keypoints; no genera las cuatro variantes ni participa del conjunto etiquetado.
- La detección de videos no listados compara rutas normalizadas y, cuando el manifiesto incluye huella de contenido, también la huella del archivo para evitar duplicados.
- El video con esqueleto dibujado es una ayuda de inspección del modo de video único; no se usa como entrada de entrenamiento ni se genera en el procesamiento por lote.
- El paquete de análisis se entrega en un formato estructurado de texto versionado, consumible por la etapa de interpretación.
- El límite de duración de video procesable se alinea con el máximo de frames por seña definido en los requisitos del sistema (15 a 20 frames por seña).
- No se requiere almacenamiento permanente del video de origen más allá de lo necesario para el análisis y la trazabilidad del paquete.
