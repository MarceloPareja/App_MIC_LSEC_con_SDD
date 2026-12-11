# Feature Specification: Filtro de video y extracción de esqueleto

**Feature Branch**: `004-filtro-mediapipe`

**Created**: 2026-12-06

**Status**: Draft

**Input**: User description: "Implementar un filtro de mediapipe que permita procesar un video para poder obtener información clave, aplicando filtros y extrayendo entre 10 y 15 frames clave de video. De estos frames, se extrae el esqueleto de la parte superior (torso, brazos, y rasgos generales de la cara) y las manos y luego empaqueta esos datos para procesar."

## Clarifications

### Session 2026-12-06

- Q: ¿Cuál debe ser el entregable principal del filtro para que sirva directamente al entrenamiento del modelo? → A: Dataset estructurado por clase (Opción A), con etiquetas de glosa tomadas del manifiesto léxico y del nombre de carpeta de `LSecFruits_subset`.
- Q: ¿Cómo se deben elegir los 10–15 frames clave de cada video para que el conjunto de entrenamiento sea representativo y reproducible? → A: Se generan cuatro variantes de muestreo por video —uniforme temporal, por picos de movimiento, por calidad de detección y por histograma—, cada una en su propia carpeta, para comparar su calidad.
- Q: ¿Qué videos del corpus se procesan? → A: Solo los videos a nivel de glosa: `lsec_lexical_level_1.0.0` y `LSecFruits_subset`. Se excluyen `lsec_sentence_level_1.0.0` y `FrasesFrutas`.
- Q: ¿Cómo se etiquetan los videos de `LSecFruits_subset` si no tienen manifiesto? → A: La etiqueta de glosa se deriva del nombre de la carpeta del video, normalizado a un `class_slug` estable.
- Q: ¿Se usan anotaciones EAF/PFSX o se procesan videos no listados? → A: No. Cada video completo es una muestra; no hay segmentación EAF/PFSX ni barrido de videos fuera de los dos subconjuntos.
- Q: ¿Qué artefactos debe guardar el filtro por cada muestra procesada? → A: Opción A (imágenes de frames clave, keypoints y metadatos), más un modo de video único para probar el funcionamiento que permite guardar el video con el esqueleto dibujado.
- Q: ¿Cómo conciliar el filtro con RQF1 en conteo de frames, video de salida y saturación? → A: Fijar el rango en 10–15 frames por variante, incluir el video procesado con efectos como salida (una vez por muestra) y añadir el filtro de saturación; se mantienen las cuatro variantes.
- Q: ¿En qué orden se aplican los filtros y la detección de MediaPipe? → A: Primero se acondiciona el frame con la cadena `gaussian → saturation → grayscale → focus`; luego MediaPipe detecta sobre ese frame filtrado. La misma imagen filtrada se exporta y se usa para construir `processed.mp4`.
- Q: ¿Cuántos frames mínimo debe aportar un video? → A: Al menos 10 frames válidos por variante. Si el video no los alcanza, se marca `failed` con motivo `insufficient_frames` y no se genera paquete.
- Q: ¿El pipeline procesa la pista de audio? → A: No. Solo se abre y procesa la pista de video; el audio no se lee ni se decodifica en ninguna etapa.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Obtener frames clave y esqueleto de una seña (Priority: P1)

Una persona responsable de preparar datos para entrenamiento entrega un video corto de lengua de señas al sistema. El sistema analiza el video, selecciona entre diez y quince frames representativos y, en cada uno, ubica el esqueleto de la parte superior del cuerpo (torso, brazos y rasgos generales de la cara) y las manos. Al finalizar, la persona recibe una muestra organizada bajo la clase de seña correspondiente —tomada del manifiesto léxico o del nombre de carpeta de `LSecFruits_subset`— con los frames, sus puntos de esqueleto y el video procesado, lista para incorporarse al conjunto de entrenamiento.

**Why this priority**: Es el resultado central de la funcionalidad. Sin la extracción de frames clave y esqueleto no existe materia prima para la etapa de interpretación de la seña.

**Independent Test**: Se puede probar entregando un video de una seña con una persona visible y verificando que se generen entre 10 y 15 frames clave, cada uno con puntos de torso, brazos, cara y manos, y que el paquete resultante esté completo y ordenado.

**Acceptance Scenarios**:

1. **Given** un video válido de una seña con una sola persona visible, **When** la persona solicita el análisis, **Then** el sistema devuelve entre 10 y 15 frames clave ordenados temporalmente y el esqueleto de torso, brazos, cara y manos de cada frame.
2. **Given** un video ya analizado, **When** la persona consulta el resultado, **Then** el paquete incluye la referencia al video de origen, la marca de tiempo de cada frame y el estado de éxito del procesamiento.
3. **Given** un video en el que las manos no son detectables en algunos frames, **When** el sistema completa el análisis, **Then** el paquete indica qué frames tienen detección parcial y conserva el resto de los puntos detectados.
4. **Given** un video léxico registrado en el manifiesto con su etiqueta, **When** se completa el análisis, **Then** la muestra se archiva bajo la clase indicada y conserva la trazabilidad al manifiesto de origen.
5. **Given** un video de `LSecFruits_subset`, **When** se completa el análisis, **Then** la muestra se archiva bajo la glosa derivada del nombre de su carpeta y conserva la ruta de origen.
6. **Given** un video válido de una seña, **When** se completa el análisis, **Then** se generan las variantes uniforme, movimiento, calidad e histograma en carpetas separadas, cada una con entre 10 y 15 frames y su tipo de muestreo declarado.
7. **Given** un video de cualquiera de los dos subconjuntos, **When** se analiza, **Then** la muestra proviene del video completo y declara explícitamente ese origen.
8. **Given** un video sin etiqueta válida dentro de los subconjuntos seleccionados, **When** se analiza, **Then** el sistema lo reporta como no etiquetado y no lo incorpora al conjunto de entrenamiento etiquetado.
9. **Given** un video de `lsec_sentence_level_1.0.0` o de `FrasesFrutas`, **When** se ejecuta el procesamiento, **Then** el sistema lo ignora por estar fuera del alcance y no genera salidas para él.
10. **Given** una ejecución completa, **When** termina, **Then** el reporte indica cuántos videos se procesaron por subconjunto y cuáles fallaron.
11. **Given** una prueba con un único video, **When** se solicita guardar el video con el esqueleto dibujado, **Then** el sistema genera ese video además de los frames y keypoints, sin incorporarlo al dataset de entrenamiento.

---

### User Story 2 - Acondicionar visualmente los frames para un análisis consistente (Priority: P2)

Antes de extraer el esqueleto, el sistema acondiciona cada frame: aplica un tamaño único y estándar, saturación, escala de grises con contraste mejorado y un enfoque visual que resalta a la persona y sus manos. La detección de MediaPipe se ejecuta sobre ese frame ya acondicionado, y la misma imagen filtrada se usa para exportar los frames y construir el video procesado. Esto permite que videos grabados con distintos dispositivos o iluminación produzcan resultados comparables y que la detección aproveche el realce visual.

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

- Video con menos de 10 frames válidos: se rechaza como no procesable con motivo `insufficient_frames` y no se genera paquete.
- Video de duración muy larga: se ajusta la selección de frames al rango objetivo sin superar el límite de frames procesables. Si el video es demasiado corto para aportar 10 frames válidos, se rechaza con `insufficient_frames`.
- Más de una persona visible: se analiza a la persona principal (la de mayor presencia en el encuadre) y se advierte la ambigüedad.
- Persona parcialmente fuera del encuadre o de espaldas: se conservan los puntos detectables y se marcan como no disponibles los que queden fuera.
- Manos ocluidas o fuera de cuadro: el frame se conserva con detección parcial de manos.
- Video sin audio o con audio irrelevante: el análisis no depende del audio y continúa con normalidad.
- Rotación o espejado del video: la orientación se normaliza antes del análisis.
- Reintentos agotados: no se entrega paquete parcial; se reporta el fallo y se permite reintentar manualmente desde el inicio.
- Video de `LSecFruits_subset` sin manifiesto: se etiqueta desde el nombre de su carpeta y se procesa como una muestra completa.
- Video de `lsec_sentence_level_1.0.0` o de `FrasesFrutas`: se ignora por estar fuera del alcance de glosa.
- Video léxico referenciado en el manifiesto pero ausente en disco: se reporta como no procesable sin detener el resto del lote.
- Video presente en disco pero no referenciado por el manifiesto léxico: se ignora, salvo que pertenezca a `LSecFruits_subset`.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: El sistema MUST aceptar un video de una seña como entrada y validar que sea legible antes de procesarlo.
- **FR-002**: El sistema MUST generar, para cada video válido de los subconjuntos `lexical_level` y `fruits_subset`, cuatro variantes de selección de frames clave, cada una con entre diez y quince frames: uniforme temporal, por picos de movimiento, por calidad de detección y por histograma. Las estrategias de conteo fijo usan el objetivo configurado dentro de ese rango; las estrategias variables devuelven entre diez y quince frames. Si el video no permite al menos diez frames válidos, el sistema MUST marcar el video como `failed` con motivo `insufficient_frames` y MUST NOT generar paquete.
- **FR-003**: El sistema MUST garantizar que, dentro de cada variante, los frames clave estén ordenados temporalmente y no se repitan.
- **FR-004**: El sistema MUST detectar y extraer, en cada frame clave ya acondicionado, los puntos del esqueleto correspondientes a torso, brazos, rasgos generales de la cara y ambas manos.
- **FR-005**: El sistema MUST identificar cada punto extraído con un nombre estable y una posición normalizada respecto del frame.
- **FR-006**: El sistema MUST normalizar todos los frames clave a un tamaño único y estándar.
- **FR-007**: El sistema MUST convertir los frames clave a escala de grises con contraste mejorado.
- **FR-008**: El sistema MUST aplicar un enfoque visual que resalte a la persona y sus manos frente al fondo.
- **FR-009**: El sistema MUST conservar la correspondencia entre cada frame clave y su marca de tiempo en el video original.
- **FR-010**: El sistema MUST empaquetar el resultado en una estructura de datos autocontenida y versionada que incluya las imágenes de frames, los keypoints, los metadatos y el video procesado con efectos, lista para la etapa de entrenamiento.
- **FR-011**: El paquete MUST incluir la referencia al video de origen, la versión del formato, la cantidad de frames y los puntos de esqueleto de cada frame.
- **FR-012**: El paquete MUST declarar explícitamente los puntos o frames con detección parcial o no disponible.
- **FR-013**: El sistema MUST informar el motivo cuando un video no pueda procesarse y MUST NOT entregar un paquete incompleto.
- **FR-014**: El sistema MUST reintentar la detección hasta tres veces ante fallas transitorias antes de cancelar el procesamiento.
- **FR-015**: El sistema MUST registrar métricas básicas de la sesión de análisis, incluyendo frames procesados, frames clave seleccionados, tiempo total de procesamiento y cobertura de grupos detectados.
- **FR-016**: El sistema MUST procesar el video sin requerir intervención manual entre la entrega y la obtención del paquete.
- **FR-017**: El sistema MUST procesar únicamente la pista de video y MUST NOT leer ni decodificar la pista de audio; la disponibilidad o ausencia de audio no debe alterar el resultado.
- **FR-018**: El sistema MUST organizar cada resultado como una muestra de entrenamiento dentro de la clase de seña correspondiente.
- **FR-019**: El sistema MUST obtener la etiqueta de glosa del campo `label_clean` del manifiesto léxico y, para `LSecFruits_subset`, del nombre de la carpeta del video normalizado a un `class_slug` estable. El sistema MUST NOT usar anotaciones `.eaf` ni `.pfsx` en este alcance.
- **FR-020**: El sistema MUST conservar en cada muestra la trazabilidad al video de origen y al manifiesto léxico o ruta de carpeta que aportó la etiqueta.
- **FR-021**: El sistema MUST marcar como no etiquetadas aquellas muestras de los subconjuntos seleccionados que no tengan una etiqueta de glosa válida, sin incorporarlas al conjunto de entrenamiento etiquetado.
- **FR-022**: El sistema MUST operar de forma independiente de la aplicación móvil, sin requerir conexión ni integración con ella para producir el dataset.
- **FR-023**: El sistema MUST almacenar la salida de cada variante de muestreo en una carpeta separada por video y por tipo de muestreo.
- **FR-024**: El sistema MUST aplicar el mismo acondicionamiento visual, ejecutar la detección sobre ese frame acondicionado y usar la misma imagen filtrada en el empaquetado de las cuatro variantes, de modo que sus resultados sean comparables.
- **FR-025**: El paquete de cada variante MUST declarar el tipo de muestreo utilizado y los criterios de selección aplicados.
- **FR-026**: El sistema MUST analizar cada video completo como una única muestra, sin recortes por segmentos anotados.
- **FR-027**: El sistema MUST marcar todas las muestras con origen `full_video`.
- **FR-028**: El paquete MUST declarar que la muestra proviene del video completo e incluir la duración del video.
- **FR-029**: El sistema MUST limitar el inventario a los videos de `lsec_lexical_level_1.0.0` y `LSecFruits_subset`.
- **FR-030**: El sistema MUST etiquetar los videos léxicos con `label_clean` y los videos de `LSecFruits_subset` con el nombre de su carpeta normalizado a `class_slug`.
- **FR-031**: El sistema MUST ignorar los videos de `lsec_sentence_level_1.0.0`, `FrasesFrutas` y cualquier otra ruta fuera de los dos subconjuntos, sin generar salidas para ellos.
- **FR-032**: El sistema MUST reportar cuántos videos procesó por subconjunto (`lexical_level` y `fruits_subset`) y cuáles no pudo procesar.
- **FR-033**: El sistema MUST guardar, por cada muestra, las imágenes de los frames clave, el archivo de keypoints, los metadatos de la muestra y el video procesado con los efectos aplicados.
- **FR-034**: El sistema MUST ofrecer un modo de ejecución con un único video para probar el filtro y, en ese modo, MUST permitir guardar opcionalmente el video con el esqueleto dibujado.
- **FR-035**: El video de inspección con el esqueleto dibujado MUST generarse solo en el modo de video único y MUST NOT incorporarse al dataset de entrenamiento.
- **FR-036**: El sistema MUST aplicar un ajuste de saturación al frame de trabajo, antes de la conversión a escala de grises y antes de la detección de MediaPipe, y MUST usar esa misma imagen filtrada para los frames exportados y para el video procesado.
- **FR-037**: El video procesado con efectos MUST guardarse una vez por muestra y MUST NOT duplicarse por cada variante de muestreo.
- **FR-038**: El sistema MUST ejecutar la detección de landmarks después de la cadena `gaussian → saturation → grayscale → focus`, sobre la misma imagen filtrada que se exporta, para que detección, frames y video procesado compartan el mismo acondicionamiento.

### Key Entities *(include if feature involves data)*

- **Video de origen**: archivo de una seña entregado por la persona; atributos relevantes: identificador, duración, resolución, frecuencia de cuadros y orientación.
- **Frame clave**: imagen representativa seleccionada del video; atributos: identificador, índice, marca de tiempo y dimensiones normalizadas.
- **Conjunto de puntos de esqueleto**: agrupación de puntos detectados en un frame; incluye grupos de torso, brazos, cara y manos, con nombre, posición normalizada y estado de detección por punto.
- **Sesión de análisis**: ejecución del filtro sobre un video; atributos: identificador, estado (éxito, parcial, fallido), fecha, reintentos y métricas de procesamiento.
- **Paquete de análisis**: entregable final autocontenido y versionado que reúne la sesión, los frames clave y sus puntos de esqueleto para el consumo posterior (entrenamiento o interpretación).
- **Etiqueta de glosa**: categoría de seña asignada a una muestra; proviene de `label_clean` del manifiesto léxico o del nombre de carpeta de `LSecFruits_subset` normalizado a `class_slug`.
- **Fuente de etiqueta**: registro que aporta la glosa; puede ser el manifiesto léxico o la carpeta de `LSecFruits_subset`.
- **Muestra de entrenamiento**: unidad del dataset compuesta por los frames clave, sus puntos de esqueleto y la etiqueta de glosa, asociada a un video y a su fuente de etiqueta.
- **Variante de muestreo**: conjunto de frames clave obtenido con una estrategia de selección (uniforme, movimiento, calidad o histograma) para un video; se conserva en su propia carpeta y se compara con las demás variantes del mismo video.
- **Subconjunto de glosa**: colección de videos etiquetados a nivel de glosa; en este alcance comprende `lexical_level` y `fruits_subset`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: El 100% de las variantes con `status = ok` contiene entre 10 y 15 frames clave; los videos que no aportan al menos 10 frames válidos se reportan como `failed` y no generan paquete.
- **SC-002**: En al menos el 90% de los frames evaluables se detectan los grupos de torso, brazos y manos cuando la persona está completa en el encuadre. La cobertura se calcula como frames con los grupos presentes dividido entre frames evaluables y se reporta en las métricas de la sesión.
- **SC-003**: El 100% de los frames de salida de un mismo análisis comparte exactamente las mismas dimensiones, el mismo modo de color y el mismo tratamiento de contraste.
- **SC-004**: El 100% de los paquetes generados supera la validación de formato y declara versión, orden de frames y estado de detección.
- **SC-005**: Un video de hasta 10 segundos se procesa por completo en menos de 30 segundos en el entorno de referencia del proyecto.
- **SC-006**: El 100% de los videos inválidos o no procesables produce un mensaje de error comprensible en menos de 5 segundos y ningún paquete parcial.
- **SC-007**: Al menos el 80% de las fallas transitorias de detección se recupera dentro de los tres reintentos permitidos.
- **SC-008**: Una persona sin conocimientos técnicos puede completar el análisis de un video válido y obtener el paquete sin asistencia en el primer intento.
- **SC-009**: El 100% de las muestras incorporadas al conjunto de entrenamiento etiquetado tiene una clase asignada y trazabilidad verificable al manifiesto léxico o a la carpeta de `LSecFruits_subset`.
- **SC-010**: Las muestras sin etiqueta de glosa válida se identifican como tales en el 100% de los casos y no contaminan el conjunto etiquetado.
- **SC-011**: El 100% de los videos procesables de los dos subconjuntos —es decir, con al menos 10 frames válidos— genera las cuatro variantes de muestreo, cada una en su carpeta identificable y con su tipo de muestreo declarado.
- **SC-012**: El 100% de las variantes se genera de forma independiente con su estrategia declarada. El solapamiento de frames entre variantes está permitido y no se usa como criterio de rechazo, porque la comparación busca identificar qué estrategia produce el mejor resultado aunque las selecciones coincidan total o parcialmente.
- **SC-013**: El 100% de las muestras declara que provino del video completo e incluye la duración del video.
- **SC-014**: El 100% de las muestras se procesa sobre el video completo, sin recortes por segmentos anotados.
- **SC-015**: El 100% de los videos de `lsec_lexical_level_1.0.0` y `LSecFruits_subset` se clasifica correctamente como `lexical_level` o `fruits_subset`, y esta condición queda declarada en su salida.
- **SC-016**: Los videos de `LSecFruits_subset` producen frames, keypoints y video procesado con efectos en el 95% de los casos procesables, con etiqueta derivada de su carpeta.
- **SC-017**: El 100% de las muestras del dataset guarda imágenes de frames clave, keypoints, metadatos y el video procesado con efectos.
- **SC-018**: En el modo de video único, el 100% de las ejecuciones que solicitan el video con esqueleto lo genera, y ese video de inspección nunca aparece en el dataset de entrenamiento.
- **SC-019**: El 100% de los videos procesados con efectos se guarda una sola vez por muestra, sin duplicarse entre las cuatro variantes.

## Assumptions

- El video de entrada es un archivo pregrabado; la captura en vivo desde cámara queda fuera del alcance de esta funcionalidad.
- El procesamiento ocurre del lado del servidor, coherente con la arquitectura cliente-servidor del proyecto.
- La cantidad objetivo es de 15 frames por variante, con un mínimo obligatorio de 10; si el video no aporta al menos 10 frames válidos, se marca `failed` con motivo `insufficient_frames` y no se generan variantes por conteo insuficiente. `partial` queda reservado para detección incompleta de grupos, no para falta de frames.
- "Rasgos generales de la cara" se refiere a puntos de referencia faciales de baja granularidad, no a identificación biométrica de la persona.
- Se analiza una sola persona por video; ante varias personas se toma la de mayor presencia en el encuadre.
- La detección de puntos se apoya en la capacidad de análisis de video ya disponible en el proyecto basada en MediaPipe; esta especificación describe el comportamiento esperado, no la implementación.
- El acondicionamiento visual se aplica antes de la detección: MediaPipe recibe el frame filtrado y la misma imagen filtrada se exporta y se usa en `processed.mp4`.
- El pipeline abre únicamente el stream de video; no decodifica ni procesa la pista de audio.
- La etapa de interpretación de la seña (red neuronal) es un consumidor posterior y no forma parte de esta funcionalidad.
- El filtro se usa para construir el conjunto de entrenamiento del modelo y opera de forma independiente de la aplicación móvil; el acople con la app queda fuera de esta funcionalidad.
- Las etiquetas de glosa provienen de `label_clean` del manifiesto léxico y del nombre de carpeta de `LSecFruits_subset`; no se usan anotaciones `.eaf` ni `.pfsx`.
- El corpus de trabajo se limita a `lsec_lexical_level_1.0.0` (1.142 videos) y `LSecFruits_subset` (76 videos), para un total de 1.218 videos. `lsec_sentence_level_1.0.0` y `FrasesFrutas` quedan fuera de alcance.
- `LSecFruits_subset` no tiene manifiesto; su etiqueta se deriva del nombre de la carpeta y se normaliza a `class_slug`.
- La estrategia de partición entrenamiento/validación/prueba se respeta si el manifiesto léxico la define; en su defecto, la muestra se conserva sin partición asignada.
- El muestreo por histograma se interpreta como la selección de frames que maximizan la diversidad de la distribución de luminancia y contraste respecto del resto del video, evitando frames visualmente redundantes.
- Las cuatro variantes de muestreo se conservan para experimentación; la elección de la variante definitiva para entrenar el modelo es una decisión posterior basada en la comparación de calidad.
- Todas las muestras se extraen del video completo; no hay segmentación temporal ni recortes.
- El video con esqueleto dibujado es una ayuda de inspección del modo de video único; no se usa como entrada de entrenamiento ni se genera en el procesamiento por lote.
- El video procesado con efectos forma parte de los artefactos del dataset y se guarda una sola vez por muestra para no cuadruplicar el almacenamiento entre variantes.
- El paquete de análisis se entrega en un formato estructurado de texto versionado, consumible por la etapa de interpretación.
- El límite de duración de video procesable se alinea con el rango de frames por seña definido en los requisitos del sistema (10 a 15 frames por seña).
- No se requiere almacenamiento permanente del video de origen más allá de lo necesario para el análisis y la trazabilidad del paquete.
