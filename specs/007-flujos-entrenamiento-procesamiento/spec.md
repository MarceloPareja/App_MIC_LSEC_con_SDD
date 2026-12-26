# Feature Specification: Flujos separados de entrenamiento y procesamiento del pipeline visual

**Feature Branch**: `007-flujos-entrenamiento-procesamiento`

**Created**: 2026-12-26

**Status**: Draft

**Input**: User description: "Genera 2 flujos separados para el pipeline de visión, un flujo de entrenamiento y un flujo de procesamiento. El flujo de entrenamiento maneja las siguientes etapas: Recibe videos del dataset, aplica los filtros para aclarar la imagen y mejorar la detección, extrae los keypoints con MediaPipe, aplica una técnica de extracción de frames (sampling) [Configurable], luego aplica una o varias técnicas de aumentación de datos sobre los frames extraídos [Configurable], finalmente realiza el procesamiento en el modelo, donde se pueden configurar los epochs y los splits, y devuelve métricas de evaluación. El flujo de procesamiento recibe un video normal, aplica los filtros para aclarar la imagen y mejorar la detección, y extrae los keypoints de mediapipe, luego aplica la extracción de frames con la estrategia configurada en el flujo de entrenamiento, y envía estos datos al modelo ya entrenado para obtener como resultado la predicción de seña junto con valores de confianza."

## Clarifications

### Session 2026-12-26

- Q: ¿Qué entradas acepta el flujo de procesamiento y dónde se ejecuta? → A: Acepta video grabado y stream en vivo, y se ejecuta en el backend Python, fuera de la app móvil.
- Q: ¿Sobre qué datos y con qué catálogo se aplica la aumentación? → A: Solo sobre secuencias de keypoints. Catálogo inicial geométrico: espejado horizontal, rotación o angulado ligero menor a 15°, traslación de hasta 15 px en X y Y (positivos y negativos) y escala de hasta 15 %. Las transformaciones `rotacion_perspectiva` y `rotacion_articulaciones` quedan pospuestas para iteraciones posteriores.
- Q: ¿Se incluyen las transformaciones de perspectiva y de solo articulaciones en el catálogo inicial? → A: No. Se omiten por el momento `rotacion_perspectiva` y `rotacion_articulaciones`; podrán incorporarse en iteraciones futuras tras definir su transformación geométrica exacta.
- Q: ¿Cómo se relacionan los splits configurables con la regla de particiones de la especificación 006? → A: Se parametriza la regla anterior modificando el mínimo de videos por glosa a 2, manteniendo la exclusión de glosas con 1 solo video.
- Q: ¿Cómo se delimita una seña en un stream en vivo? → A: La detección automática de inicio y fin de la seña corresponde a iteraciones posteriores del modelo de reconocimiento; por ahora el flujo de procesamiento deduce el inicio y el fin particionando el stream en ventanas de tiempo de 1 s.
- Q: ¿Cómo se aplican las técnicas de aumentación a cada muestra de entrenamiento? → A: Se generan copias por cada técnica individual configurada y por cada combinación de técnicas configuradas; por ejemplo, con espejado y rotación se generan 3 copias: espejado, rotación y espejado+rotación.
- Q: ¿Cómo se expone el flujo de procesamiento en el backend Python? → A: Como comando o ejecutable local del backend Python que recibe una ruta de video o una fuente de stream y devuelve el resultado por salida estándar o archivo estructurado; la conexión con la app móvil queda para iteraciones futuras.
- Q: ¿Qué valores de confianza devuelve el flujo de procesamiento? → A: La confianza de la glosa predicha y la distribución completa de probabilidades para cada glosa del vocabulario del modelo.
- Q: ¿Los valores de exactitud del entrenamiento son bloqueantes para considerar cumplidos los requisitos? → A: No. Los valores de exactitud y demás métricas se reportan como línea base para refinar la clasificación y detección del modelo mediante prueba y error; no bloquean la aceptación del flujo.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Entrenar el clasificador con muestreo y aumento configurables (Priority: P1)

La persona responsable del modelo entrega los videos etiquetados del dataset y elige cómo se extraen los frames y qué técnicas de aumento se aplican. El sistema acondiciona cada video con filtros visuales, extrae los keypoints con MediaPipe, aplica la estrategia de muestreo y las aumentaciones configuradas, entrena el modelo con los epochs y splits indicados y devuelve un informe de métricas de evaluación junto con la configuración efectiva usada.

**Why this priority**: Es el núcleo de la propuesta: sin un flujo de entrenamiento configurable no existe paquete de modelo entrenado ni informe de evaluación que consuma el flujo de procesamiento.

**Independent Test**: Con un conjunto autorizado de videos etiquetados y una configuración dada (estrategia de muestreo, aumentaciones, epochs y splits), ejecutar el flujo de entrenamiento y comprobar que se generan el paquete del modelo, el registro de configuración efectiva y el informe con las métricas requeridas.

**Acceptance Scenarios**:

1. **Given** videos etiquetados válidos del dataset y una configuración de entrenamiento, **When** se ejecuta el flujo de entrenamiento, **Then** el sistema aplica los filtros visuales, extrae los keypoints de MediaPipe, aplica la estrategia de muestreo elegida, aplica las aumentaciones configuradas, entrena el modelo con los epochs y splits indicados y devuelve el informe de métricas.
2. **Given** dos configuraciones distintas de estrategia de muestreo sobre los mismos videos, **When** se ejecutan, **Then** cada informe registra la estrategia aplicada y las muestras extraídas difieren según la estrategia sin requerir cambios de código.
3. **Given** una o varias técnicas de aumento configuradas, **When** se ejecuta el entrenamiento, **Then** las aumentaciones se aplican solo a las muestras de entrenamiento y quedan registradas con sus parámetros en la configuración efectiva.
4. **Given** un valor inválido de epochs o de splits (cero, negativo, proporciones que no suman el total o particiones sin muestras), **When** se intenta ejecutar el flujo, **Then** el sistema rechaza la ejecución con un mensaje que indica el valor inválido y no guarda un modelo parcial.
5. **Given** un video del dataset con menos de diez frames válidos, **When** se ejecuta el flujo, **Then** el video se reporta como no procesable con motivo explícito y el resto del lote continúa.

---

### User Story 2 - Predecir la seña y su confianza sobre un video nuevo (Priority: P1)

Una persona entrega un video que no pertenece al dataset y obtiene la seña predicha junto con sus valores de confianza. El flujo de procesamiento acondiciona el video con los mismos filtros, extrae los keypoints de MediaPipe, aplica exactamente la estrategia de muestreo y la normalización registradas en el entrenamiento del modelo y entrega el resultado al modelo ya entrenado sin reentrenarlo.

**Why this priority**: Es el valor observable del sistema: reconocer una seña sobre video real usando el modelo entrenado y la estrategia acordada en entrenamiento.

**Independent Test**: Con un paquete de modelo entrenado válido y un video externo, ejecutar el flujo de procesamiento y comprobar que devuelve una glosa del vocabulario con confianza, o un estado indeterminado con motivo, usando la estrategia de muestreo registrada en el entrenamiento.

**Acceptance Scenarios**:

1. **Given** un modelo entrenado válido y un video externo o stream en vivo procesable, **When** se ejecuta el flujo de procesamiento, **Then** el sistema aplica los filtros, extrae keypoints con MediaPipe, muestrea con la estrategia configurada en el entrenamiento, envía los datos normalizados al modelo y devuelve la glosa predicha con sus valores de confianza.
2. **Given** un modelo entrenado con una estrategia de muestreo concreta, **When** se procesa un video, **Then** el muestreo aplicado coincide con la estrategia registrada en el entrenamiento y el resultado identifica el modelo y la configuración usados.
3. **Given** un video cuya detección es insuficiente, cuya glosa queda fuera del vocabulario del modelo o cuya confianza es menor al umbral, **When** se procesa, **Then** el sistema devuelve un estado indeterminado con motivo explícito y no confirma una glosa.
4. **Given** un video o un paquete de modelo incompatible con la configuración de entrenamiento, **When** se procesa, **Then** el sistema rechaza la solicitud con un mensaje claro sin modificar el modelo ni el dataset.
5. **Given** un archivo ilegible o corrupto, **When** se procesa, **Then** el sistema informa el error de forma comprensible y no produce una predicción parcial.

---

### User Story 3 - Mantener trazabilidad y consistencia entre ambos flujos (Priority: P2)

La persona responsable de calidad revisa que el flujo de procesamiento use la misma preparación registrada en el entrenamiento y que las particiones no filtren información entre entrenamiento, validación y prueba. Cada resultado permite identificar el video de origen, el modelo y la configuración efectiva aplicada.

**Why this priority**: Protege la validez de las métricas y evita que el modelo se degrade en uso real por diferencias de preprocesamiento o fugas de datos.

**Independent Test**: Ejecutar un entrenamiento con configuración registrada y luego procesar un video; comprobar que la configuración efectiva del procesamiento coincide con la del entrenamiento y que ninguna variante o duplicado de un video cruza particiones.

**Acceptance Scenarios**:

1. **Given** un entrenamiento completado, **When** se inspecciona la configuración efectiva registrada, **Then** contiene estrategia de muestreo, aumentaciones y parámetros, epochs, splits, versión de normalización, vocabulario y semilla.
2. **Given** un mismo video con varias variantes o copias detectadas por hash, **When** se generan las particiones, **Then** todas permanecen en la misma partición y ninguna cruza entre entrenamiento, validación y prueba.
3. **Given** una misma configuración, semilla y conjunto de datos, **When** se repite el entrenamiento, **Then** las particiones y los muestreos se reproducen de forma determinista y las métricas son comparables.

---

### Edge Cases

- Video con menos de diez frames válidos o duración insuficiente para la estrategia de muestreo: se reporta como no procesable con motivo y no genera muestra parcial.
- Manos, rostro o brazos ausentes u ocluidos en algunos frames: se conservan los puntos detectables, se marcan los ausentes de forma explícita y la cobertura se reporta; cobertura insuficiente produce estado indeterminado.
- Stream en vivo interrumpido o con menos frames válidos que la estrategia de muestreo requiere: se informa el motivo de forma comprensible y no se emite una predicción parcial sin estado indeterminado.
- Stream en vivo con una partición de 1 s incompleta o sin frames suficientes para la estrategia de muestreo: esa partición no produce una glosa confirmada y se reporta como indeterminada o no procesable con motivo.
- Glosa con exactamente dos videos independientes: se incluye en la evaluación con al menos un video reservado para prueba y otro para entrenamiento, sin validación independiente, y el informe lo declara explícitamente; una glosa con un solo video queda excluida con motivo.
- Video con más de una persona o persona parcialmente fuera del encuadre: se aplica la regla existente de persona principal y se advierte la ambigüedad.
- Rotación o espejado declarado por el video: se normaliza la orientación antes del análisis y se conserva la geometría entre keypoints y frames.
- Configuración de aumentación vacía: el flujo de entrenamiento es válido sin aumentaciones.
- Configuración de aumentación que produzca duplicados exactos respecto del original: se registra la transformación aplicada y no altera la agrupación por video original en las particiones.
- Varias técnicas de aumentación configuradas: se generan copias por cada técnica individual y por cada combinación no vacía (hasta 2^k − 1 copias con k técnicas), todas agrupadas con el video original en la misma partición y sin aplicarse a validación ni prueba.
- Epochs no entero, negativo o cero; splits con proporción cero para entrenamiento o sin ejemplos por clase en validación/prueba: se rechaza la configuración con mensaje accionable.
- Paquete de modelo incompatible, ausente o con versión de configuración desconocida: el flujo de procesamiento rechaza la ejecución sin predicción parcial.
- Video de una clase fuera del vocabulario del modelo entrenado: el resultado queda indeterminado con motivo, no se inventa una glosa.
- Fallo transitorio de detección de MediaPipe: se reintenta hasta tres veces y, si persiste, se reporta el fallo sin paquete parcial.
- Dataset o directorio de entrada vacío: el flujo reporta el estado vacío con conteos en cero, sin error no controlado.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: El sistema MUST exponer dos flujos separados e identificables —entrenamiento y procesamiento— que compartan la definición versionada de filtros, extracción de keypoints y normalización.
- **FR-002**: El flujo de entrenamiento MUST aceptar videos etiquetados del dataset correspondientes a glosas individuales de `lexical_level` y `LSecFruits_subset`, conservando trazabilidad al video de origen y a la etiqueta.
- **FR-003**: El flujo de entrenamiento MUST aplicar los filtros visuales de aclarado y mejora de detección antes de la extracción de keypoints, y la misma imagen filtrada MUST usarse para los frames exportados y la extracción, de modo que las coordenadas de keypoints correspondan al frame procesado.
- **FR-004**: El flujo de entrenamiento MUST extraer los keypoints con MediaPipe de los grupos de pose, rostro y ambas manos, distinguiendo puntos válidos, ausentes y su visibilidad.
- **FR-005**: El flujo de entrenamiento MUST permitir configurar la técnica de extracción de frames (sampling) entre las estrategias soportadas, sin modificar código, y aplicar la estrategia elegida a cada video para obtener entre 10 y 15 frames clave.
- **FR-006**: El flujo de entrenamiento MUST permitir configurar cero, una o varias técnicas de aumentación de datos sobre las secuencias de keypoints extraídas, con sus parámetros, y aplicarlas únicamente a las muestras de la partición de entrenamiento. Para cada muestra de entrenamiento, MUST generar copias aumentadas reproducibles por cada técnica individual configurada y por cada combinación no vacía de técnicas configuradas, en un orden de aplicación registrado (por ejemplo, con espejado y rotación: espejado, rotación y espejado+rotación = 3 copias).
- **FR-007**: El flujo de entrenamiento MUST permitir configurar el número de epochs y los splits de entrenamiento, validación y prueba, validar los valores antes de ejecutar y registrar la configuración efectiva.
- **FR-008**: Las particiones configurables MUST conservar la agrupación por video original y hash: ninguna variante, aumentación, duplicado o copia de un mismo video puede cruzar entre entrenamiento, validación y prueba.
- **FR-009**: El flujo de entrenamiento MUST fijar y registrar una semilla reproducible para muestreo, aumentación y particiones, de modo que una misma configuración y conjunto de datos produzcan resultados deterministas.
- **FR-010**: El flujo de entrenamiento MUST entrenar el modelo con los epochs y splits configurados y guardar un paquete de modelo entrenado que incluya vocabulario, orden de puntos, versión de normalización, configuración efectiva y firmas necesarias para la inferencia.
- **FR-011**: El flujo de entrenamiento MUST devolver un informe de evaluación con exactitud, precisión, exhaustividad, F1 y soporte por clase, matriz de confusión, cobertura por grupo, exclusiones con motivo y configuración efectiva; las predicciones indeterminadas cuentan como errores en la exactitud.
- **FR-012**: El flujo de procesamiento MUST ejecutarse en el backend Python, fuera de la app móvil, y aceptar como entradas tanto un video grabado como un stream en vivo. En stream en vivo, MUST delimitar la seña mediante particiones de tiempo de 1 s; la detección automática de inicio y fin queda para iteraciones posteriores del modelo de reconocimiento. El flujo MUST exponerse como comando o ejecutable local del backend que recibe una ruta de video o una fuente de stream y devuelve el resultado por salida estándar o archivo estructurado; la conexión de red con la app móvil queda fuera de esta iteración.
- **FR-013**: El flujo de procesamiento MUST aplicar los mismos filtros visuales y la extracción de keypoints con MediaPipe definidos en el flujo de entrenamiento.
- **FR-014**: El flujo de procesamiento MUST aplicar la estrategia de extracción de frames registrada por el entrenamiento del modelo cargado; si el paquete no declara estrategia o es incompatible, MUST rechazar la solicitud con motivo explícito.
- **FR-015**: El flujo de procesamiento MUST aplicar la misma versión de normalización usada en el entrenamiento y reconstruir la entrada del modelo con la misma dimensión y orden de puntos, distinguiendo puntos ausentes.
- **FR-016**: El flujo de procesamiento MUST enviar los datos al modelo ya entrenado sin reentrenarlo ni modificar el dataset, y devolver la glosa predicha junto con su valor de confianza y la distribución completa de probabilidades para cada glosa del vocabulario del modelo.
- **FR-017**: El flujo de procesamiento MUST devolver un estado indeterminado con motivo cuando la cobertura sea insuficiente, la confianza sea inferior al umbral del modelo o la glosa esté fuera del vocabulario, sin confirmar una predicción.
- **FR-018**: Cada resultado del flujo de procesamiento MUST incluir identificador de la solicitud o secuencia, glosa cuando corresponda, confianza de la glosa predicha, distribución completa de probabilidades por glosa del vocabulario, estado, motivo cuando aplique, versión del modelo y configuración de procesamiento aplicada.
- **FR-019**: Ambos flujos MUST exponer su configuración mediante una interfaz documentada sin cambios de código y registrar por ejecución la configuración efectiva con un identificador reproducible.
- **FR-020**: Ambos flujos MUST manejar entradas inválidas, archivos corruptos, fallos de detección y configuraciones incompatibles con mensajes accionables y sin producir salidas parciales o corruptas.
- **FR-021**: El sistema NO MUST versionar videos, frames, keypoints reales, modelos entrenados ni datos personales; las salidas MUST escribirse solo en las raíces autorizadas configuradas.
- **FR-022**: La configuración de splits MUST parametrizar la regla de particiones de la especificación 006: proporciones y semilla configurables, agrupación obligatoria por video original y hash, mínimo de dos videos independientes por glosa para ser elegible y exclusión de glosas con un solo video; con exactamente dos videos, uno se reserva para prueba y otro para entrenamiento y el informe declara la ausencia de validación independiente.
- **FR-023**: El catálogo inicial de aumentaciones MUST aplicarse solo sobre secuencias de keypoints e incluir transformaciones geométricas configurables: espejado horizontal, rotación o angulado ligero menor a 15°, traslación de hasta 15 px en X y en Y positivos y negativos y escala de hasta 15 %. Las transformaciones de perspectiva (`rotacion_perspectiva`) y de solo articulaciones (`rotacion_articulaciones`) quedan fuera de esta iteración.
- **FR-024**: El informe de evaluación MUST incluir representaciones visuales de las métricas —como matriz de confusión, métricas por clase, curvas de precisión-exhaustividad o ROC cuando existan probabilidades, e historial de entrenamiento— generadas preferentemente con scikit-learn y guardadas como imágenes referenciadas desde el informe.
- **FR-025**: Cada ejecución de entrenamiento MUST generar un informe Markdown dentro de `ejecuciones-modelo/` con la configuración efectiva usada, los resultados obtenidos y secciones con marcadores y carpeta de capturas para insertar evidencia visual de la ejecución; las ejecuciones generadas y las capturas no MUST versionarse en Git.
- **FR-026**: El repositorio MUST incluir `CONFIG_ENTRENAMIENTO.md` con los comandos y archivos que deben modificarse para configurar el flujo de entrenamiento, los campos y valores permitidos, la ubicación de los informes y el procedimiento para insertar capturas.

### Key Entities *(include if feature involves data)*

- **Video de dataset**: video etiquetado de origen con identificador, subconjunto, glosa y hash; entrada del flujo de entrenamiento.
- **Configuración de entrenamiento**: valores efectivos de filtros, estrategia de muestreo, técnicas de aumentación y parámetros, epochs, splits, semilla y versión de normalización.
- **Frame clave y keypoints**: frame extraído y puntos de pose, rostro y manos detectados en él, con marcas de validez y coordenadas normalizadas.
- **Muestra preparada**: secuencia de frames clave con keypoints normalizados y máscaras de cobertura, lista para el modelo.
- **Partición**: asignación reproducible de videos originales y sus variantes a entrenamiento, validación y prueba.
- **Paquete de modelo entrenado**: modelo, vocabulario, orden de puntos, versión de normalización, configuración efectiva de entrenamiento y firmas para inferencia.
- **Entrada externa de procesamiento**: video grabado no perteneciente al dataset o stream en vivo entregado al flujo de procesamiento.
- **Resultado de predicción**: identificador, glosa o estado indeterminado, confianza de la glosa predicha, distribución completa de probabilidades por glosa del vocabulario, motivo, versión del modelo y configuración aplicada.
- **Informe de evaluación**: métricas por clase, soporte, matriz de confusión, cobertura, exclusiones, configuración efectiva, representaciones visuales y espacio para capturas de la ejecución; se materializa como informe Markdown y archivos asociados en `ejecuciones-modelo/`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: El 100 % de los entrenamientos válidos produce un paquete de modelo entrenado y un informe de evaluación con exactitud, precisión, exhaustividad, F1, soporte por clase, matriz de confusión y configuración efectiva.
- **SC-002**: El 100 % de los cambios válidos en estrategia de muestreo, técnicas de aumentación, epochs o splits se reflejan en la configuración efectiva y en el comportamiento del flujo sin modificar código.
- **SC-003**: La exactitud sobre muestras conocidas reservadas de las clases elegibles, contando las indeterminadas como errores, se reporta en el informe con métricas por clase, soporte, exclusiones y cobertura; el 80 % se usa como objetivo de referencia para refinamiento iterativo y un valor inferior no bloquea la consideración de cumplimiento de los requisitos.
- **SC-004**: Ningún video original, duplicado por hash, variante o aumentación cruza las particiones de entrenamiento, validación y prueba; las glosas con un solo video independiente se excluyen con motivo y las glosas con dos videos conservan al menos uno reservado para prueba.
- **SC-005**: El 100 % de las ejecuciones válidas del flujo de procesamiento usa la estrategia de muestreo y la versión de normalización registradas en el entrenamiento del modelo cargado; una incompatibilidad se rechaza con motivo en el 100 % de los casos.
- **SC-006**: El 100 % de los videos externos procesables produce una glosa del vocabulario con su confianza y distribución completa de probabilidades, o un estado indeterminado con motivo trazable.
- **SC-007**: Al menos el 95 % de las secuencias válidas recibe respuesta en menos de un segundo desde que MediaPipe entrega el último frame clave con keypoints hasta que el modelo emite el resultado, en el entorno de referencia documentado.
- **SC-008**: Repetir un entrenamiento con la misma configuración, semilla y datos produce las mismas particiones, los mismos índices de muestreo y métricas equivalentes.
- **SC-009**: En una revisión de diez resultados de procesamiento, los diez permiten identificar la glosa o el motivo de indeterminación, el video de origen, el modelo y la configuración aplicada.
- **SC-010**: El 100 % de las entradas inválidas o incompatibles termina con un mensaje accionable y sin salida parcial o corrupta.
- **SC-011**: El 100 % de las ejecuciones de entrenamiento con modelo generado produce un informe Markdown en `ejecuciones-modelo/<ejecución>/` con configuración efectiva, resultados, gráficos referenciados y secciones/carpeta para capturas; `CONFIG_ENTRENAMIENTO.md` permite a una persona usuaria nueva identificar los archivos y comandos necesarios para configurar y ejecutar el entrenamiento sin leer el código fuente.

## Assumptions

- Se reutilizan los componentes existentes de filtros visuales, extracción de keypoints, preparación y evaluación descritos en las especificaciones 004, 005 y 006, bajo un núcleo compartido versionado entre los dos flujos.
- El alcance se mantiene en glosas individuales de `lsec_lexical_level_1.0.0` (`lexical_level`) y `LSecFruits_subset` (`fruits_subset` en la configuración); la segmentación de video continuo, las oraciones, el WER, el audio y la cuantización quedan fuera.
- La interfaz de configuración es una interfaz de línea de comandos y/o archivo de configuración documentado; no se incluye panel gráfico en esta iteración.
- La delimitación de la seña en el flujo de procesamiento la realiza quien entrega el video o el mecanismo de entrada acordado; en stream en vivo se aproxima con particiones de tiempo de 1 s, y la detección automática de inicio y fin se posterga a iteraciones posteriores del modelo de reconocimiento.
- Las pruebas usan datos sintéticos o muestras autorizadas locales fuera de Git; los videos, keypoints reales y modelos no se versionan.
- El flujo de procesamiento se ejecuta en el backend Python, fuera de la app móvil, como comando o ejecutable local que acepta video grabado y stream en vivo (archivo, URL o dispositivo) y devuelve el resultado por salida estándar o archivo estructurado; la conexión de red con la app móvil se posterga a iteraciones futuras.
- La aumentación se aplica exclusivamente sobre secuencias de keypoints; el flujo de entrenamiento no aumenta imágenes de frames.
- La regla de particiones y elegibilidad de la especificación 006 se parametriza con un mínimo de dos videos independientes por glosa; las glosas con un solo video quedan excluidas con motivo y con dos videos no se exige validación independiente.
- Los valores concretos del catálogo de aumentaciones y la semántica de splits quedaron aclarados en la sesión 2026-12-26; cualquier técnica adicional fuera de ese catálogo requiere nueva aclaración antes de planificar.
