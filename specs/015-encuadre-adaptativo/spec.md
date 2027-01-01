# Especificación de Funcionalidad: Encuadre Anatómico Adaptativo y Análisis en 480×480

**Feature Branch**: `015-encuadre-adaptativo`

**Created**: 2026-12-31

**Status**: Draft

**Input**: User description: "Implementa el encuadre adaptativo definido en la ultima sesión de speckit asses." (Basado en la evaluación aprobada `.specify/assessments/encuadre-adaptativo/decision.md` — Opción A).

## Clarifications

### Session 2026-12-31

- Q: En un video vertical (`9:16`), cuando el margen de la cabeza o la cadera sobresale del borde superior o inferior del video original, ¿cómo debe ajustarse la ventana antes de aplicar el tope de 30 píxeles de relleno vertical? → A: Desplazar primero la ventana verticalmente dentro de los límites del video original; si la ventana sigue requiriendo ampliación vertical y horizontal simultánea (`lado > alto > ancho`), descartar la ampliación vertical y trabajar únicamente en horizontal ocupando toda la altura disponible (`alto`) como lado del cuadrado (`pad = [pad_x, 0]`, sin relleno en 4 lados y ≤ 43.8 %).
- Q: ¿Cuál es el conjunto mínimo de referencias anatómicas visibles del tren superior para activar el encuadre anatómico adaptable (`adaptive_signer`)? → A: Ambos hombros visibles con confianza suficiente; cabeza, cadera y muñecas se usan cuando están visibles o se estiman proporcionalmente a partir de los hombros cuando falten.
- Q: En un video horizontal (`16:9`), cuando la ventana cuadrada anatómica sobresale del borde superior o inferior del video original, ¿cómo debe ajustarse respecto al desplazamiento y al relleno vertical? → A: Desplazar primero la ventana dentro de los límites verticales del video original y, solo si el lado cuadrado requerido supera toda la altura del video, aplicar relleno vertical simétrico (en un solo eje) sin aplicar el tope de 30 px reservado a videos verticales.
- Q: Si el cuadro 0 carece de referencias confiables del tren superior y el signante es detectado por primera vez en un cuadro posterior `k > 0`, ¿cómo debe comportarse la transición al encuadre anatómico? → A: Inicializar el suavizado directamente en el cuadro `k` con la primera ventana anatómica válida y aplicar suavizado progresivo a partir de ese cuadro.
- Q: Al elevar la resolución de análisis para extracción de puntos clave a `480×480`, ¿debe mantenerse sin cambios la resolución del lienzo cuadrado de salida guardado en el conjunto de datos (`640×640`) o cambiar también a `480×480`? → A: Mantener el lienzo de salida actual (`640×640` según configuración vigente) y cambiar únicamente la resolución de análisis para extracción de puntos clave de `256×256` a `480×480`.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Encuadre anatómico en videos horizontales de medio cuerpo (Priority: P1)

Como investigador de modelos de Lengua de Señas Ecuatoriana (LSEC), quiero que el preprocesamiento encuadre automáticamente al signante usando referencias anatómicas del tren superior (cabeza, cadera y extensión máxima de brazo) en videos horizontales (`16:9`), para maximizar el área útil ocupada por la persona y sus manos en el lienzo cuadrado sin deformar la imagen ni caer en el modo de cuadro completo con franjas negras extensas.

**Why this priority**: El 100 % de las 910 muestras actuales del conjunto de datos procesado caen en el respaldo de cuadro completo, desperdiciando el 43.8 % del lienzo en franjas negras horizontales. Activar un encuadre anatómico confiable en planos de medio cuerpo y señas unimanuales es el valor central que habilita mayor resolución útil en rostro y manos.

**Independent Test**: Puede probarse de forma independiente procesando un conjunto representativo de videos horizontales (`16:9`) de medio cuerpo y señas unimanuales, verificando que el modo de encuadre adaptable se active, que la cabeza y las manos visibles permanezcan completas dentro del lienzo y que el área de relleno negro disminuya drásticamente frente al 43.8 % actual.

**Acceptance Scenarios**:

1. **Given** un video horizontal (`16:9`) donde el signante aparece de medio cuerpo (sin piernas ni pies visibles) y realiza una seña con una o ambas manos, **When** se ejecuta el preprocesamiento de encuadre, **Then** el sistema activa el encuadre anatómico adaptable usando la cabeza (con margen superior), la cadera (detectada o estimada desde los hombros) como límite inferior y la distancia máxima estimada de hombros a muñeca como límite horizontal, sin recurrir al respaldo de cuadro completo.
2. **Given** un video horizontal (`16:9`) donde la ventana cuadrada calculada excede la altura disponible del video original pero cabe en el ancho, **When** el sistema ajusta la ventana al lienzo cuadrado de salida, **Then** aplica relleno negro (*letterboxing*) simétrico únicamente en el eje vertical, sin distorsionar la relación de aspecto y sin recortar cabeza ni manos visibles.
3. **Given** un video horizontal (`16:9`) donde el signante está ligeramente descentrado lateralmente, **When** se calcula el encuadre anatómico, **Then** la ventana se centra alrededor del espacio sígnico del signante respetando la amplitud horizontal de brazo extendido para mantener las manos dentro del cuadro.

---

### User Story 2 - Encuadre adaptativo acotado en videos verticales móviles (Priority: P2)

Como desarrollador que evalúa grabaciones móviles verticales (`9:16`), quiero que el encuadre anatómico funcione de manera consistente sobre videos verticales aplicando relleno negro en una sola dimensión y evitando franjas verticales excesivas en planos cerrados, para reducir la brecha visual entre el conjunto de entrenamiento horizontal y las capturas reales desde teléfonos.

**Why this priority**: Las futuras capturas en la aplicación móvil serán mayoritariamente verticales (`9:16`). Sin límites explícitos al relleno vertical y a ventanas que excedan ambas dimensiones, los planos cerrados en móvil empeoran el desperdicio de lienzo (superando el 43.8 % del relleno estándar y generando bordes negros en los cuatro lados).

**Independent Test**: Puede probarse de forma independiente procesando grabaciones verticales (`9:16`) tanto de plano abierto como de plano cerrado, comprobando que el relleno negro se aplique en una sola dimensión, que nunca supere el porcentaje del relleno estándar (`43.8 %`) en planos cerrados y que se aproveche el mayor lado disponible cuando se excedan los límites.

**Acceptance Scenarios**:

1. **Given** un video vertical (`9:16`) donde el encuadre anatómico requeriría agregar más de 30 píxeles del video original como relleno negro vertical (más de 15 píxeles arriba y 15 píxeles abajo), **When** el sistema calcula el encuadre, **Then** omite los márgenes de cabeza y cadera que provocan ese relleno vertical excesivo y ajusta el encuadre evitando franjas verticales superiores al límite permitido.
2. **Given** un video vertical (`9:16`) en plano cerrado donde la ventana cuadrada anatómica excede tanto el ancho como el alto del video original, **When** el sistema construye el encuadre final, **Then** omite los márgenes adicionales y utiliza la dimensión de mayor lado disponible del video original sin encoger la imagen ni generar relleno en los cuatro lados.
3. **Given** un video vertical (`9:16`) con espacio superior o inferior sobrante respecto al torso del signante, **When** se aplica el encuadre anatómico, **Then** el sistema recorta el exceso vertical innecesario y aplica relleno simétrico exclusivamente en una sola dimensión, manteniendo un porcentaje de relleno igual o inferior al del relleno estándar (`43.8 %`).

---

### User Story 3 - Estabilidad temporal desde el primer cuadro y normalización coherente de puntos clave (Priority: P3)

Como investigador que entrena modelos secuenciales sobre clips cortos, quiero que el encuadre dinámico se inicialice con suavizado temporal desde el primer cuadro, que los filtros visuales se apliquen sobre el video original en color ya encuadrado y que la extracción de puntos clave opere a resolución `480×480` con coordenadas normalizadas al nuevo encuadre, para evitar saltos bruscos de escala al inicio del video y mantener alineación exacta entre imagen y puntos clave.

**Why this priority**: En clips cortos de señas (10 a 15 cuadros clave), iniciar el primer cuadro sin encuadre y converger recién a partir del segundo introduce un efecto de acercamiento artificial que contamina el muestreo por movimiento y desestabiliza las secuencias. Además, los puntos clave deben corresponder exactamente al nuevo encuadre y evaluarse con la resolución de análisis solicitada (`480×480`).

**Independent Test**: Puede probarse de forma independiente procesando clips cortos con movimiento desde el inicio y verificando que no exista un salto brusco de escala entre el cuadro 0 y los cuadros siguientes, que los filtros se apliquen después del encuadre del cuadro original en color, que el análisis opere a `480×480` y que los puntos clave extraídos se proyecten alineados sobre el lienzo encuadrado.

**Acceptance Scenarios**:

1. **Given** un video de seña donde el signante es detectable desde el primer cuadro, **When** se procesa la secuencia cuadro a cuadro, **Then** el sistema inicializa y aplica el encuadre anatómico suavizado desde el cuadro 0, eliminando el salto brusco de escala entre el primer cuadro y los cuadros posteriores.
2. **Given** un cuadro original en color recién encuadrado y redimensionado al lienzo de salida, **When** continúa el flujo de preprocesamiento, **Then** el sistema aplica primero los filtros visuales existentes para enfocar la detección en la persona y posteriormente ejecuta la extracción de puntos clave a resolución de análisis `480×480`.
3. **Given** un cuadro procesado con el nuevo encuadre anatómico, **When** se guardan los puntos clave extraídos, **Then** todas las coordenadas quedan normalizadas de forma coherente al nuevo encuadre de salida de modo que coinciden espacialmente con la posición visual de rostro, torso y manos en el lienzo final.

---

### User Story 4 - Regeneración del conjunto de datos con compatibilidad contractual y rendimiento operativo (Priority: P4)

Como responsable del proyecto, quiero regenerar el conjunto de datos procesado completo con el nuevo encuadre y análisis en `480×480` preservando el contrato de metadatos con relleno simétrico y la compatibilidad con los modelos consumidores existentes, para actualizar las muestras sin romper flujos ni exceder el tiempo operativo aceptable.

**Why this priority**: El valor del encuadre adaptativo solo se materializa cuando el conjunto de datos procesado se regenera de forma íntegra, auditable y consumible por los flujos de entrenamiento y evaluación existentes sin exigir cambios en los consumidores ni degradar significativamente el rendimiento.

**Independent Test**: Puede probarse de forma independiente ejecutando la regeneración del conjunto de datos (o una validación de regresión sobre muestras y posteriormente el conjunto completo), comprobando la conformidad del 100 % de los metadatos de encuadre y muestra con los contratos vigentes, la carga sin errores en los consumidores existentes y la medición del tiempo mediano por video.

**Acceptance Scenarios**:

1. **Given** un conjunto de videos válidos procesados con el nuevo encuadre adaptativo y resolución de análisis `480×480`, **When** se validan los metadatos generados por cada muestra, **Then** el 100 % cumple los contratos vigentes de encuadre (incluyendo relleno simétrico en dos ejes `[pad_x, pad_y]`) y de metadatos de muestra sin agregar campos incompatibles.
2. **Given** el conjunto de datos regenerado con el nuevo encuadre, **When** los flujos de carga y preparación de los modelos consumidores procesan las muestras, **Then** leen imágenes y puntos clave sin errores ni necesidad de modificar dichos consumidores.
3. **Given** la ejecución completa del preprocesamiento sobre los videos del conjunto de datos, **When** se mide la duración mediana por video bajo las mismas condiciones de entorno, **Then** el tiempo mediano no supera en más de 15 % la línea base actual (`3.85 s/video`).

---

### Edge Cases

- **Cadera fuera del cuadro (plano de medio cuerpo o busto):** Cuando los puntos de la cadera no son visibles o no tienen confianza suficiente, el sistema debe estimar la posición inferior de la cadera proporcionalmente a partir de los hombros visibles sin abortar el encuadre adaptable.
- **Señas unimanuales o muñeca ocluida:** Cuando solo una mano o muñeca es visible, o ninguna muñeca alcanza visibilidad suficiente en un cuadro puntual, el sistema debe estimar la extensión horizontal máxima a partir del brazo visible o de proporciones antropométricas basadas en el ancho de hombros, evitando recortar el espacio sígnico.
- **Ausencia total de detección de persona en cuadros puntuales:** Si un cuadro intermedio carece de referencias confiables del tren superior, el sistema debe sostener el último encuadre suavizado válido; si el cuadro 0 carece por completo de detección de persona, debe degradar de forma controlada al respaldo de cuadro completo simétrico hasta el primer cuadro `k > 0` con referencias válidas, momento en el que inicializa directamente el suavizado con la primera ventana anatómica válida.
- **Relleno vertical cercano o superior al límite de 30 px en videos verticales:** Cuando el cálculo del encuadre vertical requiere más de 30 píxeles del video original en total (más de 15 px arriba y 15 px abajo), el sistema debe suprimir los márgenes de cabeza/cadera que causan ese exceso y aplicar la regla de dimensión única o mayor lado disponible.
- **Ventana cuadrada que excede ancho y alto simultáneamente:** En planos muy cerrados donde el lado cuadrado requerido supera tanto el ancho como el alto del video original, el sistema no debe encoger la imagen ni agregar relleno negro en ambos ejes; debe tomar el mayor lado disponible aplicando relleno como máximo en una sola dimensión.
- **Movimiento rápido del signante entre cuadros:** El suavizado temporal debe amortiguar micro-oscilaciones visuales sin quedarse rezagado hasta recortar manos cuando el signante extiende repentinamente los brazos.
- **Protección de privacidad:** El preprocesamiento y las pruebas deben mantener fuera del control de versiones los videos originales, cuadros generados, puntos clave y conjuntos de datos regenerados.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: El sistema MUST calcular el encuadre adaptable del signante usando referencias anatómicas del tren superior: la cabeza con un margen superior como límite superior, la cadera (detectada directamente o estimada a partir de los hombros cuando no sea visible) como límite inferior, y la distancia máxima estimada de brazo extendido desde los hombros hasta la muñeca como límite horizontal.
- **FR-002**: El sistema MUST activar el encuadre anatómico adaptable (`adaptive_signer`) con un requisito mínimo de ambos hombros visibles con confianza suficiente, sin exigir la visibilidad de piernas, pies, cadera ni de ambas manos simultáneamente; cuando cabeza, cadera o muñecas falten, MUST estimarlas proporcionalmente a partir de los hombros, habilitando el encuadre en planos de medio cuerpo y señas unimanuales.
- **FR-003**: El sistema MUST generar una ventana de encuadre cuadrada que preserve la relación de aspecto original del video (sin estirar ni comprimir la imagen) y mantenga visibles la cabeza y las manos detectadas del signante.
- **FR-004**: Cuando la ventana cuadrada calculada sobresalga de los bordes del video original en un eje, el sistema MUST desplazar primero la ventana dentro de los límites del video en ese eje; solo si el lado cuadrado requerido supera por completo uno de los ejes del video original, MUST aplicar relleno negro (*letterboxing*) simétrico exclusivamente en esa única dimensión (horizontal o vertical, nunca en ambos ejes simultáneamente). En videos horizontales (`ancho >= alto`), este relleno vertical simétrico no está sujeto al tope de 30 px reservado para videos verticales en FR-005.
- **FR-005**: En videos verticales (`alto > ancho`), si los márgenes de cabeza o cadera sobresalen del borde superior o inferior del video original, el sistema MUST desplazar primero la ventana verticalmente dentro de los límites del video original. Si aun tras desplazar se requiere ampliación tanto vertical como horizontal (`lado > alto > ancho`), el sistema MUST descartar la ampliación vertical y trabajar únicamente en horizontal ocupando toda la altura disponible (`alto`) como lado del cuadrado (`crop = [0, 0, ancho, alto]`, relleno simétrico exclusivamente horizontal `pad = [pad_x, 0]`), evitando franjas negras en los cuatro lados y manteniendo el relleno ≤ 43.8 %. Solo si existiera un caso que requiriera únicamente relleno vertical sin ampliación horizontal, se acotaría a un máximo de 30 píxeles del video original (15 píxeles arriba y 15 píxeles abajo).
- **FR-006**: Cuando la ventana cuadrada calculada exceda simultáneamente el ancho y el alto del video original, el sistema MUST omitir los márgenes que provocan el exceso y tomar el mayor lado disponible del video original como referencia de encuadre, evitando encoger la imagen o generar relleno negro en los cuatro lados.
- **FR-007**: El sistema MUST inicializar y aplicar el encuadre anatómico con suavizado temporal progresivo desde el primer cuadro (cuadro 0) siempre que existan referencias confiables del tren superior, evitando saltos bruscos de escala entre el primer cuadro y los cuadros siguientes.
- **FR-008**: Cuando no existan referencias confiables del tren superior en un cuadro intermedio, el sistema MUST mantener el último encuadre suavizado válido; si no existe un encuadre previo válido desde el inicio del video, MUST degradar de forma controlada al modo de respaldo de cuadro completo simétrico y, al aparecer el primer cuadro `k > 0` con referencias confiables, MUST inicializar directamente el suavizado con la primera ventana anatómica válida y continuar con suavizado progresivo a partir de allí.
- **FR-009**: El sistema MUST aplicar el encuadre sobre el video original en color antes de ejecutar los filtros visuales existentes destinados a enfocar la detección en la persona.
- **FR-010**: El sistema MUST mantener sin cambios la resolución del lienzo cuadrado de salida guardado (`640×640` según la configuración vigente) y MUST ejecutar la extracción de puntos clave después de aplicar los filtros visuales utilizando una resolución de análisis de `480×480` píxeles (reemplazando la configuración previa de `256×256`).
- **FR-011**: El sistema MUST normalizar las coordenadas de los puntos clave extraídos respecto al nuevo encuadre final de salida, garantizando correspondencia espacial exacta entre el lienzo generado y los puntos clave almacenados.
- **FR-012**: El sistema MUST registrar los metadatos de encuadre de cada muestra respetando el contrato vigente de relleno simétrico de dos valores (`[pad_x, pad_y]`), región de recorte y modo de encuadre, manteniendo compatibilidad total con los esquemas y validadores existentes.
- **FR-013**: El sistema MUST soportar la regeneración completa del conjunto de datos procesado aplicando el nuevo encuadre y la resolución de análisis `480×480`, produciendo salidas consumibles sin modificaciones por los modelos clasificadores existentes.
- **FR-014**: El sistema MUST contar con pruebas automatizadas que verifiquen el encuadre anatómico en videos horizontales (`16:9`), la regla de acotación de 30 px y mayor lado en videos verticales (`9:16`), la ausencia de relleno bidimensional, la estabilidad desde el cuadro 0, la normalización de puntos clave y la no regresión de contratos existentes.

### Key Entities *(include if feature involves data)*

- **Referencia Anatómica del Tren Superior**: Conjunto de puntos detectados o estimados de un cuadro con requisito mínimo de ambos hombros visibles con confianza suficiente, complementado por cabeza, cadera y muñecas (detectadas o estimadas proporcionalmente desde los hombros) para determinar los límites verticales y horizontales del espacio sígnico.
- **Ventana de Encuadre Adaptativo**: Región cuadrada calculada sobre el video original, definida por su rectángulo de recorte, su relleno simétrico exclusivo de una dimensión (`[pad_x, pad_y]`), el modo aplicado (`adaptive_signer` o respaldo) y su estado suavizado temporalmente desde el cuadro 0.
- **Muestra Preprocesada**: Resultado de procesar un video de seña, compuesto por cuadros encuadrados y filtrados en el lienzo cuadrado de salida vigente (`640×640`), puntos clave normalizados extraídos a resolución de análisis `480×480` y metadatos auditables conformes a los contratos vigentes.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Al menos el 95 % de las 910 muestras válidas del conjunto de datos procesado se generan con el modo de encuadre anatómico adaptable activo (línea base actual: 0.0 %, `0/910` muestras).
- **SC-002**: En videos horizontales (`16:9`), la mediana del área ocupada por relleno negro disminuye a ≤ 25 % del lienzo de salida sin recortar la cabeza ni las manos visibles del signante (línea base actual: 43.8 % en el 100 % de los videos).
- **SC-003**: En videos verticales (`9:16`), el 100 % de las muestras aplica relleno negro en a lo sumo una sola dimensión y nunca supera el porcentaje de relleno estándar (`43.8 %`) en planos cerrados de referencia.
- **SC-004**: El 100 % de los videos con persona detectable en el primer cuadro inicia con encuadre suavizado desde el cuadro 0, presentando 0 % de saltos bruscos de escala iniciales atribuibles al paso de cuadro completo a encuadre adaptable.
- **SC-005**: La mediana de tiempo de procesamiento por video al regenerar el conjunto de datos con encuadre adaptativo y análisis en `480×480` no excede en más de 15 % la línea base actual de `3.85 s/video` (objetivo: ≤ `4.43 s/video`).
- **SC-006**: El 100 % de las muestras regeneradas supera la validación de los contratos vigentes de encuadre y metadatos de muestra, y puede ser consumido sin errores por los flujos existentes de entrenamiento y evaluación de modelos.

## Assumptions

- **Origen y alcance validado**: Esta especificación deriva directamente de la Opción A aprobada en la evaluación `.specify/assessments/encuadre-adaptativo/decision.md` y completa el propósito funcional originalmente planteado en `005-encuadre-video`.
- **Contratos vigentes**: Se preserva el contrato actual de relleno simétrico de dos valores (`[pad_x, pad_y]`) sin introducir versionado de esquema para relleno asimétrico de cuatro lados; por ello, el tope de 30 px del video original en videos verticales se distribuye simétricamente (15 px arriba y 15 px abajo).
- **Orden de etapas**: Se conserva el orden existente en el que los filtros visuales se aplican sobre el cuadro encuadrado antes de la extracción de puntos clave.
- **Regeneración operativa**: Se asume el costo operativo (~1 hora de cómputo en el equipo local) para regenerar el conjunto de datos procesado una vez validada la implementación.
- **Exclusiones explícitas**: Quedan fuera de alcance cambios en las arquitecturas o entrenamiento de los modelos clasificadores, el reemplazo del detector de puntos clave, la resolución de fallos intrínsecos de detección por desenfoque extremo de movimiento y la implementación del encuadre en vivo dentro de la aplicación móvil Android.
- **Hipótesis posterior a la regeneración**: La mejora real en métricas de clasificación (macro-F1 / exactitud) al reentrenar los modelos consumidores sobre el conjunto regenerado se verificará empíricamente en una fase posterior a esta funcionalidad.
