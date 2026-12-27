# Feature Specification: Encuadre adaptable de video para LSEC

**Feature Branch**: `005-encuadre-video`

**Created**: 2026-12-14

**Status**: Draft

**Input**: User description: "Actualiza el filtro de mediapipe para que permita el ingreso tanto de videos en formato horizontal 16:9 como vertical 9:16, aplicando si es necesario métodos de encuadre para enfocar de mejor manera al usuario y generar un video más fácil de procesar para mediapipe."

## Clarifications

### Session 2026-12-14

- Q: Si las manos se acercan al borde del encuadre adaptable, ¿qué debe priorizar el sistema? → A: Ampliar el encuadre o conservar la imagen completa antes que cortar las manos o mover la imagen de forma repentina.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Procesar videos horizontales y verticales (Priority: P1)

Una persona que prepara videos de señas puede entregar grabaciones horizontales 16:9 o verticales 9:16. El sistema reconoce la orientación, corrige la orientación indicada por el video y genera una salida con encuadre y dimensiones consistentes para el análisis posterior, sin estirar ni deformar la imagen.

**Why this priority**: Aceptar las dos orientaciones solicitadas elimina una barrera directa para usar grabaciones de distintos dispositivos.

**Independent Test**: Procesar videos válidos en ambas proporciones y comprobar que cada salida conserva la orientación correcta, la imagen no está deformada y el análisis posterior puede consumirla.

**Acceptance Scenarios**:

1. **Given** un video válido 16:9 con una persona haciendo una seña, **When** se procesa, **Then** el video de salida tiene encuadre consistente y la imagen conserva sus proporciones.
2. **Given** un video válido 9:16 con una persona haciendo una seña, **When** se procesa, **Then** el video de salida tiene encuadre consistente y la imagen conserva sus proporciones.
3. **Given** un video cuya orientación se define por metadatos de rotación, **When** se procesa, **Then** el resultado aparece en la orientación que la persona ve al reproducir el original.

---

### User Story 2 - Mantener visible a la persona y sus señas (Priority: P1)

La persona responsable del procesamiento obtiene una salida que mantiene al signante principal y el espacio donde realiza las señas dentro del encuadre. Cuando es posible, el encuadre se adapta a su posición y movimiento; si no puede localizarlo con suficiente confianza, el sistema conserva toda la imagen para evitar cortar información.

**Why this priority**: Cortar manos, brazos o torso puede eliminar información necesaria para interpretar la seña, aunque el video se haya aceptado correctamente.

**Independent Test**: Procesar muestras anotadas con la persona centrada, desplazada y cerca de los bordes; verificar la visibilidad de cabeza, torso y manos en los cuadros de salida.

**Acceptance Scenarios**:

1. **Given** una persona completa y detectable en el video, **When** se adapta el encuadre, **Then** la cabeza, torso y ambas manos permanecen dentro del área visible con margen alrededor.
2. **Given** una persona que se desplaza durante la seña, **When** se procesa el video, **Then** el encuadre la mantiene visible sin cambios bruscos entre cuadros consecutivos.
3. **Given** una detección ausente o de baja confianza, **When** el sistema no puede determinar un encuadre seguro, **Then** conserva el contenido completo mediante ajuste del encuadre sin recortar la imagen.

4. **Given** una o ambas manos se acercan al borde del encuadre adaptable, **When** el recorte podría ocultarlas o exigir un movimiento repentino, **Then** se amplía el encuadre o se conserva la imagen completa antes que cortar las manos o mover la imagen bruscamente.

---

### User Story 3 - Revisar y utilizar una salida consistente (Priority: P2)

La persona responsable puede revisar el video acondicionado y usarlo en el procesamiento de señas existente. El video y los cuadros seleccionados comparten el mismo encuadre, y el resultado indica la orientación de origen y el método de encuadre aplicado.

**Why this priority**: La consistencia entre artefactos permite verificar que el encuadre que se analizó también es el que se conserva para revisión y preparación de datos.

**Independent Test**: Comparar cuadros clave con los mismos instantes del video procesado y validar que tienen el mismo tamaño, orientación y encuadre.

**Acceptance Scenarios**:

1. **Given** una muestra procesada, **When** se consultan el video acondicionado y sus cuadros clave, **Then** ambos presentan el mismo encuadre y dimensiones de salida.
2. **Given** una muestra procesada, **When** se consulta su información de resultado, **Then** se identifica la proporción de origen y si se usó encuadre de la persona o conservación completa de la imagen.
3. **Given** un video con una proporción distinta a las dos nuevas proporciones objetivo, **When** se procesa, **Then** conserva el comportamiento previo compatible y no se clasifica erróneamente como 16:9 o 9:16.
4. **Given** un archivo dañado o sin contenido visual legible, **When** se solicita el procesamiento, **Then** se informa el motivo y no se presenta una salida inválida como resultado exitoso.

**Límite con la app móvil**: La app móvil es responsable de detectar variaciones de posición de brazos o rostro y mostrar un mensaje de advertencia. Implementar o validar esa detección y advertencia está fuera del alcance de esta característica. El filtro de video procesa el archivo que recibe y no selecciona personas ni decide qué signante debe advertirse.

### Edge Cases

- Un video 16:9 o 9:16 tiene resolución baja o variable durante la grabación.
- La persona entra, sale parcialmente o se desplaza rápidamente dentro del encuadre.
- Una mano se extiende cerca del borde mientras el resto del cuerpo permanece centrado.
- La confianza de localización de la persona cambia durante la seña.
- El video contiene varias personas: la selección del signante y las advertencias por variaciones de brazos o rostro corresponden a la app móvil y están fuera del alcance del filtro de video.
- El video contiene metadatos de rotación que contradicen la orientación del tamaño codificado.
- La proporción de origen no corresponde a 16:9 ni 9:16, o el archivo está dañado.
- El método de encuadre no puede mantener a la persona y las manos dentro de una ventana segura.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: El sistema MUST aceptar videos de entrada con proporción horizontal 16:9 y vertical 9:16, dentro de una tolerancia del 2% respecto de cada proporción.
- **FR-002**: El sistema MUST determinar la orientación visible del video considerando sus dimensiones y metadatos de rotación.
- **FR-003**: El sistema MUST generar cuadros de salida con dimensiones consistentes dentro de una misma muestra y sin estirar ni deformar el contenido.
- **FR-004**: El sistema MUST mantener visible a la persona principal y el área de señas, incluidos cabeza, torso, brazos y ambas manos, siempre que estén presentes en el video de origen.
- **FR-005**: El sistema MUST adaptar el encuadre a los cambios de posición de la persona sin producir saltos visibles entre cuadros consecutivos. La ausencia de saltos visibles se verifica con el protocolo y umbral de SC-004.
- **FR-006**: Cuando las manos se acerquen al borde del encuadre adaptable, el sistema MUST ampliar el encuadre o conservar el cuadro completo antes que cortarlas o mover la imagen de forma repentina. Cuando no se pueda localizar a la persona con confianza suficiente para recortar de forma segura, MUST conservar el cuadro completo y ajustarlo al área de salida sin recortarlo.
- **FR-007**: El sistema MUST aplicar el mismo encuadre a la imagen utilizada por el análisis posterior y a los cuadros y videos que exporta para la muestra.
- **FR-008**: El sistema MUST registrar en los metadatos la proporción y orientación de origen, las dimensiones de salida y el método de encuadre utilizado.
- **FR-009**: El sistema MUST informar con un mensaje comprensible cuando un video no pueda procesarse por daño, orientación inválida o ausencia de contenido visual legible, y MUST NOT generar una salida presentada como válida.
- **FR-010**: El sistema MUST conservar el comportamiento anterior para proporciones distintas de 16:9 y 9:16 que ya admita el filtro, sin clasificarlas erróneamente como entradas 16:9 o 9:16 ni rechazarlas por no ser objetivo.
- **FR-011**: El sistema MUST permitir revisar el video acondicionado para verificar la visibilidad del signante y sus manos antes de usarlo en la preparación de datos.

### Key Entities *(include if data involved)*

- **Video de origen**: grabación de una seña; incluye dimensiones, proporción, orientación visible y metadatos de rotación.
- **Encuadre de salida**: región visible aplicada al video; identifica el método usado y las dimensiones uniformes resultantes.
- **Muestra procesada**: video acondicionado y cuadros relacionados, con referencias al origen y a la información del encuadre.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: El 100% de los videos válidos del conjunto de aceptación versionado en `specs/005-encuadre-video/acceptance-set.json` se acepta y produce una salida revisable. El conjunto contiene al menos ocho clips autorizados (cuatro por orientación, 16:9 y 9:16), cubriendo en cada orientación proporción nominal, límite inferior y superior de la tolerancia del 2% y un clip con orientación definida por metadatos de rotación; cada entrada registra identificador no personal, orientación, dimensiones, rotación, proporción visible y hash del archivo. Los archivos de video y las anotaciones permanecen fuera de Git.
- **SC-002**: En al menos el 95% de los cuadros elegibles del conjunto de aceptación, cabeza, torso, brazos y ambas manos anotados dentro del video de origen permanecen visibles en la salida. Se reporta numerador y denominador por elemento y en agregado.
- **SC-003**: El 100% de las salidas mantiene las proporciones originales del contenido, sin deformación, y usa dimensiones consistentes dentro de cada muestra.
- **SC-004**: En al menos el 95% de las transiciones contiguas anotadas como de riesgo, cabeza, torso y manos permanecen visibles y el sistema amplía el encuadre o conserva la imagen completa antes de perder una mano. Además, en al menos el 95% de esas mismas transiciones, la evaluación ciega según `quickstart.md` no califica el cambio de encuadre como salto brusco. Se reportan numeradores y denominadores para ambos criterios, por orientación y en agregado.
- **SC-005**: Al menos el 90% de las personas evaluadoras puede procesar un video de cualquiera de las dos orientaciones y reconocer en la primera revisión que el signante y el área de señas están bien encuadrados, sin asistencia.
- **SC-006**: El procesamiento de una muestra no aumenta la mediana de duración total más de un 15% frente al procesamiento de la misma muestra con el flujo anterior, bajo el mismo entorno de referencia.
- **SC-007**: El 100% de las muestras procesadas registra la orientación de origen y el método de encuadre utilizado.

## Assumptions

- Los videos son grabaciones preexistentes de una persona realizando señas; la captura en vivo no forma parte de este alcance.
- Una tolerancia del 2% permite variaciones menores de dimensiones sin confundir proporciones objetivo con otras orientaciones.
- La salida mantiene el tamaño estándar que ya use el filtro; este requerimiento no fija una resolución nueva.
- La conservación del área de ambas manos y del torso tiene prioridad sobre llenar por completo el cuadro de salida.
- Si el recorte seguro no es posible, se conserva toda la imagen en un cuadro de salida uniforme, aceptando espacio libre alrededor.
- La salida acondicionada alimenta el flujo existente de selección de cuadros y detección de señas; no se modifica el modelo ni el contrato de interpretación.
- Los videos de otras proporciones mantienen el comportamiento existente del filtro.
- La selección o advertencia de personas en la app móvil no forma parte de este cambio; el filtro no cambia la semántica del archivo recibido.
- Las pruebas de aceptación usan videos autorizados y anotaciones que identifican la visibilidad de cabeza, torso y manos.
