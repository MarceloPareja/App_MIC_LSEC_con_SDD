# Feature Specification: Mediapipe tester

**Feature Branch**: `009-mediapipe-tester`

**Created**: 2026-12-28

**Status**: Draft

**Input**: User description: "Crea un submódulo dentro del pipeline de visión, llamado Mediapipe tester, que permita observar la extracción de keypoints sea dentro de un video o usando la cámara. Este módulo debe consumir la misma configuración usada para crear el dataset para entrenamiento; solamente la parte de extracción de keypoints, no incluye la extracción de frames ni la aumentación de datos. La salida depende de la entrada: si es cámara en vivo, el esqueleto con los keypoints proyectado sobre el video, si es un video grabado entonces devuelve el video procesado, al cual adicionalmente se aplican los filtros ya definidos para aclaración."

## Clarifications

### Session 2026-12-28

- Q: En el modo de video grabado, ¿qué filtros deben aplicarse al mencionar «los filtros ya definidos para aclaración»? (FR-005) → A: Aplicar todos los filtros habilitados en la configuración del dataset (desenfoque de fondo, saturación, escala de grises/contraste y enfoque).
- Q: En el modo cámara en vivo, ¿debe aplicarse el mismo encuadre y relación de aspecto definidos en la configuración del dataset o mostrarse el cuadro nativo completo de la cámara? (FR-002, FR-004) → A: Aplicar el mismo encuadre, tamaño/letterbox y espejado definidos en la configuración del dataset.
- Q: Dado que la configuración del dataset no incluye un estilo visual de esqueleto, ¿qué definición de puntos y conexiones debe proyectarse sobre el video? (FR-004, FR-005) → A: Usar por defecto la definición de esqueleto Holistic LSEC existente en el proyecto, permitiendo indicar opcionalmente otro archivo de definición de esqueleto.
- Q: En el modo de video grabado, ¿cómo debe determinarse la ruta del video de salida y si se muestra vista previa durante el procesamiento? (FR-005, FR-011) → A: Si no se indica ruta de salida, guardar automáticamente en un directorio local no versionado (permitiendo elegir otra ruta) y procesar sin ventana de vista previa por defecto.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Observar extracción de keypoints en un video grabado (Priority: P1)

Como persona que prepara o valida muestras de LSEC, quiero ejecutar Mediapipe tester sobre un video grabado usando la misma configuración de extracción de keypoints del dataset de entrenamiento, para obtener un video procesado con los filtros de aclaración aplicados y el esqueleto con los keypoints proyectado sobre cada fotograma.

**Why this priority**: Permite inspeccionar de forma reproducible cómo se comportan la detección de keypoints y los filtros visuales sobre muestras reales o sintéticas antes de invertir tiempo en construir el dataset o entrenar modelos.

**Independent Test**: Se puede probar de forma independiente suministrando un video grabado de prueba autorizado y la configuración vigente del dataset, verificando que se produce un video de salida reproducible con los filtros de aclaración habilitados y el esqueleto proyectado sobre todos los fotogramas, sin ejecutar selección de keyframes ni aumentación de datos.

**Acceptance Scenarios**:

1. **Given** un video grabado válido y la configuración vigente del dataset de entrenamiento, **When** el usuario ejecuta Mediapipe tester indicando ese video como entrada, **Then** el sistema genera un archivo de video procesado con el esqueleto y los keypoints proyectados y con los filtros de aclaración habilitados en la configuración aplicados.
2. **Given** un video grabado procesado con Mediapipe tester, **When** se inspecciona la salida y los directorios del proyecto, **Then** el video procesado conserva el flujo continuo de fotogramas de la entrada (sin muestreo de keyframes ni variantes aumentadas) y los directorios del dataset de entrenamiento permanecen intactos.
3. **Given** un video grabado en el que en algunos fotogramas las manos o la persona salen parcialmente del cuadro, **When** se ejecuta Mediapipe tester, **Then** el procesamiento continúa sin interrumpirse y proyecta únicamente los keypoints detectados en cada fotograma.

---

### User Story 2 - Observar extracción de keypoints en vivo con la cámara (Priority: P1)

Como persona que evalúa la captura de señas en tiempo real, quiero ejecutar Mediapipe tester usando la cámara en vivo con la misma configuración de extracción de keypoints del dataset de entrenamiento, para observar directamente el esqueleto y los keypoints proyectados sobre el video en vivo.

**Why this priority**: Permite verificar de inmediato la estabilidad y precisión de la detección frente a cambios de distancia, iluminación, postura y movimiento de manos sin necesidad de grabar y postprocesar archivos previamente.

**Independent Test**: Se puede probar de forma independiente iniciando Mediapipe tester con entrada de cámara en vivo, verificando que la ventana muestra el flujo en vivo con el esqueleto y los keypoints proyectados según la configuración del dataset, y comprobando que la sesión se cierra limpiamente al solicitarlo.

**Acceptance Scenarios**:

1. **Given** una cámara conectada y disponible y la configuración vigente del dataset de entrenamiento, **When** el usuario inicia Mediapipe tester en modo cámara en vivo, **Then** el sistema muestra en tiempo real el video de la cámara con el esqueleto y los keypoints extraídos proyectados sobre la imagen.
2. **Given** una sesión activa de Mediapipe tester en modo cámara en vivo, **When** el usuario solicita detener la visualización, **Then** el sistema libera la cámara y cierra la ventana de forma ordenada sin generar ni alterar archivos del dataset de entrenamiento.
3. **Given** el modo cámara en vivo activo, **When** no hay una persona visible frente a la cámara, **Then** la visualización continúa mostrando el video en vivo sin fallar y retoma la proyección del esqueleto en cuanto la persona reaparece.

---

### User Story 3 - Reutilizar la configuración del dataset de forma fiel y segura (Priority: P2)

Como persona que ajusta los parámetros del pipeline de visión, quiero que Mediapipe tester consuma directamente la configuración usada para crear el dataset de entrenamiento (únicamente la parte de extracción de keypoints y los filtros de aclaración ya definidos) y valide su integridad antes de ejecutarse, para evitar configuraciones duplicadas y detectar errores de forma comprensible.

**Why this priority**: Garantiza que lo observado en Mediapipe tester refleje con fidelidad el comportamiento de extracción del dataset, reduciendo discrepancias entre pruebas visuales y entrenamiento.

**Independent Test**: Se puede probar modificando un parámetro de extracción de keypoints en la configuración del dataset y verificando que Mediapipe tester adopta el cambio sin editar archivos adicionales; además, suministrando una configuración incompleta o una entrada inválida y comprobando que el sistema informa un error claro en español.

**Acceptance Scenarios**:

1. **Given** la configuración del dataset con secciones de muestreo de frames, rutas de dataset y parámetros de extracción de keypoints, **When** se ejecuta Mediapipe tester, **Then** el submódulo aplica únicamente los parámetros de extracción de keypoints (junto con el encuadre y los filtros de aclaración cuando la entrada es un video grabado) e ignora el muestreo de frames, las rutas del dataset y cualquier parámetro de aumentación.
2. **Given** un archivo de configuración inexistente, mal formado o con la extracción de keypoints incompleta o deshabilitada, **When** el usuario ejecuta Mediapipe tester, **Then** el sistema detiene el inicio antes de procesar y muestra un mensaje de error comprensible en español indicando la causa.
3. **Given** una entrada de video grabado inexistente o una cámara no disponible, **When** el usuario ejecuta Mediapipe tester, **Then** el sistema informa el error de manera comprensible en español sin crear archivos de salida corruptos.

---

### Edge Cases

- **Video de entrada inexistente, vacío o con formato no legible**: el sistema informa un error claro en español y termina sin crear archivos de salida parciales o corruptos.
- **Cámara desconectada, ocupada o índice no válido**: el sistema informa que no fue posible acceder a la cámara y finaliza de forma controlada sin bloquearse.
- **Desconexión repentina de la cámara durante la sesión en vivo**: el sistema detecta la pérdida de flujo, libera recursos y notifica al usuario en lugar de congelarse.
- **Ruta de salida igual a la ruta del video de entrada**: el sistema rechaza la operación para impedir la sobrescritura accidental del video original.
- **Fotogramas sin detecciones parciales o totales**: el sistema mantiene la reproducción en vivo o la escritura del video procesado sin omitir fotogramas ni fallar.
- **Secciones de muestreo o rutas del dataset ausentes o inexistentes en disco**: Mediapipe tester funciona normalmente siempre que la parte de extracción de keypoints (y filtros, si aplica) sea válida, ya que no depende del dataset en disco.
- **Interrupción manual durante el procesamiento de un video grabado**: el sistema libera ordenadamente los recursos de lectura y escritura y notifica que el procesamiento fue interrumpido.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: El sistema MUST incorporar un submódulo llamado Mediapipe tester dentro del pipeline de visión que permita observar la extracción de keypoints a partir de dos tipos de entrada: cámara en vivo o archivo de video grabado.
- **FR-002**: El sistema MUST consumir la misma configuración utilizada para la creación del dataset de entrenamiento, tomando únicamente los parámetros correspondientes a la extracción de keypoints (incluyendo encuadre/espejado asociado) y, en modo video grabado, los filtros de aclaración ya definidos en esa misma configuración.
- **FR-003**: El sistema MUST excluir completamente la extracción/selección de keyframes y la aumentación de datos durante la ejecución de Mediapipe tester, procesando el flujo continuo de fotogramas de la entrada.
- **FR-004**: Cuando la entrada sea cámara en vivo, el sistema MUST presentar en tiempo real la visualización del video capturado aplicando el mismo encuadre, tamaño/letterbox y espejado definidos en la configuración del dataset, con el esqueleto y los keypoints extraídos proyectados sobre la imagen, sin requerir la generación de un archivo de video ni aplicar los filtros de aclaración reservados para el modo de video grabado.
- **FR-005**: Cuando la entrada sea un video grabado, el sistema MUST generar un archivo de video procesado que contenga la proyección del esqueleto con los keypoints extraídos y la aplicación adicional de todos los filtros habilitados en la configuración del dataset (desenfoque de fondo, saturación, escala de grises/contraste y enfoque). Si el usuario no indica una ruta de salida explícita, el sistema MUST guardar el resultado automáticamente en un directorio local no versionado (permitiendo indicar otra ruta) y ejecutar el procesamiento sin ventana de vista previa por defecto.
- **FR-006**: En modo video grabado, el sistema MUST realizar la extracción de keypoints sobre una representación del fotograma sin difuminación destructiva y con la misma geometría que el video de salida, aplicando los filtros de aclaración antes de proyectar el esqueleto sobre el fotograma final.
- **FR-007**: El sistema MUST validar antes de iniciar que la configuración de extracción de keypoints es válida y que la entrada seleccionada (video o cámara) es accesible, comunicando cualquier error recuperable mediante mensajes claros en español.
- **FR-008**: El sistema MUST impedir la sobrescritura del video de entrada cuando la ruta de salida coincida con la de entrada, y MUST garantizar que ninguna ejecución modifique o genere archivos dentro de los directorios del dataset de entrenamiento.
- **FR-009**: El sistema MUST tolerar fotogramas sin detección total o parcial de keypoints sin interrumpir la visualización en vivo ni el procesamiento del video grabado.
- **FR-010**: Al finalizar el procesamiento de un video grabado, el sistema MUST informar la ubicación del video generado y un resumen del resultado (cantidad de fotogramas procesados, duración y tasa de procesamiento observada).
- **FR-011**: El sistema MUST respetar las reglas de privacidad del proyecto, manteniendo los videos de entrada de prueba y los videos procesados de salida en ubicaciones locales excluidas del control de versiones.
- **FR-012**: Para la proyección visual del esqueleto y los keypoints en ambos modos, el sistema MUST utilizar por defecto la definición de esqueleto Holistic LSEC ya existente en el proyecto, permitiendo al usuario indicar opcionalmente una definición de esqueleto alternativa válida.

### Key Entities

- **Configuración de extracción compartida**: Subconjunto de parámetros de la configuración del dataset de entrenamiento correspondiente a la detección y seguimiento de keypoints, geometría de encuadre, máscara de persona y filtros de aclaración habilitados; excluye muestreo de frames, aumentación y rutas del dataset.
- **Fuente de video de prueba**: Entrada seleccionada por el usuario para la sesión de prueba, correspondiente a una cámara en vivo o a un archivo de video grabado.
- **Esqueleto y keypoints por fotograma**: Conjunto de puntos clave detectados (postura, rostro y manos) y sus conexiones visibles proyectadas sobre cada fotograma.
- **Video procesado de salida**: Archivo de video generado exclusivamente en modo de video grabado, que combina los filtros de aclaración definidos en la configuración con la proyección del esqueleto y los keypoints.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: El 100% de los videos grabados válidos procesados generan un archivo de video reproducible que incluye los filtros de aclaración habilitados y la proyección del esqueleto, conservando el total de fotogramas de la entrada (sin reducción a keyframes ni generación de variantes aumentadas).
- **SC-002**: En modo cámara en vivo, la visualización con el esqueleto y los keypoints proyectados inicia en menos de 5 segundos y mantiene una fluidez mínima de 15 fotogramas por segundo en el entorno de referencia del proyecto.
- **SC-003**: El 100% de los cambios realizados en los parámetros de extracción de keypoints dentro de la configuración del dataset se reflejan directamente en Mediapipe tester sin requerir configuraciones duplicadas.
- **SC-004**: El 100% de los escenarios de error previstos (video inexistente, cámara no disponible, configuración inválida o intento de sobrescribir la entrada) informan un mensaje comprensible en español en menos de 3 segundos sin corromper archivos de entrada ni alterar el dataset.
- **SC-005**: El 100% de las pruebas existentes del pipeline de visión continúan aprobándose sin regresiones tras la incorporación del submódulo.

## Assumptions

- Se asume que la configuración compartida utilizada por defecto es la misma configuración principal de construcción del dataset de entrenamiento del pipeline de visión, permitiendo opcionalmente indicar otra ruta compatible si el usuario lo necesita.
- Se asume que el modo cámara en vivo requiere un entorno local con acceso a cámara y pantalla para mostrar la ventana en tiempo real, mientras que el modo video grabado puede ejecutarse en entornos sin pantalla.
- Se asume que las rutas de salida por defecto para videos procesados apuntan a un directorio local ignorado por el control de versiones para preservar la privacidad de las muestras.
- Se asume que Mediapipe tester no realiza inferencia de glosas ni entrenamiento de modelos; su responsabilidad se limita a observar y validar la extracción de keypoints.
