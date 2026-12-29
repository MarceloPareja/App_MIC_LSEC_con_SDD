# Feature Specification: Optimización paralela y relleno temporal (forward_fill) en preprocesamiento

**Feature Branch**: `011-preprocesamiento-paralelo-forward-fill`

**Created**: 2026-12-28

**Status**: Draft

**Input**: User description: "Acelera y optimiza la etapa de preprocesamiento usando paralelización de CPU como se realiza en la aumentación. Adicionalmente, agrega una configuración opcional al preprocesamiento que permita usar \"forward_fill\" para completar los puntos faltantes en un frame según la siguiente lógica: Si la confianza de detección es baja en un frame y hay keypoints faltantes, se duplican las posiciones de esos keypoints buscando en los frameworks anteriores hasta encontrar el más reciente que los tenga."

## Clarifications

### Session 2026-12-28

- Q: Cuando `forward_fill` copia un keypoint desde un keyframe anterior, ¿qué debe suceder con sus atributos de confianza (`visibility`, `presence`), su marca de fuera de cuadro (`out_of_frame`) y la bandera de detección del grupo? (FR-007, FR-012) → A: Copiar coordenadas junto con `visibility`/`presence` del keyframe fuente, marcar `out_of_frame = false` y activar la bandera de detección del grupo cuando quede poblado, sin agregar campos nuevos al esquema de keypoints.
- Q: ¿En qué archivo o nivel de configuración deben definirse las nuevas opciones de paralelización (`workers`) y `forward_fill`? (FR-001, FR-005, FR-006) → A: Únicamente en la configuración de la etapa de preprocesamiento (igual que `workers` en la etapa de aumentación), propagándose internamente durante la ejecución de la etapa.
- Q: Si una muestra falla durante una ejecución en paralelo del preprocesamiento, ¿el sistema debe terminar de evaluar el resto del lote para reportar todos los fallos juntos o detener los demás trabajadores al primer fallo? (FR-004, Edge Cases) → A: Completar el lote en paralelo, recopilar todas las muestras fallidas y luego fallar la pasada reportando todos los errores (preservando la salida previa intacta).

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Acelerar el preprocesamiento con paralelización de CPU (Priority: P1)

Como persona que prepara el dataset de señas, quiero que la etapa de preprocesamiento procese múltiples muestras de video en paralelo aprovechando varios núcleos de CPU —de forma coherente con cómo lo hace la etapa de aumentación— y me permita configurar el número de trabajadores o dejarlo automático, para reducir significativamente el tiempo total de preparación del dataset sin alterar la calidad ni la integridad de los resultados.

**Why this priority**: El preprocesamiento es el mayor cuello de botella temporal del flujo de preparación de datos; paralelizarlo reduce directamente el tiempo de iteración en equipos multinúcleo manteniendo la compatibilidad con el resto del pipeline.

**Independent Test**: Ejecutar la etapa de preprocesamiento sobre un conjunto autorizado de videos con ejecución en serie (1 trabajador) y con múltiples trabajadores de CPU, y verificar que ambos producen un conjunto de muestras, índice, resumen y manifest equivalentes, con menor tiempo total de ejecución en el modo paralelo.

**Acceptance Scenarios**:

1. **Given** un dataset válido de múltiples videos y una configuración de preprocesamiento sin cantidad explícita de trabajadores, **When** se ejecuta la etapa en un equipo multinúcleo, **Then** el sistema selecciona automáticamente un nivel de paralelismo de CPU adecuado al equipo y a la cantidad de videos, procesa las muestras en paralelo y genera la salida completa y válida.
2. **Given** una configuración de preprocesamiento con un número explícito de trabajadores (por ejemplo `1` para modo serie o `N` para limitar la concurrencia), **When** se ejecuta la etapa, **Then** el sistema respeta el límite configurado y registra en el manifest la cantidad efectiva de trabajadores utilizados y las métricas de rendimiento de la pasada.
3. **Given** un conjunto de videos en el que una o más muestras fallan durante una ejecución en paralelo, **When** termina la pasada, **Then** el sistema reporta los errores de las muestras fallidas, evita publicar una salida parcial o corrupta y conserva intacta cualquier salida anterior válida.
4. **Given** un mismo conjunto de videos y la misma configuración funcional, **When** se compara la salida generada con `1` trabajador frente a la generada con varios trabajadores, **Then** el conjunto de muestras procesadas, sus artefactos y el orden determinista del índice y resumen son equivalentes.

---

### User Story 2 - Completar keypoints faltantes mediante `forward_fill` opcional (Priority: P2)

Como persona que prepara datos para el clasificador, quiero habilitar opcionalmente una configuración de `forward_fill` en el preprocesamiento para que, cuando un frame presente baja confianza de detección y tenga keypoints faltantes, sus posiciones se completen automáticamente copiando las del frame anterior más reciente donde esos keypoints sí estuvieron disponibles, mejorando la continuidad temporal de las secuencias.

**Why this priority**: Los frames con oclusión momentánea, desenfoque de movimiento o baja confianza dejan huecos en los keypoints que degradan la calidad de las secuencias; poder activarlo opcionalmente permite mejorar la continuidad sin romper el comportamiento actual cuando no se habilita.

**Independent Test**: Ejecutar el preprocesamiento sobre una secuencia de prueba que contenga frames con detección completa seguidos de frames con baja confianza y keypoints faltantes, primero con `forward_fill` desactivado y luego activado, y comprobar que solo cuando está activado los puntos faltantes reciben las coordenadas del frame anterior más reciente válido.

**Acceptance Scenarios**:

1. **Given** una configuración de preprocesamiento que omite o desactiva `forward_fill`, **When** se procesa un video con frames de baja confianza y keypoints faltantes, **Then** el comportamiento previo se conserva sin cambios y ningún keypoint faltante se rellena desde frames anteriores.
2. **Given** `forward_fill` activado y un frame con baja confianza de detección que tiene uno o más keypoints faltantes, **When** existe al menos un frame anterior con esos keypoints presentes y válidos, **Then** el sistema duplica en el frame actual la posición de cada keypoint faltante tomando el frame anterior más reciente que lo contenga.
3. **Given** `forward_fill` activado y varios frames consecutivos con baja confianza donde faltan los mismos keypoints, **When** existe un frame previo válido anterior al bloque afectado, **Then** cada frame afectado recupera la posición del frame anterior más reciente que sí tuvo esos keypoints válidos.
4. **Given** `forward_fill` activado y un frame con confianza de detección adecuada o sin keypoints faltantes, **When** se procesa dicho frame, **Then** sus keypoints detectados se conservan sin sobrescribirse con datos de frames anteriores.
5. **Given** `forward_fill` activado durante una pasada de preprocesamiento, **When** finaliza la etapa, **Then** el manifest registra que `forward_fill` estuvo activo junto con sus parámetros efectivos y el conteo de puntos o frames completados, y los keypoints resultantes siguen siendo consumibles por las etapas posteriores.

---

### User Story 3 - Combinar paralelización y `forward_fill` de forma trazable y reproducible (Priority: P3)

Como persona que ejecuta experimentos reproducibles del pipeline, quiero poder activar simultáneamente la paralelización de CPU y `forward_fill` obteniendo resultados reproducibles, independientes del orden de finalización de los trabajadores, y con trazabilidad completa en el manifest.

**Why this priority**: En uso real ambas capacidades se emplearán juntas; garantizar independencia entre muestras y trazabilidad evita discrepancias entre corridas locales o en distintos equipos.

**Independent Test**: Ejecutar la etapa con `forward_fill` activado en modo serie (`1` trabajador) y en modo paralelo (`N > 1` trabajadores) sobre las mismas muestras, verificando que los keypoints completados y los conteos reportados coinciden exactamente.

**Acceptance Scenarios**:

1. **Given** `forward_fill` activado y múltiples muestras procesadas en paralelo, **When** concluye la etapa, **Then** el relleno temporal de cada muestra usa exclusivamente los frames anteriores de esa misma muestra, sin contaminación entre videos distintos.
2. **Given** la misma configuración con `forward_fill` activado ejecutada con `1` trabajador y con `N` trabajadores, **When** se comparan los keypoints exportados y los conteos del manifest, **Then** los resultados son idénticos.

---

### Edge Cases

- **Sin frame anterior válido**: Si el primer keyframe seleccionado de la muestra (o un bloque inicial de keyframes) tiene baja confianza y keypoints faltantes, no existe un keyframe previo de donde copiar; esos keypoints deben permanecer faltantes sin inventar coordenadas ni copiar desde keyframes posteriores.
- **Keypoints parcialmente faltantes**: Si en un frame de baja confianza faltan solo algunos keypoints (por ejemplo, una mano) mientras otros sí fueron detectados válidamente (por ejemplo, la otra mano o el torso), solo deben completarse los faltantes sin sobrescribir los detectados válidamente.
- **Fuentes históricas distintas por keypoint**: Si el keypoint A estuvo presente por última vez en el frame `t-1` y el keypoint B estuvo presente por última vez en el frame `t-3`, al rellenar el frame `t` cada uno debe tomar su propio frame anterior más reciente (`t-1` para A y `t-3` para B).
- **Configuración de trabajadores inválida o sobredimensionada**: Si se configura un valor menor a `1` o no numérico para trabajadores, la configuración debe rechazarse antes de iniciar el procesamiento; si se configuran más trabajadores que videos elegibles, el sistema debe limitar la concurrencia efectiva al número de muestras disponibles.
- **Dataset con un solo video**: Si solo hay una muestra elegible, el sistema debe evitar sobrecarga innecesaria de paralelización y completar la ejecución correctamente.
- **Interrupción o fallo en un trabajador**: Si una o más muestras fallan en un trabajador, el lote debe concluir su evaluación para recopilar todos los errores antes de fallar la pasada; si la ejecución es interrumpida externamente a mitad del lote, la pasada tampoco puede marcarse como completada ni reemplazar la salida previa configurada.
- **Umbral de confianza fuera de rango**: Si se configura un umbral de confianza inválido (menor que `0` o mayor que `1`), la etapa debe rechazar la configuración con un error explícito antes de procesar videos.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: La configuración de la etapa de preprocesamiento MUST admitir una opción de cantidad de trabajadores de CPU (entero positivo `>= 1` u omitido para selección automática) y umbrales opcionales de protección de recursos (uso máximo de CPU, tope automático de trabajadores, RAM estimada por trabajador y RAM libre de reserva), definidos únicamente en la configuración de dicha etapa de forma consistente con la etapa de aumentación y propagados internamente durante su ejecución.
- **FR-002**: El preprocesamiento MUST calcular la concurrencia efectiva respetando los umbrales seguros de CPU y RAM disponible (tanto en selección automática como acotando con advertencia cualquier valor explícito de `workers > 1` que supere el límite seguro para evitar consumo excesivo de RAM/CPU), y cuando el resultado efectivo sea `1` MUST ejecutarse en serie sin sobrecarga de paralelismo.
- **FR-003**: El procesamiento paralelo de muestras MUST aislar completamente el estado entre muestras, evitar conflictos de escritura en disco y producir el mismo conjunto de artefactos, índice y resumen en orden determinista que la ejecución en serie.
- **FR-004**: El preprocesamiento MUST preservar la garantía transaccional existente al ejecutarse en paralelo: los artefactos se generan en un directorio temporal y solo reemplazan la salida configurada si la pasada completa es válida; ante fallos de muestras individuales, el lote paralelo MUST completarse para recopilar y reportar todas las muestras fallidas antes de abortar la publicación, dejando intacta la salida anterior (así como ante interrupciones).
- **FR-005**: La etapa de preprocesamiento MUST validar la configuración de trabajadores, umbrales de recursos (CPU/RAM) y `forward_fill` antes de iniciar el procesamiento de videos, rechazando valores fuera de rango o tipos inválidos con un mensaje de error claro.
- **FR-006**: La configuración de la etapa de preprocesamiento MUST ofrecer una opción para activar o desactivar `forward_fill` (y su umbral de confianza), definida únicamente en dicha configuración de etapa y desactivada por defecto para mantener compatibilidad total con ejecuciones existentes.
- **FR-007**: Cuando `forward_fill` esté activado y un frame presente baja confianza de detección con keypoints faltantes, el sistema MUST completar cada keypoint faltante copiando sus coordenadas y atributos de confianza (`visibility`, `presence`) del keyframe anterior más reciente de la misma muestra donde esté presente y válido, marcando `out_of_frame = false` y activando la bandera de detección del grupo cuando quede poblado.
- **FR-008**: La evaluación de baja confianza de detección y faltantes para `forward_fill` MUST aplicarse a nivel de cada keypoint individual y/o grupo anatómico ausente (`pose`, `face`, `left_hand`, `right_hand`): cuando un grupo no se detecta en el frame o un keypoint presenta una confianza (visibilidad/presencia) por debajo del umbral configurable (valor por defecto `0.5`), el sistema MUST considerarlo faltante y completar únicamente ese keypoint o grupo, conservando intactos los puntos válidamente detectados.
- **FR-009**: La búsqueda de frames anteriores para `forward_fill` MUST operar únicamente sobre la secuencia ordenada de keyframes ya seleccionados de la muestra (los 10–15 frames finales exportados para la estrategia activa), buscando hacia atrás hasta el keyframe más reciente que contenga ese keypoint con detección válida.
- **FR-010**: Cuando `forward_fill` esté activado y no exista ningún frame anterior válido para un keypoint faltante, el sistema MUST mantener dicho keypoint como faltante sin rellenar desde frames futuros ni generar coordenadas artificiales.
- **FR-011**: El sistema MUST conservar sin alteración los keypoints que sí fueron detectados válidamente en un frame, aplicando `forward_fill` únicamente a los keypoints faltantes elegibles.
- **FR-012**: Los keypoints generados con `forward_fill` MUST respetar sin cambios el esquema vigente de salida del preprocesamiento (sin agregar campos nuevos por keypoint) para que las etapas posteriores (aumentación, entrenamiento e inferencia) los consuman como puntos válidos sin cambios incompatibles.
- **FR-013**: El manifest de la etapa de preprocesamiento MUST registrar la configuración efectiva de paralelización (trabajadores solicitados, trabajadores efectivos, umbrales de recursos CPU/RAM aplicados y motivo del límite), la configuración efectiva de `forward_fill` (habilitado y parámetros aplicados), las métricas de rendimiento (latencia por muestra, tasa de procesamiento y condiciones de evaluación) y un resumen del efecto de `forward_fill` cuando esté activo (cantidad de frames y/o keypoints completados).
- **FR-014**: Las métricas de rendimiento registradas en el manifest MUST reflejar correctamente tanto la latencia por muestra como el tiempo total y la tasa de procesamiento de la ejecución paralela o en serie.

### Key Entities *(include if feature involves data)*

- **Configuración de preprocesamiento**: Parámetros de la etapa que incluyen la cantidad opcional de trabajadores de CPU y las opciones de `forward_fill` (habilitación y umbral de confianza aplicable).
- **Secuencia de frames de muestra**: Colección ordenada cronológicamente de frames pertenecientes a un único video/muestra, cada uno con sus keypoints detectados y sus indicadores de detección y confianza.
- **Keypoint completado por `forward_fill`**: Punto anatómico faltante en un frame con baja confianza cuya posición fue copiada del frame anterior más reciente de la misma muestra que lo contenía válidamente.
- **Resumen de ejecución en manifest**: Registro estructurado que consolida trabajadores efectivos, parámetros de `forward_fill`, conteos de puntos/frames rellenados y métricas de latencia y rendimiento de la pasada.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: En un equipo con al menos 4 núcleos de CPU y un lote de 8 o más videos, el tiempo total de ejecución del preprocesamiento en modo paralelo se reduce en al menos un 40% respecto a la ejecución en serie (`1` trabajador) sobre el mismo lote.
- **SC-002**: El 100% de las muestras procesadas en modo paralelo produce artefactos, índice y orden de registros equivalentes a los obtenidos con `1` trabajador, sin pérdida ni corrupción de archivos.
- **SC-003**: Con `forward_fill` desactivado, el 100% de los keypoints exportados coincide con el comportamiento previo a esta funcionalidad (cero regresión en ejecuciones por defecto).
- **SC-004**: Con `forward_fill` activado sobre secuencias de prueba con huecos controlados tras frames válidos, el 100% de los keypoints faltantes elegibles recupera exactamente las coordenadas del frame anterior más reciente que los contiene, y el 0% de los keypoints faltantes sin historial previo se rellena desde frames futuros.
- **SC-005**: El 100% de las ejecuciones completadas registra en el manifest los trabajadores efectivos, la configuración efectiva de `forward_fill`, los conteos de relleno cuando aplica y las métricas de latencia y tasa de procesamiento con condiciones de evaluación documentadas.
- **SC-006**: Ante cualquier fallo de muestra o configuración inválida durante una ejecución paralela, el 100% de las salidas válidas previas permanece intacto y la pasada no se marca como completada.

## Assumptions

- La etapa de preprocesamiento sigue operando sobre conjuntos de videos independientes (una muestra = un video), lo que permite paralelizar a nivel de muestra sin dependencias entre videos.
- La configuración opcional de trabajadores sigue la misma convención ya adoptada en la etapa de aumentación (valor omitido = automático según núcleos de CPU disponibles; `1` = ejecución en serie; entero `> 1` = límite superior de trabajadores).
- El comportamiento por defecto de `forward_fill` es desactivado (`false`), de modo que configuraciones existentes no cambian sus resultados de forma inesperada.
- Si el umbral de confianza es configurable y el usuario no indica un valor específico al activar `forward_fill`, se aplicará un valor por defecto razonable (por ejemplo `0.5`) documentado en la configuración y registrado en el manifest.
- Esta funcionalidad se limita a la etapa de preprocesamiento; no modifica el algoritmo de aumentación, entrenamiento ni la inferencia en tiempo real de la aplicación móvil.
