# Especificación de Funcionalidad: Probador Visual de Aumentación (`augmentation_tester`)

**Feature Branch**: `feature/013-bistream-mobilnet-lstm`

**Created**: 2026-12-31

**Status**: Draft

**Input**: User description: "Crea un módulo llamado `augmentation_tester` dentro del modelo `002-modelo-lstm`. Este módulo de pruebas permitirá pasar los frames y keypoints de un video en `dataset_out`, y se escogerá un frame (que tenga mayor confianza de detección de puntos) para obtener como resultado variantes del frame aumentadas usando todas las técnicas disponibles que usa actualmente para aumentación `on-the-fly`. Igualmente, por cada variante aumentada, debe generarse una imagen o plot donde se dibujen los respectivos puntos del frame aplicados la transformación. Si es transformación solo de imagen entonces no deben generarse estos plots de keypoints."

## Clarifications

### Session 2026-12-31

- Q: ¿Cómo deseas que se generen los gráficos de keypoints para cada variante aumentada que transforma puntos clave? → A: Opción C (imagen compuesta lado a lado: frame aumentado a la izquierda y gráfico de keypoints sobre fondo blanco a la derecha) para transformaciones conjuntas de imagen y keypoints; Opción B (gráfico independiente de keypoints sobre fondo blanco, sin frame) para transformaciones solo de keypoints.
- Q: ¿De qué forma deseas proporcionar el video de `dataset_out` al ejecutar `augmentation_tester`? → A: Opción C: aceptar tanto rutas directas (carpeta de frames + archivo JSON de keypoints) como selección por catálogo (`dataset_out` + `sample_id`), siendo ambos modos mutuamente excluyentes.
- Q: ¿Qué criterio debe usar el módulo para calcular la confianza de detección de puntos de cada frame y elegir el mejor? → A: Opción A: promedio global sobre los 83 puntos LSEC, sumando la confianza (`visibility`, o `presence` cuando aplique) de los puntos válidos dentro de cuadro y dividiendo entre 83 (puntos ausentes o fuera de cuadro aportan `0`).
- Q: ¿En qué formato visual deben procesarse y guardarse las imágenes aumentadas del frame seleccionado? → A: Opción A: formato exacto del modelo (escala de grises redimensionada al `image_size` configurado, por defecto `224×224`), fiel 1:1 a la aumentación *on-the-fly* del entrenamiento.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Inspección visual de todas las técnicas de aumentación sobre el mejor frame (Priority: P1)

Como integrante del equipo de desarrollo de modelos de LSEC, quiero proporcionar los frames y keypoints de un video procesado en `dataset_out` al módulo `augmentation_tester` para que seleccione automáticamente el frame con mayor confianza de detección de puntos y genere una variante aumentada del frame por cada técnica disponible actualmente en la aumentación *on-the-fly*, de modo que pueda verificar visualmente el efecto real de cada transformación sobre los datos del proyecto.

**Why this priority**: Es el núcleo de la funcionalidad solicitada: sin la carga del video, la selección automática del mejor frame y la aplicación individual de todas las técnicas disponibles, no es posible auditar visualmente la aumentación *on-the-fly*.

**Independent Test**: Se puede probar de forma independiente entregando una muestra válida de `dataset_out` (carpeta de frames y archivo de keypoints) y verificando que el módulo identifica el frame con mayor confianza de detección y genera una imagen aumentada por cada técnica habilitada en la configuración de aumentación *on-the-fly*, además del frame original de referencia.

**Acceptance Scenarios**:

1. **Given** un video válido en `dataset_out` con múltiples frames y su archivo de keypoints correspondiente, **When** se ejecuta `augmentation_tester` sobre esa muestra, **Then** el sistema selecciona automáticamente el frame con la mayor confianza agregada de detección de puntos y genera una imagen aumentada por cada una de las técnicas disponibles actualmente en la aumentación *on-the-fly* (rotación ligera, traslación, escala, ruido gaussiano y cambio de contraste), junto con el frame original de referencia.
2. **Given** un video donde distintos frames tienen niveles desiguales de detección (algunos con manos parciales o baja confianza y uno con detección completa y alta confianza), **When** se ejecuta `augmentation_tester`, **Then** el reporte de salida identifica explícitamente el índice del frame elegido y su puntaje de confianza, coincidiendo con el frame de mayor confianza de la secuencia.
3. **Given** una ejecución repetida sobre la misma muestra con la misma semilla aleatoria, **When** se ejecuta `augmentation_tester` dos veces, **Then** el módulo selecciona exactamente el mismo frame y produce variantes aumentadas reproducibles con los mismos parámetros aplicados.

---

### User Story 2 - Visualización sincronizada de keypoints transformados y exclusión en técnicas solo de imagen (Priority: P1)

Como persona encargada de validar la integridad geométrica del entrenamiento multimodal, quiero que por cada variante aumentada que modifique los puntos clave se genere además una imagen o gráfico donde se dibujen los puntos transformados correspondientes al frame, y que no se genere ningún gráfico de puntos para aquellas técnicas que solo alteran la imagen, de modo que pueda confirmar de un vistazo que los keypoints permanecen alineados con la persona y evitar artefactos redundantes.

**Why this priority**: La coherencia entre la imagen aumentada y los keypoints transformados es crítica en un modelo bi-stream; un desfase espacial arruinaría el entrenamiento. Al mismo tiempo, omitir gráficos de keypoints en transformaciones exclusivamente fotométricas (como cambio de contraste) cumple un requisito explícito del usuario y mantiene limpia la carpeta de resultados.

**Independent Test**: Se puede probar inspeccionando los archivos generados tras una ejecución completa: debe existir un gráfico/imagen de keypoints para el frame original de referencia y para cada técnica que transforma keypoints (rotación ligera, traslación, escala y ruido gaussiano), y NO debe existir ningún gráfico/imagen de keypoints para las técnicas solo de imagen (cambio de contraste).

**Acceptance Scenarios**:

1. **Given** una ejecución exitosa de `augmentation_tester` sobre un video válido, **When** se aplica una técnica que transforma tanto imagen como keypoints (por ejemplo rotación ligera, traslación, escala o ruido gaussiano), **Then** se genera la imagen aumentada del frame y, adicionalmente, una visualización gráfica con los keypoints transformados dibujados sobre las coordenadas resultantes de esa variante.
2. **Given** una ejecución exitosa de `augmentation_tester` sobre un video válido, **When** se aplica una técnica clasificada como transformación solo de imagen (por ejemplo cambio de contraste), **Then** se genera la imagen aumentada del frame y NO se genera ningún gráfico ni imagen de keypoints para esa variante.
3. **Given** una transformación geométrica que desplaza ciertos keypoints fuera de los límites visibles del frame, **When** se genera el gráfico de keypoints de esa variante, **Then** los puntos que quedaron marcados fuera de cuadro no distorsionan ni rompen la visualización de los puntos válidos dentro del cuadro.

---

### User Story 3 - Trazabilidad y resumen interpretable de la prueba (Priority: P2)

Como desarrollador que revisa varias muestras para ajustar parámetros de aumentación, quiero obtener un resumen claro (en salida legible y/o archivo de metadatos en la carpeta de resultados) que indique qué video se evaluó, qué frame se seleccionó, qué técnicas se aplicaron, si cada técnica generó o no gráfico de keypoints y dónde quedaron guardados los archivos, para revisar y comparar pruebas sin adivinar qué parámetros se usaron.

**Why this priority**: Facilita el análisis iterativo y la depuración de parámetros de aumentación cuando se prueban distintos videos o configuraciones, sin bloquear el valor central de las historias P1.

**Independent Test**: Se puede probar ejecutando el módulo sobre un video válido y comprobando que se produce un resumen estructurado con el origen de la muestra, el frame elegido, su confianza, la semilla empleada y el inventario exacto de archivos generados por técnica.

**Acceptance Scenarios**:

1. **Given** una ejecución completada de `augmentation_tester`, **When** el usuario revisa la carpeta de salida y el mensaje final, **Then** encuentra nombres de archivo autoexplicativos por técnica y un resumen estructurado que enumera cada variante, indica si modificó keypoints y señala la ruta de cada artefacto generado.
2. **Given** una configuración personalizada de rangos de aumentación (por ejemplo menor ángulo de rotación o diferente factor de escala), **When** el usuario ejecuta `augmentation_tester` con esa configuración, **Then** las variantes generadas respetan esos rangos y el resumen refleja los parámetros de configuración usados.

---

### Edge Cases

- **Video sin keypoints detectados o con confianza cero en todos los frames**: El sistema informa el motivo de forma comprensible o aplica un criterio de desempate determinista (primer frame válido) advirtiendo que no hubo detecciones confiables, sin fallar con divisiones por cero ni gráficos corruptos.
- **Empate exacto de confianza máxima entre dos o más frames**: El sistema resuelve el empate de forma determinista seleccionando el frame con el menor índice de la secuencia.
- **Desajuste entre frames disponibles y entradas en el archivo de keypoints**: Si faltan archivos de imagen referenciados por keypoints o el video no contiene frames utilizables, el módulo detiene la ejecución antes de generar salidas parciales y muestra un mensaje de error claro en español indicando el archivo o ruta problemática.
- **Directorio de salida inexistente o no vacío**: Si el directorio de salida no existe, el módulo lo crea automáticamente; si ya contiene resultados previos, evita mezclar archivos obsoletos o advierte/sobrescribe de forma predecible los artefactos de la ejecución actual.
- **Transformaciones con magnitud aleatoria cercana a cero**: Aunque los parámetros aleatorios se muestreen dentro del rango configurado del entrenamiento *on-the-fly*, el módulo registra o aplica la transformación con la semilla controlada para que el usuario pueda distinguir si el efecto fue sutil y reproducirlo o variar la semilla.
- **Privacidad de las salidas**: Los archivos de imagen y gráficos generados a partir de videos de `dataset_out` deben escribirse por defecto en una ubicación ignorada por el control de versiones para evitar fugas accidentales de material visual de participantes.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: El sistema MUST proveer un módulo `augmentation_tester` dentro del componente `002-modelo-lstm` accesible tanto programáticamente como desde la interfaz de línea de comandos del componente.
- **FR-002**: El sistema MUST aceptar la entrada del video mediante dos modos mutuamente excluyentes: (a) rutas directas a la carpeta de frames y al archivo de keypoints, o (b) ruta raíz de `dataset_out` junto con el identificador de muestra (`sample_id`). En ambos modos debe validar la existencia y correspondencia entre las imágenes de los frames y los registros de keypoints, y rechazar con un error claro las combinaciones ambiguas o incompletas.
- **FR-003**: El sistema MUST evaluar la confianza de detección de cada frame calculando el promedio global sobre los 83 puntos LSEC definidos en el modelo: suma la confianza (`visibility`, o `presence` cuando aplique) de cada punto válido dentro de cuadro y divide entre 83, aportando `0` cualquier punto ausente o fuera de cuadro. Debe seleccionar automáticamente el frame con mayor puntaje (resolviendo empates de forma determinista por menor índice de frame).
- **FR-004**: El sistema MUST reutilizar las mismas técnicas de aumentación *on-the-fly* actualmente disponibles en `002-modelo-lstm` (excluyendo cualquier técnica prohibida como el espejado horizontal) y respetar la configuración vigente de técnicas y rangos.
- **FR-005**: El sistema MUST preprocesar el frame seleccionado al mismo formato visual que consume el entrenamiento *on-the-fly* del modelo (escala de grises redimensionada al `image_size` configurado, por defecto `224×224`), conservar la imagen de referencia del frame original preprocesado sin aumentar y generar una variante aumentada por cada técnica disponible actualmente en la aumentación *on-the-fly*.
- **FR-006**: El sistema MUST clasificar el alcance de cada técnica en una de tres categorías: `imagen_y_keypoints`, `solo_imagen` o `solo_keypoints`.
- **FR-007**: Para cada variante generada mediante una técnica de alcance `imagen_y_keypoints` (actualmente: rotación ligera, traslación, escala y ruido gaussiano), el sistema MUST generar la imagen aumentada del frame y, adicionalmente, una visualización compuesta lado a lado (frame aumentado a la izquierda y gráfico de los keypoints transformados sobre fondo blanco a la derecha), diferenciando visualmente los grupos anatómicos (pose, rostro, mano izquierda y mano derecha) y omitiendo o diferenciando los puntos fuera de cuadro. Para técnicas de alcance `solo_keypoints`, el sistema MUST generar un gráfico independiente de los keypoints transformados sobre fondo blanco (sin frame de imagen).
- **FR-008**: Para cada variante generada mediante una técnica de alcance `solo_imagen` (actualmente: cambio de contraste), el sistema MUST generar únicamente la imagen aumentada del frame y MUST NOT generar gráfico ni imagen de keypoints.
- **FR-009**: El sistema MUST generar también una visualización compuesta lado a lado del frame original de referencia y sus keypoints originales sobre fondo blanco para permitir la comparación visual antes y después de cada transformación.
- **FR-010**: El sistema MUST soportar una semilla aleatoria configurable para garantizar resultados deterministas y reproducibles ante las mismas entradas y configuración.
- **FR-011**: El sistema MUST guardar las imágenes, los gráficos de keypoints y un resumen estructurado de la ejecución en un directorio de salida configurable, usando por defecto una ruta excluida del control de versiones para proteger la privacidad de los videos.
- **FR-012**: El sistema MUST comunicar errores recuperables (rutas inexistentes, video sin frames válidos, archivo de keypoints malformado o configuración inválida) mediante mensajes claros y accionables en español, sin generar artefactos incompletos o engañosos.

### Key Entities *(include if feature involves data)*

- **Muestra de Video (`dataset_out`)**: Conjunto compuesto por una secuencia de imágenes de frames y su archivo asociado de keypoints estructurados por frame y grupo anatómico (`pose`, `face`, `left_hand`, `right_hand`), donde cada punto incluye coordenadas espaciales, indicador de visibilidad/confianza y bandera de fuera de cuadro.
- **Frame Seleccionado**: El único frame de la muestra elegido automáticamente por obtener la mayor puntuación de confianza de detección de keypoints, junto con su índice dentro de la secuencia y sus puntos clave originales.
- **Técnica de Aumentación**: Cada transformación habilitada en la aumentación *on-the-fly* de `002-modelo-lstm`, caracterizada por su nombre, sus parámetros/rangos configurables y su clasificación de alcance (`imagen_y_keypoints`, `solo_imagen` o `solo_keypoints`).
- **Variante Aumentada**: Resultado de aplicar una técnica específica sobre el frame seleccionado (y sus keypoints, cuando corresponda), compuesto por la imagen aumentada generada y, condicionalmente, el gráfico de keypoints transformados.
- **Resumen de Prueba**: Registro estructurado de la ejecución que documenta la muestra de entrada, el índice y la confianza del frame seleccionado, la semilla utilizada, el listado de técnicas ejecutadas, su clasificación y las rutas de todos los archivos generados.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: El 100% de las técnicas actualmente habilitadas en la aumentación *on-the-fly* producen su imagen aumentada correspondiente en una única ejecución del módulo sobre un video válido de `dataset_out`.
- **SC-002**: El 100% de las técnicas que transforman keypoints generan su gráfico/imagen de keypoints alineado, y el 0% de las técnicas clasificadas como solo de imagen generan gráficos de keypoints.
- **SC-003**: En el 100% de las secuencias de prueba con niveles variados de detección, el frame seleccionado automáticamente corresponde exactamente al frame con mayor confianza de detección de keypoints (con desempate determinista por menor índice).
- **SC-004**: Dos ejecuciones consecutivas sobre el mismo video y con la misma semilla producen resultados idénticos en la selección del frame y en los artefactos generados en el 100% de los casos.
- **SC-005**: Una persona del equipo puede ejecutar la inspección visual completa de un video de `dataset_out` y abrir todas las variantes y gráficos generados en menos de 10 segundos en un equipo local estándar.
- **SC-006**: El 100% de las entradas inválidas contempladas (rutas inexistentes, frames faltantes o keypoints corruptos) producen un mensaje de error claro en español sin generar archivos corruptos ni fallos silenciosos.

## Assumptions

- Cada técnica disponible en la aumentación *on-the-fly* se aplica de forma individual sobre el frame seleccionado (una variante por técnica) para que el usuario pueda aislar y auditar visualmente el comportamiento de cada transformación; las combinaciones aleatorias de múltiples técnicas del entrenamiento no sustituyen la vista individual por técnica.
- El cálculo de confianza de detección por frame utiliza la fórmula de promedio global sobre los 83 puntos LSEC (`pose`, `face`, `left_hand`, `right_hand`), tratando cualquier punto ausente o fuera de cuadro como `0`, de modo que se prioricen frames con mayor completitud y calidad de detección.
- En el estado actual del modelo `002-modelo-lstm`, las técnicas disponibles *on-the-fly* son cinco: `rotacion_ligera`, `traslacion`, `escala`, `ruido_gaussiano` (todas modifican imagen y keypoints) y `cambio_contraste` (solo imagen). Si en el futuro se añaden o desactivan técnicas en la configuración de aumentación, el módulo se adaptará automáticamente a las técnicas configuradas y a su clasificación.
- Los artefactos visuales producidos se almacenan por defecto dentro de una carpeta de salida local ignorada por Git (por ejemplo bajo el directorio de salidas de `002-modelo-lstm`), manteniendo la política de privacidad del proyecto.
- El nombre del módulo solicitado explícitamente por el usuario (`augmentation_tester`) se preserva para la invocación y referencia principal, mientras que las funciones internas, mensajes, documentación y pruebas mantienen el uso obligatorio del español conforme a la constitución del proyecto.
