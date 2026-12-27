# Feature Specification: Pipeline local en cuatro etapas aisladas

**Feature Branch**: `008-pipeline-cuatro-etapas`

**Created**: 2026-12-27

**Status**: Draft

**Input**: User description: "Separar por completo el pipeline en cuatro etapas y cuatro entornos: preprocesamiento y extracción de frames, aumentación con gráficos de keypoints y particiones, entrenamiento con informe y gráficas, e inferencia con modelo entrenado y videos externos. Cada etapa genera un manifest propio y exportables."

## Clarifications

### Session 2026-12-27

- Q: Should the fourth stage cover only inference on external videos, or must it also produce an evaluation of those inferences? (FR-001) → A: Solo inferencia; la evaluación de calidad queda en el informe de entrenamiento.
- Q: When a preprocessing pass starts, should the previous `dataset_out` be deleted immediately or preserved until the new pass succeeds? (FR-004, FR-011) → A: Temporal y sustituir al final; si falla o se interrumpe, la salida anterior permanece intacta.
- Q: Which runtime should the inference stage use to load the trained model and process external videos? (Assumption: inference runtime) → A: Runtime TFLite ligero, sin Keras ni dependencias de entrenamiento.
- Q: Should data augmentation produce variants for every sample before splitting, or only for training-split samples while validation and test keep only originals? (FR-005, FR-007) → A: Aumentar solo entrenamiento; validación y prueba conservan solo la variante original.
- Q: When a stage output path is not one of the configured default outputs, how should replacement be authorized? (FR-004, FR-012) → A: Solo salidas configuradas; cualquier otra ruta se rechaza siempre.

## User Scenarios & Testing

### User Story 1 - Preparar y extraer (Priority: P1)

Como persona que prepara datos, quiero ejecutar únicamente el preprocesamiento y extracción de frames en un entorno aislado, sustituir la salida anterior solo cuando la nueva pasada sea válida y recibir un manifest para conocer exactamente qué se generó.

**Why this priority**: Es la fuente de datos de las etapas posteriores.

**Independent Test**: Ejecutar la etapa con una muestra autorizada y verificar que `dataset_out` contiene solo los resultados de la pasada actual, una única estrategia de extracción y un manifest válido.

**Acceptance Scenarios**:

1. **Given** que `dataset_out` contiene resultados anteriores, **When** se completa y valida una nueva pasada autorizada en un directorio temporal, **Then** los resultados anteriores se sustituyen al final; si la pasada falla o se interrumpe, permanecen intactos.
2. **Given** un conjunto de videos elegibles, **When** termina el preprocesamiento, **Then** los frames, keypoints y metadatos se guardan junto con un manifest que registra configuración, conteos, versiones y estado.
3. **Given** que una muestra falla, **When** termina la pasada, **Then** el manifest registra el error sin declarar la muestra como completada.

### User Story 2 - Aumentar, visualizar y particionar (Priority: P1)

Como persona que prepara el entrenamiento, quiero consumir `dataset_out`, generar originales y variantes aumentadas, ver puntos y segmentos sobre ejes cartesianos y obtener splits reproducibles de entrenamiento, validación y prueba.

**Why this priority**: Entrega una entrada trazable y lista para el entrenamiento sin repetir la extracción.

**Independent Test**: Consumir un dataset pequeño, ejecutar la aumentación y comprobar datos, gráficos por muestra/variante, ausencia de fuga de origen entre splits y manifest reproducible.

**Acceptance Scenarios**:

1. **Given** un dataset de entrada válido, **When** se ejecuta la aumentación y el particionado, **Then** `dataset_augmented` incluye una variante original para todas las muestras y las variantes habilitadas solo para las muestras del split de entrenamiento, con parámetros trazables.
2. **Given** landmarks válidos, **When** se generan visualizaciones, **Then** pyplot produce una imagen de coordenadas cartesianas con puntos y segmentos para la original y cada variante.
3. **Given** muestras relacionadas por video, origen o hash, **When** se crean splits, **Then** las muestras relacionadas permanecen en un solo split, las variantes aumentadas nunca salen del split de entrenamiento y la estructura y el manifest identifican entrenamiento, validación y prueba.

### User Story 3 - Entrenar y reportar (Priority: P1)

Como persona que entrena el clasificador, quiero elegir epochs, learning rate y perfil de entrenamiento CPU o GPU, consumir exclusivamente `dataset_augmented` y obtener un modelo exportable, un informe y sus gráficas.

**Why this priority**: Produce el artefacto necesario para inferencia, con evidencia de configuración y resultados.

**Independent Test**: Entrenar con datos sintéticos pequeños y verificar parámetros efectivos, perfil CPU/GPU y versiones registradas, artefactos del modelo, informe, gráficas y manifest de la etapa.

**Acceptance Scenarios**:

1. **Given** un dataset aumentado con splits válidos, **When** se inicia entrenamiento con parámetros configurados, **Then** el entrenamiento consume el split de entrenamiento y valida con el split de validación.
2. **Given** que termina el entrenamiento, **When** se exporta la etapa, **Then** quedan el modelo, el informe existente con sus gráficas y un manifest con hashes y versiones.
3. **Given** que faltan splits o hay un contrato incompatible, **When** se inicia entrenamiento, **Then** la etapa falla con un error explícito y no publica un paquete parcial como válido.
4. **Given** un perfil `cpu` o `gpu` configurado, **When** se inicia entrenamiento, **Then** la etapa valida plataforma y hardware compatibles, registra el perfil efectivo y las versiones instaladas, y rechaza perfiles incompatibles o ambos extras combinados sin hacer fallback silencioso.

### User Story 4 - Inferir videos externos (Priority: P2)

Como persona que prueba el clasificador, quiero consumir el modelo entrenado y videos externos en un entorno independiente, obteniendo inferencias y un manifest de la ejecución.

**Why this priority**: Permite probar el modelo sin reentrenar ni alterar etapas previas.

**Independent Test**: Ejecutar inferencia con un paquete válido y un video de prueba autorizado, y verificar las respuestas y el manifest sin modificar los datasets de entrenamiento.

**Acceptance Scenarios**:

1. **Given** un modelo entrenado compatible y un video externo, **When** se ejecuta inferencia, **Then** se genera la salida de inferencia y un manifest que identifica modelo, entrada, configuración y resultado.
2. **Given** un modelo o video incompatible, **When** se solicita inferencia, **Then** la etapa reporta el error y no modifica los artefactos de entrenamiento.

### Edge Cases

- Dataset vacío, corrupto, sin keypoints suficientes o con versiones desconocidas.
- Ejecución interrumpida mientras se genera o sustituye una salida; el manifest no debe marcarla como completa y la salida anterior debe permanecer intacta.
- Split sin ejemplos de una clase, clases insuficientes para evaluación, o datos derivados del mismo origen en más de un split.
- Transformación que produce coordenadas fuera del rango permitido o gráficos sin puntos visibles.
- Falta de una dependencia opcional o de memoria suficiente para entrenar.
- Dos etapas ejecutadas en paralelo apuntando a la misma carpeta de salida.

## Requirements

### Functional Requirements

- **FR-001**: El sistema MUST exponer cuatro etapas ejecutables manualmente: preprocesamiento/extracción, aumentación/particionado, entrenamiento e inferencia de videos externos. La evaluación de calidad queda dentro del informe de entrenamiento y fuera de la etapa de inferencia.
- **FR-002**: Cada etapa MUST tener un entorno de dependencias instalable y aislado de los otros tres.
- **FR-003**: Cada etapa MUST producir un manifest en su carpeta de salida con identificador de ejecución, etapa, estado, marcas temporales, entradas, salidas, configuración efectiva, versiones de dependencias y hashes SHA-256 obligatorios de todas las entradas y salidas; para directorios o datasets se registra un hash determinista del árbol de archivos y rutas relativas normalizadas.
- **FR-004**: El preprocesamiento MUST escribir en `dataset_out`, usar una única estrategia de extracción configurable y generar la nueva pasada en un directorio temporal hermano; solo tras completarla y validarla MUST sustituir la salida anterior, de modo que un fallo o interrupción preserve la pasada previa y el manifest no la declare completada. El reemplazo MUST limitarse a las salidas configuradas de cada etapa; cualquier ruta no configurada MUST rechazarse sin opción de confirmación.
- **FR-005**: La aumentación MUST consumir `dataset_out`, escribir en `dataset_augmented`, conservar la variante original de todas las muestras y generar las variantes aumentadas habilitadas únicamente para las muestras del split de entrenamiento.
- **FR-006**: La aumentación MUST producir visualizaciones cartesianas mediante pyplot con puntos y segmentos para cada muestra y variante, incluida la original.
- **FR-007**: La aumentación MUST particionar por grupos de origen para impedir fuga entre entrenamiento, validación y prueba, de modo que las variantes aumentadas permanezcan en el split de entrenamiento; ambos el árbol de archivos y el manifest MUST identificar los splits.
- **FR-008**: El entrenamiento MUST consumir `dataset_augmented`, permitir configurar epochs, learning rate y perfil `cpu` o `gpu`, validar plataforma/hardware y perfiles mutuamente excluyentes, registrar el perfil efectivo y las versiones de TensorFlow/Keras/NumPy/CUDA en el manifest y el paquete, producir el modelo y conservar el informe y las gráficas existentes.
- **FR-009**: La inferencia MUST consumir un modelo entrenado compatible mediante un runtime TFLite ligero sin dependencias de entrenamiento y aceptar videos externos, generando resultados sin modificar las salidas de etapas previas.
- **FR-010**: Las etapas MUST validar el manifest y los contratos de la etapa anterior antes de consumir sus artefactos, y rechazar datos incompletos, incompatibles o sin estado completado.
- **FR-011**: Las salidas de cada etapa MUST registrarse en un manifest atómico; fallos e interrupciones no pueden aparecer como ejecuciones completadas.
- **FR-012**: El reemplazo MUST quedar restringido a la carpeta de salida configurada para esa etapa, sin permitir rutas alternativas, y MUST preservar entradas, otras etapas y rutas fuera del proyecto autorizado.
- **FR-013**: La documentación MUST explicar en español cómo crear los cuatro entornos, instalar dependencias con sus archivos de lock, ejecutar cada etapa, reanudar o reemplazar salidas y transferir artefactos entre etapas.
- **FR-014**: El preprocesamiento y la inferencia MUST medir y registrar en su manifest la latencia por unidad, la tasa de procesamiento y las condiciones de evaluación documentadas; la aumentación y el entrenamiento quedan excluidos de estas mediciones de rendimiento.
- **FR-015**: Las etapas MUST impedir ejecuciones concurrentes sobre la misma carpeta de salida configurada mediante un bloqueo exclusivo; una segunda ejecución simultánea MUST rechazarse con un error explícito antes de modificar la salida o el manifest existentes.

### Key Entities

- **Ejecución de etapa**: Identificador, etapa, estado, tiempos, configuración efectiva, dependencias, entradas, salidas, hashes y errores.
- **Muestra**: Identificador, clase, video de origen, hash de origen, frames, keypoints y metadatos.
- **Variante aumentada**: Muestra de origen, nombre de transformación, parámetros efectivos, frames/keypoints derivados y visualización.
- **Partición**: Nombre de split, muestras asignadas y regla de agrupación reproducible.
- **Paquete de modelo**: Pesos/modelo exportado, contrato, configuración, versiones, métricas e informe asociado.

## Success Criteria

### Measurable Outcomes

- **SC-001**: Cada una de las cuatro etapas puede instalarse y ejecutarse desde su propio entorno sin instalar las dependencias exclusivas de las otras etapas.
- **SC-002**: El 100% de las ejecuciones terminadas genera un manifest válido y el 100% de ejecuciones fallidas queda marcado como fallido o incompleto.
- **SC-003**: Una segunda pasada de preprocesamiento no conserva ningún artefacto de la pasada anterior dentro de `dataset_out`.
- **SC-004**: Cada muestra aumentada tiene una visualización para la variante original y para cada variante producida.
- **SC-005**: Ningún grupo de origen aparece en más de uno de los splits de entrenamiento, validación y prueba.
- **SC-006**: Un modelo exportado desde entrenamiento puede cargarse en inferencia y procesar un video externo de prueba sin requerir el entorno de entrenamiento.
- **SC-007**: Una ejecución de entrenamiento registra en informe y manifest los epochs, learning rate, perfil `cpu` o `gpu` efectivo y versiones de TensorFlow/Keras/NumPy/CUDA efectivamente utilizados.
- **SC-008**: Una ejecución completada de preprocesamiento o inferencia sobre un fixture sintético registra en el manifest la latencia media y p95, la tasa de procesamiento (métrica informativa) y las condiciones de evaluación; la latencia p95 no supera en más del 20 % la línea base de latencia p95 medida en las mismas condiciones para el flujo actual.
- **SC-009**: Ante dos ejecuciones simultáneas sobre la misma salida configurada, solo una adquiere el bloqueo y completa su manifest; la segunda falla con error explícito y no modifica la salida ni el manifest de la primera.

## Assumptions

- Se conservan los contratos de dataset 1.0/1.1 y el contrato de paquete del clasificador mientras no exista una migración de esquema aprobada.
- El preprocesamiento mantiene MediaPipe y OpenCV, y reutiliza una estrategia de muestreo ya implementada, configurada como única estrategia activa por pasada.
- La aumentación opera sobre keypoints y metadatos ya extraídos; las visualizaciones se generan desde esos datos y no vuelven a analizar video.
- La inferencia MUST ejecutarse con un runtime TFLite ligero compatible, sin Keras ni dependencias del entorno de entrenamiento, y se validará con el paquete existente.
- El extra `clasificacion` existente se conserva como legado de funcionalidades previas y no forma parte de los cuatro entornos de esta funcionalidad; los perfiles oficiales de entrenamiento son `entrenamiento-cpu` y `entrenamiento-gpu`.
- Las rutas de salida por defecto son `dataset_out`, `dataset_augmented`, el directorio de entrenamiento existente y el directorio de resultados de inferencia existente.
- Las salidas contienen datos derivados de video y permanecen ignoradas por Git.

## Implementation verification note

La conversión TFLite de la etapa de entrenamiento se verificó en Windows con TensorFlow 2.22.1 y Keras 3.16.0 para los modos `puntos` y `regiones`; ambos paquetes se validaron y cargaron con `ai-edge-litert` 2.5.0. El perfil GPU está limitado a Linux con CUDA 13 y no se pudo validar en esta ejecución: WSL devuelve `E_ACCESSDENIED` y Docker no tiene un daemon Linux disponible. La compatibilidad GPU queda pendiente de la validación T032; el resultado CPU no implica compatibilidad GPU.
