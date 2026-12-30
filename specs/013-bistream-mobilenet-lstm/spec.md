# Feature Specification: Modelo bi-stream MobileNetV3 + Keypoints + LSTM para LSEC

**Feature Branch**: `013-bistream-mobilenet-lstm`

**Created**: 2026-12-30

**Status**: Draft

**Input**: User description: "Modifica el modelo de 002-lstm para trabajar con dos entradas separadas. Una debe recibir la secuencia de frames de la seña en resolución 224x224, y la otra debe recibir los conjuntos de keypoints. La entrada de frames debe pasar por una capa de MobileNetV3 preentrenado, y luego por una capa de LSTM para obtener información espaciotemporal hasta crear un vector de características. Por otra parte, la entrada de keypoints debe simplemente compactarse en un vector de características. Ambos vectores de características se combinan y pasan por un conjunto de capas LSTM, batch normalization y dropout antes de llegar a un clasificador softmax."

## Clarifications

### Session 2026-12-30

- Q: ¿Qué variante de MobileNetV3 y política de entrenamiento de sus pesos preentrenados debe usar la rama visual? → A: `MobileNetV3Small` congelado inicialmente, con opción configurable para descongelar las últimas capas (*fine-tuning* parcial).
- Q: ¿Qué campos y normalización espacial debe contener el vector compactado de keypoints por frame? → A: 5 valores por punto (`x, y, z` normalizados respecto al centro anatómico formado por hombros y nariz de `pose` y la escala entre hombros, más `visibilidad` y `máscara binaria de validez`, total `285` valores por frame para 57 puntos), con respaldo si faltan los puntos de referencia.
- Q: ¿Qué esquema de cuantización y tolerancia máxima de discrepancia frente al modelo `.keras` debe exigir la exportación a TFLite para respaldo local móvil? → A: Cuantización `FP16` por defecto, validando discrepancia máxima en probabilidades `<= 0.02` frente a `.keras` y coincidencia en la glosa predicha.
- Q: ¿Debe `002-modelo-lstm` aplicar `forward_fill` y el filtro de confianza `< 0.20` directamente en su propia etapa de preparación de secuencias, o asumir que `dataset_out` ya viene preprocesado con `forward_fill`? → A: Aplicar `forward_fill` (configurable, activado por defecto) y filtrado `< 0.20` dentro de la preparación de `002-modelo-lstm` en entrenamiento, evaluación e inferencia.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Entrenar el clasificador bi-stream reemplazando el modelo actual (Priority: P1)

Como responsable del modelo de reconocimiento de LSEC, quiero entrenar el clasificador de `002-modelo-lstm` con dos entradas separadas —una secuencia visual de frames a `224×224` procesada mediante una rama MobileNetV3 preentrenada seguida de LSTM, y una secuencia de keypoints compactada en un vector de características— combinadas antes de un bloque recurrente LSTM con normalización y dropout hacia softmax, para reemplazar el modelo anterior que colapsaba al nivel del azar y lograr aprendizaje discriminativo real sobre `dataset_out`.

**Why this priority**: Es el núcleo de la funcionalidad; sin reemplazar el clasificador actual por la arquitectura bi-stream y conectarlo al flujo k-fold existente, no es posible salir del colapso de modo registrado en la línea base (`0.44%–0.55%` de precisión).

**Independent Test**: Ejecutar el entrenamiento k-fold sobre un conjunto de prueba sintético con estructura de `dataset_out` (al menos 3 clases y 2–4 videos por clase) y verificar que el modelo recibe exactamente dos entradas alineadas (frames `224×224` y vectores de keypoints), completa el entrenamiento por pliegues sin errores y produce el modelo final, el glosario y el reporte consolidado.

**Acceptance Scenarios**:

1. **Given** un `dataset_out` válido con secuencias de keyframes y archivos de keypoints, **When** se inicia el entrenamiento k-fold, **Then** el sistema construye y entrena únicamente el nuevo modelo bi-stream (reemplazando la arquitectura anterior) alimentando por separado la secuencia de frames a `224×224` y la secuencia de vectores de keypoints.
2. **Given** una secuencia de entrada con `T` frames de la seña, **When** la muestra atraviesa la rama visual, **Then** cada frame a `224×224` pasa por el extractor MobileNetV3 preentrenado y la secuencia resultante pasa por una capa LSTM para obtener características espaciotemporales alineadas por paso temporal.
3. **Given** los conjuntos de keypoints de la misma secuencia (`pose`, `left_hand`, `right_hand`), **When** atraviesan la rama de keypoints, **Then** se compactan en un vector numérico de características por paso temporal y se combinan con el vector de la rama visual antes de pasar por las capas LSTM, normalización por lotes, dropout y clasificación softmax.
4. **Given** una corrida k-fold con aumentación dirigida on-the-fly habilitada, **When** se genera una secuencia sintética en entrenamiento, **Then** las transformaciones geométricas y de ruido se aplican de forma coherente a los frames `224×224` y a los keypoints antes de compactarlos, mientras que la validación recibe datos sin aumentación.

---

### User Story 2 - Manejo consistente de keypoints faltantes o de baja confianza (Priority: P1)

Como responsable de la calidad de los datos de entrada, quiero que la rama de keypoints utilice los mismos grupos anatómicos manejados hasta ahora (`pose`, `left_hand`, `right_hand`) aplicando relleno temporal hacia adelante (*forward-fill*) cuando esté disponible y omitiendo los puntos sin historial previo cuya confianza sea inferior al 20%, para evitar inyectar ruido o coordenadas falsas tanto en entrenamiento como en inferencia.

**Why this priority**: En `dataset_out` existen muestras parciales y frames iniciales sin detección completa de manos; sin una regla determinista para puntos faltantes o de baja confianza, la rama de keypoints introduce ruido que degrada la precisión y genera discrepancias entre entrenamiento e inferencia.

**Independent Test**: Construir secuencias con un grupo anatómico faltante en un frame intermedio, un grupo faltante en el primer frame y keypoints individuales con confianza `< 0.20` y `>= 0.20`, y verificar que los valores compactados reflejan exactamente el relleno hacia adelante cuando existe historial previo y la omisión (contribución nula y marca de invalidez) cuando no existe historial o la confianza está por debajo de `0.20`.

**Acceptance Scenarios**:

1. **Given** una secuencia donde un keypoint o grupo no es detectado en un frame posterior al primero y existe una detección válida previa, **When** se prepara la entrada de keypoints con relleno hacia adelante habilitado, **Then** el punto faltante hereda el último estado válido anterior del mismo punto en la secuencia.
2. **Given** una secuencia donde un keypoint no tiene detección previa (p. ej. en el primer frame) o el relleno hacia adelante está desactivado, y su confianza es inferior a `0.20` (o está fuera de encuadre), **When** se compacta el vector de keypoints, **Then** ese punto se omite (no aporta coordenadas falsas ni ruido al vector).
3. **Given** una secuencia donde todos los keypoints de un grupo tienen confianza `>= 0.20` y están dentro del encuadre, **When** se compacta el vector de keypoints, **Then** todos los puntos del grupo conservan sus valores normalizados de forma determinista y con orden fijo.

---

### User Story 3 - Evaluar, predecir y exportar el modelo para nube y respaldo local móvil (Priority: P2)

Como responsable de despliegue de la aplicación cliente-servidor con respaldo local, quiero evaluar el modelo bi-stream con las métricas OOF existentes, ejecutar predicciones sobre muestras individuales y exportar el modelo entrenado tanto en formato `.keras` (para servidor en la nube) como en formato TFLite (para respaldo local en la aplicación móvil), validando que ambos artefactos produzcan predicciones consistentes con el glosario.

**Why this priority**: El proyecto sigue una arquitectura cliente-servidor con respaldo local; el modelo entrenado solo cumple su propósito operativo si puede desplegarse en la nube (`.keras`) y ejecutarse localmente en móvil (`TFLite`) manteniendo coherencia con `glosario.json`.

**Independent Test**: Tomar el modelo final entrenado sobre el fixture sintético, ejecutar evaluación OOF, predicción de una muestra, validación del glosario y exportación a `.keras` y `.tflite`, comprobando que ambos archivos se generan sin errores, aceptan las dos entradas esperadas y devuelven probabilidades válidas sobre las clases del glosario.

**Acceptance Scenarios**:

1. **Given** una corrida k-fold terminada con el modelo bi-stream, **When** se ejecuta la evaluación OOF, **Then** el sistema genera `metrics.json` (con accuracy, `tp`/`fp`/`fn` por clase, promedios `macro` y `ponderado`, `indeterminados`, `cobertura_predicciones`, `clases_predichas_unicas`, distribución de confianza, BLEU-1..4 y latencias `p50_ms`/`p95_ms`), `confusion_matrix.png`, la suite de 6 gráficos PNG en `graficos/` (`matriz_confusion`, `metricas_por_clase`, `curvas_precision_recall`, `historial_entrenamiento`, `distribucion_confianza`, `curvas_roc`) y `reporte_kfold.json`.
2. **Given** un modelo final entrenado y su `glosario.json`, **When** se solicita predicción sobre una muestra individual, **Then** el sistema prepara las dos entradas (frames `224×224` y keypoints), ejecuta inferencia y devuelve la glosa predicha y el top-3 coherentes con el glosario.
3. **Given** un modelo final entrenado, **When** se ejecuta la exportación para despliegue dual, **Then** se producen un artefacto `.keras` válido para la nube y un artefacto `.tflite` ejecutable localmente con dos entradas y salida softmax compatible con las clases del glosario.

---

### Edge Cases

- **Muestra con menos frames que `max_frames` (p. ej. 10 frames con `max_frames = 15`):** tanto la secuencia visual `224×224` como la secuencia de vectores de keypoints reciben el mismo padding determinista para mantener alineación temporal exacta.
- **Muestra con más frames que `max_frames`:** ambas entradas aplican exactamente los mismos índices de submuestreo determinista.
- **Grupo completo de keypoints ausente en todos los frames (p. ej. una mano nunca detectada en la muestra):** el vector de keypoints mantiene su dimensión fija con valores nulos/omitidos para ese grupo sin fallar, apoyándose en la rama visual y el resto de keypoints válidos.
- **Frames originales con resolución distinta de `224×224` (p. ej. `640×640` en `dataset_out`) o en escala de grises:** se redimensionan de forma determinista a `224×224` y se adaptan al formato de canales esperado por MobileNetV3 sin modificar los archivos en disco.
- **Entorno sin acceso a internet al cargar pesos preentrenados de MobileNetV3 o durante pruebas unitarias:** el sistema permite configurar si se cargan pesos preentrenados o inicialización sin descarga en pruebas aisladas, informando claramente en español si falla la descarga de pesos en entrenamiento real.
- **Límite de memoria de la caché en RAM al subir la resolución a `224×224`:** si el tamaño en caché supera el límite configurado, el sistema respeta la política LRU y advierte en español sin provocar desbordamiento de memoria.
- **Incompatibilidad de operadores al exportar a TFLite:** si una configuración no puede convertirse a TFLite ejecutable, el proceso de exportación falla de forma explícita con un diagnóstico en español en lugar de emitir un artefacto corrupto.

## Requirements *(mandatory)*

### Functional Requirements

**Arquitectura bi-stream y reemplazo del modelo**

- **FR-001**: El sistema MUST reemplazar la arquitectura anterior de entrada única en `002-modelo-lstm` por un modelo de dos entradas separadas: una entrada para la secuencia de frames de la seña y otra entrada para la secuencia de keypoints.
- **FR-002**: La entrada de frames MUST aceptar secuencias temporales de imágenes con resolución `224×224` (configurable con `224×224` como nuevo valor por defecto).
- **FR-003**: La rama visual MUST procesar cada frame de la secuencia a través de un extractor `MobileNetV3Small` preentrenado —congelado inicialmente por defecto y con opción configurable para descongelar las últimas capas (*fine-tuning* parcial)— y pasar la secuencia resultante por una capa LSTM para obtener características espaciotemporales.
- **FR-004**: La rama de keypoints MUST compactar los conjuntos de keypoints (`pose`, `left_hand` y `right_hand`, 57 puntos en orden determinista) en un vector numérico de dimensión fija de `285` valores por paso temporal (`5` valores por punto: coordenadas `x, y, z` normalizadas respecto al centro anatómico de referencia formado por los hombros y la nariz de `pose` y la escala entre hombros, más `visibilidad` y `máscara binaria de validez` en `{0, 1}`), aplicando un respaldo determinista cuando los puntos de referencia no estén disponibles y asignando ceros con máscara `0` a los puntos omitidos.
- **FR-005**: El modelo MUST combinar el vector de características de la rama visual y el vector de características de la rama de keypoints preservando la alineación temporal entre ambas ramas.
- **FR-006**: Las características combinadas MUST atravesar un conjunto de capas LSTM, normalización por lotes (*batch normalization*) y *dropout* antes de llegar a la cabeza clasificadora conservada de `002-modelo-lstm` (`dense_features` de 128 unidades + `dropout` de `0.4` + capa final `softmax` sobre las clases activas del vocabulario).
- **FR-007**: El sistema MUST preservar los sesgos (`use_bias=True`, `float32`) de la capa clasificadora `softmax` conservada para generar y validar `glosario.json` con el mismo contrato actual.

**Preparación de datos, keypoints faltantes y caché**

- **FR-008**: La preparación de la rama de keypoints MUST incluir exactamente los mismos grupos anatómicos manejados actualmente (`pose`: 15 puntos, `left_hand`: 21 puntos, `right_hand`: 21 puntos).
- **FR-009**: La etapa de preparación de secuencias de `002-modelo-lstm` MUST aplicar relleno temporal hacia adelante (*forward-fill*, configurable y activado por defecto) sobre los keypoints faltantes o de baja confianza usando la última detección válida previa de la misma muestra tanto en entrenamiento como en evaluación e inferencia; cuando no exista detección previa (incluyendo el primer frame) o *forward-fill* esté desactivado, MUST omitir todo punto con confianza inferior a `0.20` (20%) o marcado fuera de encuadre para que no aporte valores espurios al vector.
- **FR-010**: La aumentación dirigida on-the-fly durante entrenamiento MUST transformar de manera sincronizada los frames `224×224` y los keypoints antes de compactar ambas entradas, manteniendo excluido el espejado horizontal y dejando la validación sin aumentación.
- **FR-011**: La caché base en memoria MUST almacenar las imágenes redimensionadas a la resolución configurada (`224×224`) y los keypoints base respetando el límite de memoria configurado y la política de desalojo LRU sin escribir datos aumentados en disco.

**Entrenamiento k-fold, evaluación, inferencia y exportación dual**

- **FR-012**: El entrenamiento MUST conservar el flujo de validación cruzada k-fold agrupada por video original sin fuga de datos, la validación única por época, la selección del mejor pliegue por `macro-F1` y la generación de `reporte_kfold.json` y `predicciones_oof.json`.
- **FR-013**: Los comandos de evaluación (`evaluate`), predicción (`predict`) y validación de glosario (`validate-glossary`) MUST operar de forma consistente con el modelo de dos entradas; `evaluate` MUST generar, además de `metrics.json` y `confusion_matrix.png`, las estadísticas extendidas estilo `vision_pipeline` (`tp`/`fp`/`fn` por clase, `macro`, `ponderado`, `indeterminados`, `cobertura_predicciones`, `clases_predichas_unicas`, distribución de confianza y latencias `p50_ms`/`p95_ms`) y los 6 gráficos PNG en `graficos/` (`matriz_confusion.png`, `metricas_por_clase.png`, `curvas_precision_recall.png`, `historial_entrenamiento.png`, `distribucion_confianza.png`, `curvas_roc.png`).
- **FR-014**: El sistema MUST producir y verificar el artefacto del modelo final en formato `.keras` para despliegue en servidor en la nube.
- **FR-015**: El sistema MUST permitir exportar y validar el modelo entrenado en formato TFLite con cuantización `FP16` por defecto para respaldo local en la aplicación móvil, comprobando que el archivo generado es ejecutable sobre las dos entradas esperadas y entrega probabilidades consistentes sobre el mismo número de clases (discrepancia máxima `<= 0.02` frente al artefacto `.keras` y coincidencia en la glosa predicha).
- **FR-016**: La documentación técnica de arquitectura del modelo (`002-modelo-lstm/docs/arquitectura_modelo.md`) MUST actualizarse en español para reflejar la nueva arquitectura bi-stream, sus dos entradas, formas de tensores y flujo de exportación.

### Key Entities *(include if feature involves data)*

- **Secuencia Bi-Stream**: Par sincronizado de entrada para una muestra de seña, compuesto por la secuencia visual de frames `224×224` (`T` pasos), la secuencia de vectores compactados de keypoints (`T` pasos) y la máscara de frames reales.
- **Vector de Keypoints Compactado**: Representación numérica de dimensión fija (`285` valores por frame: `57` puntos LSEC de `pose`, `left_hand` y `right_hand` × `5` valores `[x_norm, y_norm, z_norm, visibilidad, mascara]`) normalizada respecto al centro de referencia (hombros y nariz) y la escala entre hombros, tras aplicar relleno hacia adelante o filtrado por confianza mínima del 20%.
- **Paquete de Despliegue Dual**: Conjunto de artefactos generados al concluir el entrenamiento, compuesto por el modelo en formato `.keras` (nube), el modelo exportado en formato `.tflite` (respaldo local móvil), `glosario.json` y las métricas de validación OOF.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: El modelo bi-stream supera el colapso de modo de la línea base (`0.44%–0.55%` de precisión y `5–6/325` clases predichas), reduciendo consistentemente la pérdida de validación por debajo del umbral de azar uniforme ($\ln(325) \approx 5.7838$) y alcanzando al menos **80% de precisión (`accuracy >= 0.80`)** en evaluación fuera de pliegue (OOF) sobre el conjunto de glosas evaluado.
- **SC-002**: El entrenamiento k-fold completo con resolución `224×224` se ejecuta de extremo a extremo en Google Colab GPU sin agotar la memoria del entorno, manteniendo el pico de RAM y el tiempo por época dentro de límites operativos comparables o mejores que la línea base (`<= 7.3 GB` de RAM y tiempo por época estable tras el calentamiento de caché).
- **SC-003**: El 100% de las muestras válidas procesadas en evaluación e inferencia generan predicciones consistentes tanto con el artefacto `.keras` (nube) como con el artefacto `.tflite` cuantizado en `FP16` (respaldo local), con discrepancia máxima `<= 0.02` en las probabilidades de salida y coincidencia en la glosa predicha.
- **SC-004**: El 100% de las pruebas automatizadas (nuevas pruebas de arquitectura bi-stream, manejo de keypoints faltantes `< 20%`, exportación dual y pruebas de regresión de k-fold, aumentación y glosario) pasan sin errores.

## Assumptions

- **Adaptación de canales de imagen:** como los keyframes de `dataset_out` están en escala de grises, se replican a 3 canales al alimentar `MobileNetV3Small` preentrenado, mientras que la caché en RAM mantiene 1 canal `uint8` para conservar el presupuesto de memoria (~685 MB para 910 videos a `224×224`).
- **Alineación temporal en la fusión:** la rama visual produce una secuencia temporal de características (preservando los `T` pasos mediante la primera LSTM) para concatenarse paso a paso con la secuencia compactada de keypoints antes de ingresar al bloque final de capas LSTM + BatchNormalization + Dropout + Softmax.
- **Umbral de confianza de keypoints (`0.20`):** se evalúa sobre la confianza efectiva del keypoint (`min(visibility, presence)` cuando existe `presence`, o `visibility` en caso contrario), en consistencia con `forward_fill.py`.
- **Relación con la limitación de datos:** el objetivo de `accuracy >= 0.80` sobre 325 clases con ~2–3 videos originales por clase se validará tempranamente en una corrida de 1 pliegue en Colab GPU para verificar convergencia y detectar a tiempo cualquier techo impuesto por el tamaño del dataset.
- **Alcance de despliegue:** esta funcionalidad cubre el modelo y su exportación verificada a `.keras` y `.tflite`; la integración en el código de la app móvil `android/` y del servicio en la nube queda fuera de este alcance.
