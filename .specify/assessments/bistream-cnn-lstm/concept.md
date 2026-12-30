# Concepto: Reemplazo de `002-modelo-lstm` por arquitectura bi-stream (visual + keypoints)

- **Slug**: bistream-cnn-lstm
- **Created**: 2026-12-30
- **Recommended option**: Opción B — Bi-stream con extractor visual 2D preentrenado ligero + keypoints normalizados → secuencia temporal (`LSTM`)

## Options

### Opción A — Bi-stream `3D CNN + Keypoints` → `LSTM` (propuesta original)
- **Sketch**: Reemplazar la arquitectura actual `ConvLSTM2D` de 4 canales por un modelo de dos entradas separadas: la secuencia de frames atraviesa dos bloques consecutivos de convolución 3D (`3D CNN`) con *max pooling* para capturar rasgos espaciotemporales, mientras los keypoints (`pose`, `left_hand`, `right_hand`, con `forward_fill` u omisión si confianza `< 20%`) se compactan directamente en un vector de características. Ambas representaciones se combinan y alimentan un bloque `LSTM` con normalización y *dropout* antes del clasificador `softmax`.
- **Appetite**: `small` (días) para implementar y correr la primera validación k-fold sobre `dataset_out`.
- **Trade-offs**:
  - *Gana*: elimina `ConvLSTM2D` (y su fricción en CPU Windows/TFLite), deja de proyectar keypoints a *heatmaps* escasos de `128×128`, y mantiene una estructura directa y fácil de entender.
  - *Sacrifica / riesgos*: entrenar una `3D CNN` **desde cero** con solo **910 videos para 325 clases** (~2–3 muestras por glosa) tiene alto riesgo de sobreajuste o estancamiento; las activaciones 5D de `Conv3D` elevan el consumo de RAM; `Conv3D` tiene menor aceleración móvil y mayor sensibilidad a cuantización INT8 en TFLite; además, si el *max pooling* 3D colapsa o reduce demasiado la dimensión temporal antes de fusionar con keypoints, se pierde la alineación paso a paso que necesita la `LSTM`.
- **Rabbit holes**: iterar indefinidamente sobre tamaños de kernel/pooling 3D para alinear tiempos entre ramas, lidiar con operadores/cuantización de `Conv3D` en TFLite, o descubrir tarde que la rama 3D sin preentrenamiento no generaliza con 2–3 videos por clase.

### Opción B — Bi-stream con extractor visual 2D preentrenado ligero + keypoints normalizados → secuencia temporal (`LSTM`)
- **Sketch**: Reemplazar el modelo actual manteniendo el enfoque de dos entradas separadas (secuencia de frames + secuencia de keypoints), pero utilizando en la rama visual un extractor convolucional 2D compacto **preentrenado** aplicado por frame en lugar de una `3D CNN` desde cero, y en la rama de keypoints una representación numérica compacta y normalizada respecto al cuerpo (aplicando `forward_fill` y descartando puntos `< 20%` sin historial). Ambas representaciones conservan la alineación temporal frame a frame, se combinan y pasan por un bloque temporal (`LSTM` con normalización adecuada para lotes pequeños y *dropout*) hacia `softmax`.
- **Appetite**: `medium` (1–2 semanas) considerando adaptación del flujo de dos entradas en `002-modelo-lstm`, validación en Colab GPU con k-fold y verificación de exportación dual (`.keras` + TFLite).
- **Trade-offs**:
  - *Gana*: ataca directamente la restricción principal (escasez de datos) al aprovechar representaciones visuales preentrenadas en vez de aprender filtros espaciotemporales desde cero; conserva la alineación temporal natural paso a paso para la `LSTM`; elimina el cuello de botella espacial de 32 dimensiones del modelo actual; y usa operadores 2D + `LSTM` estándar que son el camino más maduro, ligero y acelerado para **exportación dual a `.keras` (nube) y TFLite (respaldo local móvil)**.
  - *Sacrifica / riesgos*: depende de gestionar bien el congelamiento/ajuste fino del extractor visual para no agotar la RAM de Colab GPU con secuencias de 15 frames ni sobreajustar; requiere verificar el tamaño final del paquete TFLite en dispositivo móvil; y aun con *transfer learning*, lograr `accuracy >= 0.80` sobre 325 clases con 2–3 videos/clase sigue siendo un desafío alto que requiere validación temprana.
- **Rabbit holes**: probar decenas de backbones preentrenados sin criterio de parada; descongelar toda la red visual demasiado pronto disparando el uso de RAM o memorizando los videos de entrenamiento.

### Opción C — Modelo compacto solo de keypoints normalizados → secuencia temporal (`LSTM`) *(opción mínima)*
- **Sketch**: Reemplazar el modelo actual por un clasificador que prescinde de los frames de imagen y consume únicamente la secuencia temporal de keypoints normalizados (`pose`, `left_hand`, `right_hand`, con `forward_fill` u omisión `< 20%`), procesada por un bloque temporal ligero (`LSTM` con normalización y *dropout*) hacia `softmax`.
- **Appetite**: `small` (días).
- **Trade-offs**:
  - *Gana*: entrenamiento órdenes de magnitud más rápido y con una fracción de la RAM actual; casi inmune a cambios de fondo/iluminación; exportación a `.keras` y TFLite trivial y muy liviana para móvil; menor cantidad de parámetros frente al volumen de datos disponible.
  - *Sacrifica / riesgos*: abandona la señal visual de los frames, perdiendo detalle de configuraciones finas de manos u oclusiones donde MediaPipe falla (muestras `partial` o manos no detectadas en el primer frame), lo que puede poner un techo a la precisión alcanzable.
- **Rabbit holes**: derivar en ingeniería extensa de grafos o características geométricas avanzadas (p. ej. ST-GCN) si la señal de MediaPipe por sí sola no basta para separar señas visualmente cercanas.

## Recommendation

Se recomienda la **Opción B (Bi-stream con extractor visual 2D preentrenado ligero + keypoints normalizados → `LSTM`)**, porque responde mejor a las dos prioridades y restricciones confirmadas en `problem.md`:

1. **Prioridad 1 — Precisión (`accuracy >= 0.80`) bajo limitación fija de datos (`910` videos / `325` clases):** frente a una `3D CNN` entrenada desde cero (Opción A), el *transfer learning* en la rama visual evita que la red memorice o colapse con 2–3 videos por clase, mientras que la rama de keypoints conserva la geometría exacta que hoy se diluía en *heatmaps* escasos (y cubre mejor las fallas de MediaPipe que la Opción C).
2. **Prioridad 2 — Eficiencia de entrenamiento y despliegue dual (`.keras` + TFLite):** las convoluciones 2D ligeras combinadas con `LSTM` tienen soporte nativo, menor pico de activaciones que `Conv3D` y mejor compatibilidad con cuantización y aceleración en Android/TFLite, cumpliendo el esquema cliente-servidor con respaldo local.
3. **Alineación con el diseño temporal:** evita el problema de desalineación temporal entre `MaxPooling3D` y keypoints antes de la `LSTM`, y permite diagnosticar por separado cuánto aporta la rama de keypoints frente a la rama visual.

## Out of Scope (for the recommended option)

- Conservar la arquitectura `ConvLSTM2D` actual en paralelo (se reemplaza por completo).
- Modificar `vision_pipeline`, regenerar `dataset_out` o recolectar nuevos videos.
- Cambiar el esquema de validación cruzada k-fold agrupada por video original ni la política sin fuga de `012-optimizacion-lstm-kfold`.
- Implementar la integración de red o inferencia dentro del código Android (`android/`) o del servidor en la nube (el alcance cubre el modelo, su entrenamiento/evaluación y la verificación de exportación a `.keras` y TFLite).
- Realizar búsquedas exhaustivas de múltiples familias de backbones si la validación inicial en 1 pliegue confirma convergencia o revela un techo puramente de datos.

## Assumptions to Validate

- **Viabilidad del objetivo `accuracy >= 0.80` con 325 clases y ~2–3 videos originales por clase:** la recomendación parte de que el colapso actual (`0.44%–0.55%`) se debe en gran medida a defectos arquitectónicos/de entrenamiento (`ConvLSTM2D` + *heatmaps* escasos + cuello de botella de 32 dims + `BN` con `batch_size = 4`) y no exclusivamente a insuficiencia de datos; esto debe validarse pronto con una corrida de 1 pliegue en Colab GPU.
- **Presupuesto de RAM y tiempo con backbone 2D sobre `T = 15` frames:** se asume que con un extractor 2D ligero (inicialmente congelado o parcialmente descongelado) y `mixed_float16`, el entrenamiento cabe holgadamente por debajo del pico actual (`~7.2 GB` RAM y `~157 s/época`).
- **Aporte real de la rama visual sobre solo keypoints:** se asume que combinar frames + keypoints supera de forma medible a usar solo keypoints (Opción C) y justifica el costo extra en tamaño de `.tflite` y tiempo de inferencia móvil.
- **Disponibilidad de `forward_fill` y filtrado `< 20%` sobre `dataset_out`:** se asume que el manejo de keypoints faltantes (`forward_fill` en lectura/preparación o en datos preprocesados, y omisión de puntos `< 0.20` sin historial) puede aplicarse consistentemente tanto en entrenamiento como en inferencia (`.keras` y TFLite).
- **Estabilidad de normalización con lotes pequeños (`batch_size = 4`):** se asume que evitar estadísticas ruidosas de lote pequeño (p. ej., con normalización insensible al tamaño de lote o mayor tamaño de lote efectivo) es necesario para que el bloque `LSTM` converja sin colapso.
