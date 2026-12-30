# Investigación Técnica (Phase 0): Modelo Bi-Stream MobileNetV3 + Keypoints + LSTM

**Feature**: `013-bistream-mobilenet-lstm` | **Date**: 2026-12-30 | **Plan**: [plan.md](plan.md)

## 1. Estrategia de rama visual (`MobileNetV3Small` preentrenado en ImageNet + `LSTM`)

- **Decision**: Usar `tf.keras.applications.MobileNetV3Small(input_shape=(H, W, 3), include_top=False, weights="imagenet", pooling="avg", include_preprocessing=False)` precedido por `layers.Rescaling(2.0, offset=-1.0)` sobre frames `float32` en `[0.0, 1.0]` (replicados de 1 canal gris a 3 canales dentro del modelo o en el generador) y envuelto en `layers.TimeDistributed(...)`, seguido de `layers.LSTM(128, return_sequences=True, dropout=0.2, name="visual_lstm")`. El parámetro `backbone_weights` acepta `"imagenet"` (por defecto en entrenamiento real) o `None` (pruebas unitarias/offline), y `backbone_trainable_layers` (`0` por defecto = congelado; `> 0` descongela las últimas `N` capas no-BatchNorm para *fine-tuning* parcial).
- **Rationale**:
  - `MobileNetV3Small` recibe imágenes `224×224×3` con preprocesamiento estándar en `[-1, 1]` (equivalente a `mobilenet_v3.preprocess_input` cuando `include_preprocessing=False`), manteniendo el contrato de entrada externa en `[0.0, 1.0]` y evitando inconsistencias al exportar a TFLite.
  - Envolverlo en `TimeDistributed` con `pooling="avg"` entrega un tensor `(B, T, 576)` que pasa por `visual_lstm(return_sequences=True)` produciendo `(B, T, 128)`, preservando la dimensión temporal `T` para concatenarse paso a paso con la rama de keypoints.
  - Mantener las capas `BatchNormalization` del backbone congeladas durante *fine-tuning* parcial evita desestabilizar las medias móviles de ImageNet con `batch_size = 4`.
- **Alternatives considered**:
  - `MobileNetV3Large`: descartado como valor por defecto por mayor costo en VRAM con `T = 15` y mayor latencia en respaldo local móvil TFLite.
  - `include_preprocessing=True` con entrada `[0, 255]`: descartado porque rompe la normalización uniforme `[0.0, 1.0]` del preprocesamiento actual y puede insertar capas de preprocesamiento menos limpias en TFLite.
  - Colapsar `visual_lstm` con `return_sequences=False`: descartado porque impediría fusionar paso a paso con la secuencia de keypoints antes del bloque `LSTM` posterior.

## 2. Compactación y normalización de la rama de keypoints (`57 × 5 = 285`)

- **Decision**: Construir un vector determinista de `285` valores `float32` por frame (`57` puntos en orden fijo: `15` de `pose`, `21` de `left_hand`, `21` de `right_hand` × `5` valores `[x_norm, y_norm, z_norm, visibilidad, mascara]`). Antes de vectorizar:
  1. Aplicar `forward_fill` temporal (configurable, `true` por defecto) sobre puntos faltantes o con confianza efectiva `< 0.20` (`min(visibility, presence)` si existe `presence`, o `visibility` si no) o `out_of_frame=True`, heredando la última detección válida previa en la misma muestra.
  2. Omitir todo punto sin historial previo que siga con confianza efectiva `< 0.20` o `out_of_frame=True`, asignando `[0.0, 0.0, 0.0, 0.0, 0.0]` (`mascara = 0.0`).
  3. Calcular el **centro anatómico** `(cx, cy, cz)` como el promedio de los puntos válidos presentes entre `{left_shoulder, right_shoulder, nose}` de `pose`, y la **escala** `s` como la distancia euclidiana 2D entre `left_shoulder` y `right_shoulder` (si ambos son válidos y `s > 1e-4`; respaldo: `s = 1.0` y centro `(0.5, 0.5, 0.0)` si faltan los puntos de referencia). Normalizar cada punto válido como `(x - cx) / s`, `(y - cy) / s`, `(z - cz) / s` (recortado a `[-5.0, 5.0]` para estabilidad numérica) junto con `visibilidad` en `[0, 1]` y `mascara = 1.0`.
  4. En el modelo, proyectar opcionalmente o compactar mediante `TimeDistributed(Dense(128, activation="relu"))` + `LayerNormalization` (o concatenar directamente con la salida `(B, T, 128)` de la rama visual) manteniendo alineación temporal `(B, T, D_fusion)`.
- **Rationale**:
  - Incluir `nose` junto a los hombros estabiliza el centro vertical/horizontal cuando uno de los hombros tiene ruido o baja visibilidad.
  - La máscara explícita `{0.0, 1.0}` evita que el modelo confunda un punto omitido (`0.0`) con un punto válido en el origen anatómico.
  - Aplicar `forward_fill` + umbral `0.20` dentro de `002-modelo-lstm` garantiza paridad total entre entrenamiento, evaluación e inferencia sobre el `dataset_out` actual sin regenerarlo.
- **Alternatives considered**:
  - Coordenadas `[0, 1]` sin normalización anatómica: descartado por sensibilidad a distancia y encuadre del señante.
  - Solo 3 coordenadas `(x, y, z)` sin máscara: descartado porque imposibilita distinguir puntos ausentes de puntos en el centro.

## 3. Fusión temporal, bloque LSTM y conservación del clasificador final

- **Decision**:
  - Fusión por paso temporal: `layers.Concatenate(axis=-1, name="fusion_bistream")([rama_visual, rama_keypoints])` → `(B, T, 256)`.
  - Bloque recurrente posterior:
    1. `layers.LSTM(128, return_sequences=True, name="fusion_lstm_1")` → `layers.BatchNormalization(name="fusion_bn_1")` → `layers.Dropout(0.3, name="fusion_drop_1")`
    2. `layers.LSTM(128, return_sequences=False, name="fusion_lstm_2")` → `layers.BatchNormalization(name="fusion_bn_2")` → `layers.Dropout(0.3, name="fusion_drop_2")`
  - **Cabeza clasificadora conservada de `002-modelo-lstm`:**
    - `layers.Dense(128, activation="relu", name="dense_features")`
    - `layers.Dropout(0.4, name="dropout")`
    - `layers.Dense(n_classes, activation="softmax", use_bias=True, dtype="float32", name="softmax")`
- **Rationale**:
  - Cumple fielmente la arquitectura solicitada (fusión → conjunto de capas LSTM, `BatchNormalization` y `Dropout` → clasificador final conservado).
  - Conserva intacta la capa final `softmax` con `use_bias=True, dtype="float32"` y `dense_features`, garantizando compatibilidad 100% con `glossary.py` (`extract_biases`, `validate_against_classes`) y eliminando el antiguo cuello de botella de 32 canales de `GAP`.
  - Se mantiene `batch_size = 4` por defecto en `configs/train.json` para preservar el presupuesto de VRAM en Colab GPU con `15 × 224 × 224`, usando `unroll=True` en la exportación TFLite cuando se requiera compatibilidad sin *Flex ops*.
- **Alternatives considered**:
  - Reemplazar toda la cabeza por `Dense(n_classes)` directa sin `dense_features`: descartado porque el usuario pidió explícitamente conservar parte de la capa final del clasificador actual.

## 4. Exportación dual (`.keras` nube + `.tflite` `FP16` móvil)

- **Decision**: Implementar un módulo dedicado `002-modelo-lstm/src/modelo_lstm/export.py` (y subcomando CLI `export-tflite` + ejecución opcional al finalizar `train`) que:
  1. Guarda `best_model.keras` como artefacto estándar para servidor en la nube.
  2. Construye una copia/función concreta de inferencia con `unroll=True` en las capas `LSTM` (secuencias fijas de `T = 15`) para convertir con `tf.lite.TFLiteConverter` usando operadores nativos (`TFLITE_BUILTINS`) y cuantización `FP16` (`optimizations=[Optimize.DEFAULT]`, `supported_types=[tf.float16]`), recurriendo a `SELECT_TF_OPS` solo como último recurso explícitamente reportado si el entorno lo exige.
  3. Valida el archivo `.tflite` ejecutando inferencia sobre muestras de prueba con `tf.lite.Interpreter`, verificando las dos entradas (`frames`, `keypoints`), la forma de salida `(1, n_classes)`, coincidencia de clase predicha y discrepancia máxima de probabilidades `<= 0.02` frente a `.keras`, además de medir latencias (`p50_ms`, `p95_ms`, `media_ms`).
- **Rationale**:
  - Desenrollar (`unroll=True`) las capas `LSTM` para secuencias cortas y fijas (`T = 15`) permite exportar a TFLite **sin necesidad de Flex delegates**, reduciendo drásticamente el tamaño del binario en Android y maximizando compatibilidad móvil.
  - La cuantización `FP16` reduce el archivo `.tflite` a ~50 % manteniendo la discrepancia `<= 0.02` acordada en `SC-003`.
- **Alternatives considered**:
  - Exportar con `SELECT_TF_OPS` por defecto: descartado porque obliga a empaquetar TensorFlow Flex (~30+ MB) en la app Android.

## 5. Estadísticas y gráficos de evaluación inspirados en `vision_pipeline`

- **Decision**: Ampliar `002-modelo-lstm/src/modelo_lstm/evaluate.py` y añadir un módulo `estadisticas.py` (o `graficos.py`) para generar, además de `metrics.json` y `confusion_matrix.png`, el conjunto completo de estadísticas y gráficos que maneja `vision_pipeline`:
  - **En `metrics.json` (secciones extendidas, manteniendo retrocompatibilidad con claves actuales):**
    - Conteos `tp`, `fp`, `fn` por clase además de `precision`, `recall`, `f1`, `support`.
    - Resúmenes `macro` y `ponderado` (`precision`, `recall`, `f1`), `indeterminados` (bajo umbral configurable, p. ej. `0.0` por defecto o configurable), `cobertura_predicciones`, cantidad de `clases_predichas_unicas` y distribución de confianza (`min`, `mediana`, `p95`, `max`).
    - Métricas de rendimiento/latencia de inferencia (`p50_ms`, `p95_ms`, `min_ms`, `max_ms`, `media_ms`, `tasa_menor_1s`) para `.keras` y `.tflite` (cumpliendo el Principio IV de la Constitución).
  - **Gráficos PNG en `<run_dir>/graficos/` (misma convención que `vision_pipeline/flujos/graficos.py`):**
    1. `matriz_confusion.png` (además de mantener `confusion_matrix.png` en la raíz del run por compatibilidad)
    2. `metricas_por_clase.png` (con recorte/ordenamiento legible si hay > 40 clases: p. ej. top-20 y bottom-20 por F1 o vista agregada)
    3. `curvas_precision_recall.png` (curvas PR por clase cuando `N <= 15`, y curvas micro/macro promedio + resumen cuando `N > 15` para evitar saturación con 325 clases)
    4. `historial_entrenamiento.png` (curvas de `loss`, `val_loss`, `accuracy`, `val_macro_f1` desde `history.csv` del mejor pliegue y/o media entre pliegues)
    5. `distribucion_confianza.png` (histograma de probabilidades máximas OOF, ideal para detectar colapso de modo)
    6. `curvas_roc.png` (curvas ROC OvR por clase si `N <= 15`, o micro/macro promedio si `N > 15`)
- **Rationale**:
  - Cubre el pedido explícito del usuario de replicar las estadísticas de `vision_pipeline`, mantiene compatibilidad con herramientas que ya leen `metrics.json` y `confusion_matrix.png`, y adapta los gráficos para que sean legibles tanto en fixtures de 3 clases como en el dataset completo de 325 clases.
- **Alternatives considered**:
  - Importar directamente `vision_pipeline.flujos.graficos` desde `002-modelo-lstm`: descartado porque `002-modelo-lstm` debe mantenerse ejecutable de forma independiente de `vision_pipeline` (especialmente en Google Colab) y porque `vision_pipeline/flujos/graficos.py` dibuja una curva por cada clase sin agrupar (ilegible con 325 clases).
