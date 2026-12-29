# Investigación técnica: Optimización del modelo LSTM con k-folds y aumentación dirigida on-the-fly

**Feature**: `012-optimizacion-lstm-kfold` | **Fecha**: 2026-12-29

Este documento resuelve las decisiones técnicas de diseño antes de pasar a contratos e implementación. Todos los requisitos funcionales y aclaraciones quedaron cerrados en [spec.md](spec.md).

---

## 1. Particionado k-fold agrupado con clases de 2 videos

- **Decision**: Filtrar primero las clases con menos de 2 videos originales (`source_sample_id`) registrándolas en la lista de excluidas; luego construir los `k` pliegues (`k ∈ {3, 4}`) con `StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)` agrupando por `source_sample_id`, seguido de una validación/reparación determinista que garantice que ninguna clase con exactamente 2 videos tenga ambos videos en el mismo pliegue de validación.
- **Rationale**: En el `dataset_out` de referencia (910 videos, 325 clases), 170 clases tienen exactamente 2 videos originales. `StratifiedGroupKFold` (ya disponible vía `scikit-learn`) evita fuga entre variantes del mismo video y balancea clases entre pliegues, pero cuando `n_videos < k` conviene verificar explícitamente que los 2 videos de una clase caigan en pliegues distintos para garantizar que cada video se valide en un pliegue mientras el otro permanece en entrenamiento.
- **Alternatives considered**:
  - `GroupKFold` sin estratificación: descartado porque no distribuye equitativamente las 325 clases y puede dejar clases enteras fuera de entrenamiento en algún pliegue.
  - Aumentar antes de particionar para alcanzar `k` muestras por clase: descartado por fuga de datos directa entre entrenamiento y validación.

---

## 2. Consumo directo de `dataset_out`

- **Decision**: Cambiar el `dataset_root` por defecto de `DatasetConfig` y `configs/train.json` a `../dataset_out` y ampliar `discover_samples()` para leer `index.csv` cuando esté presente en `dataset_root` (con respaldo al escaneo actual de carpetas `<subset>/<clase>/<sample>/<variante>`). Aceptar muestras con `status` `"ok"` y `"partial"`; omitir solo `"failed"`, sin etiqueta o sin frames.
- **Rationale**: `dataset_out` generado por `vision_pipeline` (localmente o en Google Colab) incluye `index.csv` con las rutas exactas a `keypoints.json` y `metadata.json`, y 805 de sus 910 muestras tienen `status = "partial"` con 15 frames válidos. Usar `index.csv` acelera el descubrimiento y evita depender de `dataset_augmented/`.
- **Alternatives considered**:
  - Mantener solo el escaneo recursivo de carpetas: funciona, pero `index.csv` ya consolida inventario y errores de la etapa previa y facilita la trazabilidad con `vision_pipeline`.

---

## 3. Aumentación dirigida on-the-fly sincronizada (imagen + keypoints)

- **Decision**: Implementar un módulo dedicado `modelo_lstm/aumentacion.py` (en español) con un pool cerrado de 5 transformaciones:
  1. `rotacion_ligera`: ángulo uniforme en `[-14°, +14°]` (configurable en `(0, 15)`), rotando alrededor del punto medio entre `left_shoulder` y `right_shoulder` (o `(0.5, 0.5)` si faltan).
  2. `traslacion`: desplazamiento `(dx, dy)` en píxeles dentro de `[-15, +15]` (configurable en `(0, 15]`), aplicado proporcionalmente a la imagen y a las coordenadas normalizadas `(x, y)`.
  3. `escala`: factor uniforme en `[0.85, 1.15]` (configurable dentro de `[0.85, 1.15]`), centrado en los hombros o `(0.5, 0.5)`.
  4. `ruido_gaussiano`: ruido aditivo en el canal de imagen en `[0, 1]` con $\sigma_{\text{img}} \le 0.05$ y perturbación aditiva en coordenadas `(x, y)` de keypoints visibles con $\sigma_{\text{kp}} \le 0.01$ (antes de rasterizar heatmaps).
  5. `cambio_contraste`: ajuste lineal `0.5 + alpha * (img - 0.5)` con `alpha ∈ [0.8, 1.2]` constante en todos los frames de la secuencia, recortado a `[0, 1]`.
  - `espejado_horizontal` queda explícitamente prohibido y su mención en configuración dispara un error de validación en español.
  - Todas las transformaciones geométricas se aplican con **la misma matriz afín** a la imagen (`cv2.warpAffine`, `borderMode=cv2.BORDER_REPLICATE`) y a los `(x, y)` de todos los keypoints **antes** de `landmark_heatmaps()`, y con los **mismos parámetros en todos los frames** de la secuencia.
  - Para cada clase del conjunto de entrenamiento de un pliegue con $n_c < \text{objetivo\_por\_clase}$ (default `4`), se generan exactamente $\text{objetivo\_por\_clase} - n_c$ secuencias sintéticas por época, sorteando de `1` a `max_transformaciones` (default `2`) transformaciones distintas del pool mediante una sub-semilla determinista derivada de `(seed, pliegue, epoca, sample_id, indice_replica)`.
- **Rationale**: En `vision_pipeline/etapas/aumentacion.py`, las transformaciones geométricas offline solo modificaban los keypoints y copiaban los JPG intactos, provocando desalineación entre imagen y heatmaps. Aplicar la transformación sincronizada on-the-fly corrige ese problema, no escribe archivos en disco y aporta variedad nueva cada época.
- **Alternatives considered**:
  - Transformar los 4 canales ya concatenados (`imagen + 3 heatmaps`) con `warpAffine`: descartado porque la interpolación bilineal difumina adicionalmente los heatmaps y no permite aplicar ruido gaussiano directo en coordenadas `(x, y)` ni marcar puntos `out_of_frame`.
  - Precomputar y guardar en caché las secuencias aumentadas fijas por pliegue: descartado en aclaración Q1 (se cachean solo los datos base y se regeneran transformaciones por época).

---

## 4. Caché en RAM de datos base y eliminación del buffer gigante de `shuffle`

- **Decision**: Implementar `modelo_lstm/cache.py` para mantener en memoria las imágenes base ya redimensionadas en escala de grises **`uint8`** (`(num_frames, H, W)`) junto con los keypoints ya parseados de los frames seleccionados.
  - Estimación de memoria en el dataset de referencia (910 videos, 15 frames, `128×128`): `910 × 15 × 128 × 128 × 1 byte ≈ 224 MB` para imágenes + ~15–25 MB para keypoints ≈ **~250 MB** (frente a ~3.6 GB que consumía el buffer de `shuffle` en `float32` de 4 canales).
  - Si el tamaño estimado supera `limite_memoria_cache_mb` (default `1024` MB), se emite advertencia en español y la caché opera con desalojo LRU acotado al límite en bytes.
  - El barajado de entrenamiento se realiza en Python sobre la lista de ítems del plan de época (`(sample_id, indice_replica)`) con semilla determinista por `(seed, pliegue, epoca)`, eliminando `dataset.shuffle(buffer_size=len(samples))` de `tf.data`.
- **Rationale**: Ataca directamente SC-004 y SC-005 (Google Colab T4 / 12.7 GB RAM): elimina el I/O de disco después de la primera lectura y evita retener miles de tensores `float32` simultáneos en RAM.
- **Alternatives considered**:
  - `tf.data.Dataset.cache()` sobre tensores `float32 (15, 128, 128, 4)`: descartado para entrenamiento porque impediría variar la aumentación entre épocas y ocuparía ~3.6 GB en RAM; sí es viable para el tensor de validación de un pliegue (~1/k del dataset), aunque reconstruir heatmaps desde la caché `uint8` ya es muy rápido y uniforme.

---

## 5. Eliminación de la doble validación por época

- **Decision**: Sustituir el doble recorrido actual (`model.fit(validation_data=val_dataset)` + `BestMacroF1` recorriendo de nuevo `val_dataset` con `model.predict()`) por un único callback `ValidacionUnicaPorEpoca` registrado **antes** de `EarlyStopping` y `ReduceLROnPlateau`, ejecutando `model.fit(train_dataset, ...)` sin `validation_data`:
  - Al final de cada época, recorre el conjunto de validación **una sola vez** por lotes usando `model(features, training=False)` (evitando el overhead de retrazado de `model.predict()`).
  - Calcula en ese único recorrido `val_loss` (`SparseCategoricalCrossentropy`), `val_accuracy` y `val_macro_f1` (promediado únicamente sobre las clases presentes en el conjunto de validación del pliegue, cumpliendo FR-025).
  - Inyecta `logs["val_loss"]`, `logs["val_accuracy"]` y `logs["val_macro_f1"]` para que `EarlyStopping(monitor="val_loss")`, `ReduceLROnPlateau(monitor="val_loss")` y el registro en `history.csv` funcionen sin cambios.
  - Cuando `val_macro_f1` mejora el mejor valor del pliegue, guarda `best_model.keras`, actualiza `glosario.json` y conserva las probabilidades de validación del mejor checkpoint del pliegue para conformar las predicciones fuera de pliegue (OOF).
- **Rationale**: Reduce a la mitad el costo de validación por época, garantiza coherencia exacta entre `val_loss`, `val_macro_f1`, checkpoint guardado y predicciones OOF, y evita una inferencia adicional al terminar cada pliegue.
- **Alternatives considered**:
  - Sobrescribir `Model.test_step` en una subclase de `tf.keras.Model`: descartado porque requiere serialización custom al cargar `.keras` con `keras.models.load_model()` en `evaluate`/`predict`/`validate-glossary`.

---

## 6. Predicciones fuera de pliegue (OOF), modelo final y `evaluate`

- **Decision**:
  - Cada pliegue `i` guarda sus artefactos en `run_dir/pliegue_<i>/` y entrega las probabilidades OOF de su mejor checkpoint sobre los videos de validación de ese pliegue.
  - Al terminar los `k` pliegues, `train()` consolida `predicciones_oof.json` (una entrada por cada muestra elegible), calcula `reporte_kfold.json` (métricas por pliegue, media, desviación estándar, métricas OOF, clases excluidas y resumen de aumentación), y publica en `run_dir/best_model.keras` y `run_dir/glosario.json` el modelo y glosario del pliegue con mayor `val_macro_f1` (desempate determinista: menor índice de pliegue).
  - `evaluate` detecta si `run_dir` contiene `predicciones_oof.json`; si existe (y el split pedido es `"oof"` o por defecto en corrida k-fold), calcula clasificación completa, BLEU (por muestra, por contexto y de corpus) y `confusion_matrix.png` directamente desde las predicciones OOF; si es una corrida antigua con `split.json`, mantiene el comportamiento previo.
  - `build_model()` recibe `learning_rate: float = 1e-3` y lo pasa a `Adam(learning_rate=learning_rate)` (FR-028).
- **Rationale**: Preserva compatibilidad total con `predict`, `validate-glossary` y los contratos de `005-modelo-lstm`, al tiempo que soporta la evaluación OOF acordada en Q2 y Q3.
- **Alternatives considered**:
  - Re-ejecutar inferencia de los `k` modelos en `evaluate`: posible, pero guardar las probabilidades del mejor checkpoint de cada pliegue en `predicciones_oof.json` hace `evaluate` casi instantáneo y reproducible sin cargar `k` modelos en RAM.
