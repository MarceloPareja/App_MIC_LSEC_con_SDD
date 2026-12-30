# Investigación de Idea: Arquitectura bi-stream 3D CNN + LSTM para `002-modelo-lstm`

- **Slug**: bistream-cnn-lstm
- **Created**: 2026-12-30
- **Evidence confidence (overall)**: high

## Users & Demand

- La solicitud proviene directamente del desarrollador/responsable del modelo durante el trabajo sobre `012-optimizacion-lstm-kfold`, motivada por la necesidad de explorar una arquitectura de dos entradas separadas (secuencia de frames + conjuntos de keypoints) en `002-modelo-lstm` — [source: `.specify/assessments/bistream-cnn-lstm/intake.md`] (confidence: high).
- **Señal empírica fuerte desde los artefactos de entrenamiento (`run1`, `run2_tanh_float16`, `run3_ampliar_margen_earlystopping`):** la arquitectura actual `ConvLSTM2D` de 4 canales presenta **efectividad predictiva nula** sobre `dataset_out` (910 muestras, 325 clases, `k_folds = 3`): `accuracy` OOF de `0.44%–0.55%` (azar = `0.31%`), `macro-F1` de `0.00012–0.00032`, `val_loss` siempre `>= 5.81` (peor que $\ln(325) \approx 5.7838$) y colapso de modo a solo **5–6 clases predichas de 325** — [source: `002-modelo-lstm/artifacts/{run1,run2_tanh_float16,run3_ampliar_margen_earlystopping}/{reporte_kfold.json,metrics.json,predicciones_oof.json}`] (confidence: high).
- Los ajustes aplicados en `run2` (`tanh` + `mixed_float16`) y `run3` (ampliar paciencia de *EarlyStopping*) redujeron el tiempo por época de ~312 s a ~157–164 s, pero no lograron sacar al modelo del colapso — [source: `002-modelo-lstm/artifacts/*/reporte_kfold.json`] (confidence: high).

## Prior Art

- **Arquitectura actual en `002-modelo-lstm` (`ConvLSTM2D` de 4 canales):** combina en un único tensor `(B, T, H, W, 4)` el keyframe en escala de grises (canal 0) con 3 *heatmaps* gaussianos de `pose` (15 pts), `left_hand` (21 pts) y `right_hand` (21 pts), omitiendo los 26 puntos faciales LSEC. Tiene **450,853 parámetros** (~1.72 MB en `float32` para `T=15`, `H=W=128`, `N=325`) y usa dos ramas paralelas `ConvLSTM2D` (`32→64` y `16→32`) seguidas de `Conv2D → GAP → Dense(128) → Dropout(0.4) → Softmax` — [source: `002-modelo-lstm/src/modelo_lstm/model.py`, `002-modelo-lstm/docs/arquitectura_modelo.md`] (confidence: high).
- **Precedente interno de modelo multi-rama / keypoints (`006-clasificador-glosas`):** el repositorio ya cuenta con un clasificador paralelo en `vision_pipeline/src/vision_pipeline/clasificacion/red.py` que consume directamente vectores de keypoints (`[1, 10, 450]`, con `x, y, z, visibilidad, máscara`) en dos ramas (`manos_brazos` y `cara_torso`) sobre capas `LSTM`, además de un modo `regiones` con `Conv2D + MaxPooling2D + GAP` para mano izquierda, mano derecha y cara — [source: `vision_pipeline/src/vision_pipeline/clasificacion/red.py`, `vision_pipeline/src/vision_pipeline/clasificacion/preparacion.py`] (confidence: high).
- **Precedente interno de problemas de rendimiento con `ConvLSTM2D`:** `002-modelo-lstm` tuvo que introducir ajustes específicos para estabilizar `ConvLSTM2D`: `TF_ENABLE_ONEDNN_OPTS=0` en CPU Windows para evitar degradación severa, `unroll=False` en GPU para evitar picos de RAM al trazar el grafo, y `mixed_float16` con `clipnorm=1.0` — [source: `002-modelo-lstm/README.md`, `002-modelo-lstm/src/modelo_lstm/model.py`, `metricas/sesiones/20261229-0928-implementar-f97e.csv`] (confidence: high).
- **Literatura externa en reconocimiento aislado de lengua de señas (ISLR) con enfoque bi-stream / híbrido:** arquitecturas *two-stream* que combinan apariencia visual (frames o recortes) con esqueletos/keypoints (p. ej. MediaPipe) y modelado temporal (`LSTM` / `GRU`) reportan mejoras frente a modelos puramente visuales cuando se busca robustez al fondo, alcanzando rangos típicos de 82–95 % en corpus acotados cuando se combinan con *transfer learning* o extracción ligera de landmarks — [source: búsqueda web sobre literatura ISLR (`arxiv.org`, `mdpi.com`, `laccei.org`)] (confidence: medium).
- **Literatura externa sobre `3D CNN` vs `ConvLSTM2D` en despliegue móvil / TFLite:** `ConvLSTM2D` presenta alta fricción al exportar a TFLite (falta de operador nativo unificado en compilaciones estándar, requiriendo descomposición o Flex delegates), mientras que `Conv3D` / `MaxPool3D` cuentan con soporte en TFLite pero menos optimización en GPU/NPU móvil que `Conv2D` y con picos altos de memoria de activaciones si se procesan clips completos a resolución media/alta — [source: búsqueda web sobre `3D CNN vs ConvLSTM2D` y TFLite (`arxiv.org`, `tensorflow.org`, `mdpi.com`, `dzone.com`)] (confidence: medium).

## Market & Context

- **Alternativas hoy disponibles en el proyecto:**
  1. Mantener `ConvLSTM2D` (4 canales con *heatmaps*) y evaluar primero el impacto real de las optimizaciones recién implementadas en `012-optimizacion-lstm-kfold` (k-fold sin fuga + aumentación dirigida on-the-fly).
  2. Evolucionar o comparar contra el clasificador basado en vectores de keypoints + regiones de `vision_pipeline.clasificacion`.
  3. Explorar extractores visuales 2D ligeros (`TimeDistributed(Conv2D)` / `MobileNetV2/V3` preentrenados) + rama de keypoints + `LSTM`, que es una alternativa extendida en ISLR para datasets pequeños y despliegue móvil — [source: `002-modelo-lstm/README.md`, `vision_pipeline/src/vision_pipeline/clasificacion/red.py`, búsqueda web (`tensorflow.org`, `mdpi.com`)] (confidence: medium).
- **Costo de no hacer nada:** se mantiene la arquitectura actual `ConvLSTM2D` de 4 canales (donde los 26 keypoints faciales no se usan, las coordenadas exactas se discretizan en *heatmaps* 128×128, y persiste la fricción de `ConvLSTM2D` en CPU/TFLite), pero no se retrasa la obtención de la línea base k-fold en Colab GPU — [source: `002-modelo-lstm/docs/arquitectura_modelo.md`, `002-modelo-lstm/README.md`] (confidence: high).

## Data & Constraints

- **Línea base empírica de la arquitectura actual (`ConvLSTM2D` de 4 canales, 910 muestras / 325 clases, `k_folds = 3`, `batch_size = 4`, `lr = 0.001`, `class_weight = true`):**
  - `run1`: Accuracy OOF `0.55%` (5/910), Macro-F1 `0.000318`, Top-3 `0.99%`, BLEU-1 `0.0079`, `val_loss` `5.81–5.97`, 6/325 clases predichas únicas, prob. máx. mediana `0.0096`, ~312 s/época (ep. 2+), pico RAM `5,930 MB`.
  - `run2_tanh_float16`: Accuracy OOF `0.44%` (4/910), Macro-F1 `0.000122`, Top-3 `0.88%`, BLEU-1 `0.0058`, `val_loss` `5.83–6.65`, 5/325 clases predichas únicas, prob. máx. mediana `0.0159`, ~164 s/época (ep. 2+), pico RAM `7,205 MB`.
  - `run3_ampliar_margen_earlystopping`: Accuracy OOF `0.44%` (4/910), Macro-F1 `0.000154`, Top-3 `0.99%`, BLEU-1 `0.0056`, `val_loss` `5.81–5.85`, 6/325 clases predichas únicas, prob. máx. mediana `0.0066`, ~157 s/época (ep. 2+), pico RAM `7,286 MB`.
  - Factores estructurales observables asociados al colapso en `model.py`: cuello de botella de 32 canales tras `GlobalAveragePooling2D` (perdiendo localización espacial) para separar 325 clases, `BatchNormalization` con `batch_size = 4` y *heatmaps* muy escasos sobre `128×128` — [source: `002-modelo-lstm/artifacts/*/{reporte_kfold.json,metrics.json,predicciones_oof.json,run_config.json}`, `002-modelo-lstm/src/modelo_lstm/model.py`] (confidence: high).
- **Volumen y desbalance del dataset actual:** `dataset_out` de referencia contiene **910 videos distribuidos en 325 clases** (~2.8 videos/clase en promedio, con clases de apenas 2 videos originales; `objetivo_por_clase = 4` con aumentación dirigida en entrenamiento y `k_folds = 3` o `4`) — [source: `specs/012-optimizacion-lstm-kfold/spec.md`, `002-modelo-lstm/configs/train.json`] (confidence: high).
- **Formato de datos disponibles en `dataset_out`:**
  - Secuencias de **10 a 15 keyframes** (`max_frames = 15`, resolución de entrada configurada `128×128` en escala de grises) — [source: `002-modelo-lstm/configs/train.json`, `002-modelo-lstm/src/modelo_lstm/preprocessing.py`] (confidence: high).
  - **83 keypoints LSEC** por frame en `keypoints.json`: `pose` (15), `face` (26), `left_hand` (21), `right_hand` (21), con campos `x, y, z, visibility, presence, out_of_frame` — [source: `vision_pipeline/src/vision_pipeline/dataset/export.py`, `002-modelo-lstm/src/modelo_lstm/dataset.py`] (confidence: high).
  - Existen muestras `partial` donde grupos enteros (p. ej. una mano) pueden llegar vacíos (`[]`) y puntos con `out_of_frame = True` o baja confianza cuando `forward_fill` está desactivado o en el primer frame — [source: `vision_pipeline/src/vision_pipeline/dataset/analyzer.py`, `vision_pipeline/src/vision_pipeline/dataset/forward_fill.py`] (confidence: high).
- **Restricciones de cómputo y memoria:** el entrenamiento se ejecuta en **Google Colab GPU** (entorno con cuota y RAM compartida, caché base limitada a `1024 MB`, `batch_size = 4`, `mixed_float16`) y en CPU local para pruebas — [source: `specs/012-optimizacion-lstm-kfold/spec.md`, `002-modelo-lstm/configs/train.json`, `002-modelo-lstm/src/modelo_lstm/model.py`] (confidence: high).
- **Superficie de acoplamiento interno en `002-modelo-lstm`:** cambiar de 1 entrada `(B, T, H, W, 4)` a 2 entradas separadas impacta directamente a:
  - `model.py` (`build_model`, firma de `inputs`)
  - `preprocessing.py` y `sequences.py` (`SequenceTensor`, `construir_secuencia_desde_arreglos`, `build_sequence`)
  - `train.py` (generador `tf.data.Dataset`, validación por lotes desde caché)
  - `evaluate.py` y `predict.py` (llamadas `model.predict(...)`)
  - `docs/arquitectura_modelo.md` y la suite de pruebas de `002-modelo-lstm` (86 pruebas) — [source: `002-modelo-lstm/src/modelo_lstm/{model,preprocessing,sequences,predict,evaluate}.py`, `metricas/sesiones/20261229-0928-implementar-f97e.csv`] (confidence: high).

## Evidence Against the Idea

- **Alto riesgo de sobreajuste con `3D CNN` entrenada desde cero en un dataset muy pequeño:** con solo **910 videos para 325 clases** (~2–3 muestras originales por glosa), las redes `3D CNN` entrenadas desde cero tienden a memorizar el conjunto de entrenamiento y generalizar mal en validación, debido a la alta capacidad de los filtros 3D (`kT × kH × kW × C_in × C_out`) frente al número de ejemplos — [source: `specs/012-optimizacion-lstm-kfold/spec.md`, búsqueda web (`arxiv.org`, `medium.com`)] (confidence: high).
- **Riesgo de desalineación o colapso temporal antes de la LSTM:** si la rama `3D CNN + MaxPooling3D` reduce la dimensión temporal `T` (p. ej., de 15 a 3 o a un vector 1D plano) mientras la rama de keypoints conserva `T = 15` (o también se colapsa a un vector 1D), alimentar posteriormente un bloque `LSTM` requiere o bien mantener una secuencia temporal alineada entre ambas ramas, o bien la LSTM perdería su razón de ser sobre una secuencia de longitud 1 — [source: análisis de la propuesta en `.specify/assessments/bistream-cnn-lstm/intake.md` y `002-modelo-lstm/configs/train.json`] (confidence: high).
- **Riesgo de que el cambio de arquitectura por sí solo no resuelva el colapso de modo:** los resultados de `run1–run3` muestran que entrenar 325 clases con solo ~2–3 videos originales, `batch_size = 4` con `BatchNormalization` y `class_weight = true` genera un régimen muy difícil de optimizar; replicar `BatchNormalization` con lotes de 4 o un cuello de botella estrecho dentro de la nueva arquitectura bi-stream podría reproducir el mismo colapso — [source: `002-modelo-lstm/artifacts/*/run_config.json`, `002-modelo-lstm/artifacts/*/reporte_kfold.json`] (confidence: high).
- **Costo de activaciones en RAM y despliegue móvil de `3D CNN`:** los mapas de activación 5D `(B, T, H, W, C)` de `Conv3D` sobre `15 × 128 × 128` consumen memoria significativa durante el entrenamiento y, si se busca exportar a TFLite móvil (`android/`), `Conv3D` tiene menor aceleración en hardware móvil que `Conv2D` y es más sensible a cuantización INT8 — [source: búsqueda web (`tensorflow.org`, `arxiv.org`, `dzone.com`)] (confidence: medium).
- **Ruptura de contratos de inferencia y evaluación si reemplaza in-place:** `predict.py`, `evaluate.py` y modelos `.keras` ya entrenados asumen una única entrada `(B, T, H, W, 4)`; reemplazar sin versionado o selector de arquitectura rompería compatibilidad hacia atrás con artefactos previos — [source: `002-modelo-lstm/src/modelo_lstm/predict.py`, `002-modelo-lstm/src/modelo_lstm/evaluate.py`] (confidence: high).

## Gaps & Open Questions

- [NEEDS CLARIFICATION: ¿El objetivo principal de esta arquitectura bi-stream es salir del colapso actual de precisión/macro-F1, reducir tiempo/RAM en Colab, facilitar exportación futura a TFLite/Android, o explorar una arquitectura específica de investigación?]
- [NEEDS CLARIFICATION: ¿Se requiere compatibilidad con despliegue en `android/` (TFLite) para este modelo o es un experimento de entrenamiento/evaluación en `002-modelo-lstm`?]
- [NEEDS CLARIFICATION: ¿Debe mantenerse la arquitectura `ConvLSTM2D` actual como opción configurable junto a la nueva bi-stream para compararlas en los mismos k-folds?]
- [NEEDS CLARIFICATION: ¿Cómo debe alinearse la dimensión temporal entre la salida de la `3D CNN` y la entrada de keypoints antes de entrar a las capas `LSTM`?]

## Sources

- Código y documentación interna del repositorio (lectura local):
  - `.specify/assessments/bistream-cnn-lstm/intake.md`
  - `002-modelo-lstm/src/modelo_lstm/model.py`
  - `002-modelo-lstm/src/modelo_lstm/preprocessing.py`
  - `002-modelo-lstm/src/modelo_lstm/sequences.py`
  - `002-modelo-lstm/src/modelo_lstm/predict.py`
  - `002-modelo-lstm/src/modelo_lstm/evaluate.py`
  - `002-modelo-lstm/configs/train.json`
  - `002-modelo-lstm/docs/arquitectura_modelo.md`
  - `002-modelo-lstm/README.md`
  - `specs/012-optimizacion-lstm-kfold/spec.md`
  - `vision_pipeline/src/vision_pipeline/dataset/analyzer.py`
  - `vision_pipeline/src/vision_pipeline/dataset/export.py`
  - `vision_pipeline/src/vision_pipeline/dataset/forward_fill.py`
  - `vision_pipeline/src/vision_pipeline/clasificacion/red.py`
  - `vision_pipeline/src/vision_pipeline/clasificacion/preparacion.py`
  - `metricas/sesiones/20261229-0928-implementar-f97e.csv`
  - `002-modelo-lstm/artifacts/run1/{reporte_kfold.json,metrics.json,predicciones_oof.json,run_config.json}`
  - `002-modelo-lstm/artifacts/run2_tanh_float16/{reporte_kfold.json,metrics.json,predicciones_oof.json,run_config.json}`
  - `002-modelo-lstm/artifacts/run3_ampliar_margen_earlystopping/{reporte_kfold.json,metrics.json,predicciones_oof.json,run_config.json}`
- Búsquedas web agregadas (`search_web`, sin fetch directo a hosts externos):
  - Consulta 1: `two-stream 3D CNN keypoints LSTM isolated sign language recognition accuracy small dataset` (dominios referenciados en resumen: `arxiv.org`, `mdpi.com`, `laccei.org`, `medium.com`; policy: resumen de búsqueda sin fetch directo)
  - Consulta 2: `3D CNN vs ConvLSTM2D sign language recognition parameters memory TFLite mobile` (dominios referenciados en resumen: `arxiv.org`, `tensorflow.org`, `mdpi.com`, `dzone.com`, `stackoverflow.com`; policy: resumen de búsqueda sin fetch directo)
