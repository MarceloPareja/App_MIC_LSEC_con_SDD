# Auditoría: modelos en 002-modelo-lstm vs vision_pipeline y verificación del ensamble boosting

**Feature**: `006-auditoria-ensemble-boosting` | **Fecha**: 2026-12-26 | **Revisión**: commit `523c25d`

## 1. Resumen ejecutivo

- `002-modelo-lstm` contiene **un modelo neuronal entrenado** (`ConvLSTM2D → CNN → softmax`) con dos
  ramas paralelas concatenadas.
- `vision_pipeline` **no contiene un modelo de clasificación LSEC**: contiene tres modelos
  preentrenados de MediaPipe descargados y contratos Pydantic de datos del dataset.
- **Veredicto de boosting: AUSENTE (`boosting_implementado = false`)**. No hay estimadores base
  independientes, ni reponderación secuencial de errores, ni combinación ponderada de predicciones,
  ni pesos de ensamble registrados. Lo que existe es un modelo único multi-rama.
- **Procesamiento paralelo LSTM + convolucional + softmax: PARCIAL**. LSTM recurrente con
  convolución, CNN y softmax están presentes; las dos ramas se procesan dentro de un mismo grafo y
  se fusionan por concatenación, no como ensamble ni con multiplicadores por neurona.

## 2. Inventario de modelos

### 2.1 `002-modelo-lstm`

| Elemento | Clasificación | Archivo | Propósito |
|---|---|---|---|
| Modelo `lstm_cnn_lsec` | `neural_entrenado` | `002-modelo-lstm/src/modelo_lstm/model.py:8-72` | Clasificación de señas: dos ramas ConvLSTM2D, CNN refinadora, GAP, Dense y softmax |
| Entrenamiento | — | `002-modelo-lstm/src/modelo_lstm/train.py:220-242` | Construye el modelo y lo entrena end-to-end con `model.fit` |
| Glosario | — | `002-modelo-lstm/src/modelo_lstm/glossary.py:35,103-104` | `value` = bias de la capa final (`final_dense_bias`), no peso de ensamble |

### 2.2 `vision_pipeline`

| Elemento | Clasificación | Archivo | Propósito |
|---|---|---|---|
| `pose_landmarker_lite.task` | `preentrenado_externo` | `vision_pipeline/src/vision_pipeline/models.py:64-68` | Landmarks de pose (MediaPipe) |
| `holistic_landmarker.task` | `preentrenado_externo` | `vision_pipeline/src/vision_pipeline/models.py:69-72` | Landmarks holistic (pose + rostro + manos) |
| `selfie_segmenter.tflite` | `preentrenado_externo` | `vision_pipeline/src/vision_pipeline/models.py:73-76` | Máscara de persona |
| `SampleMetadata`, `FrameKeypoints`, `Keypoint3D`, `IndexEntry`, etc. | `contrato_datos` | `vision_pipeline/src/vision_pipeline/dataset/models.py:30-386` | Contratos Pydantic del dataset (schema 1.1) |

## 3. Similitudes y diferencias

### Similitudes

1. Ambos participan en la cadena de interpretación LSEC: `vision_pipeline` produce frames y
   keypoints que `002-modelo-lstm` consume (spec 005).
2. Ambos usan MediaPipe/landmarks como señal espacial: `vision_pipeline` los extrae; 002 los
   codifica como heatmaps (`002-modelo-lstm/src/modelo_lstm/preprocessing.py:24-47`).
3. Ambos separan modelos de datos de modelos de inferencia: 002 usa Pydantic para `SampleRecord` y
   `Keypoint3D`; vision_pipeline usa Pydantic para sus contratos.
4. Ambos comparten el vocabulario de frames, keypoints y variantes del dataset (`uniform`, subsets
   `lexical_level` y `fruits_subset`).

### Diferencias

| Aspecto | `002-modelo-lstm` | `vision_pipeline` |
|---|---|---|
| Tipo de modelo | Red neuronal propia entrenada | Modelos preentrenados externos + contratos de datos |
| Entrenamiento | TensorFlow/Keras en el proyecto | No entrena; descarga modelos |
| Tarea | Clasificar la seña y emitir probabilidad softmax | Extraer landmarks, máscara y dataset |
| Salida | Vector de probabilidades por clase + glosario | JSON/keypoints/frames |
| Paralelismo | Dos ramas ConvLSTM2D dentro de un grafo | Procesamiento secuencial de frames |
| Relación con boosting | No implementa boosting | No aplica |

## 4. Matriz de conformidad

### 4.1 Ensamble de boosting

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| C-001 | Varios estimadores base independientes o secuenciales | **no_cumple** | `model.py:49-51`: dos ramas del mismo modelo, concatenadas; no son estimadores independientes |
| C-002 | Reponderación de muestras por error o ajuste sobre residuos | **no_cumple** | `train.py:57-64,224-242`: solo `class_weight` por desbalance; un único `fit` |
| C-003 | Combinación ponderada de predicciones/probabilidades | **no_cumple** | `model.py:51` concatena características; `model.py:59-64` un solo softmax, sin voto ni suma ponderada |
| C-004 | Pesos de ensamble aprendidos y registrados | **no_cumple** | `glossary.py:35,103-104`: el valor registrado es el bias final, no un peso de ensamble; no hay campo de pesos de ensamble en contratos |
| C-005 | Comparación ensamble vs. estimador individual | **no_cumple** | No existe métrica ni artefacto de ensamble en `specs/005-modelo-lstm/contracts/metrics.schema.json` |

### 4.2 Procesamiento paralelo LSTM + convolucional + softmax

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| P-001 | Procesamiento recurrente LSTM sobre la secuencia | **cumple** | `model.py:25-46`: `ConvLSTM2D` con `return_sequences` y `unroll=True` |
| P-002 | Etapa convolucional | **cumple** | `model.py:25-46` (ConvLSTM2D) y `model.py:53-56` (`Conv2D`) |
| P-003 | Salida softmax | **cumple** | `model.py:59-64`: `Dense(n_classes, activation="softmax")` |
| P-004 | Ramas/neuronas en paralelo | **parcial** | `model.py:49-51`: dos ramas en el mismo grafo, concatenadas; sin ejecución paralela explícita ni combinación de salidas |
| P-005 | Multiplicadores/IDs por neurona y modelo estable | **parcial** | La propuesta pide neuronas con multiplicador e ID; 002 usa capas Keras `ConvLSTM2D` sin multiplicadores expuestos (`research.md:87-89`) |
| P-006 | Correspondencia con la propuesta arquitectónica | **parcial** | `plan sistema/propuesta_arquitectura.md:35-38,53-57` pide grupo paralelo de 2+ neuronas con multiplicadores; 002 cumple el flujo LSTM+conv+softmax pero no la neurona personalizada ni el manejo de fallos |

## 5. Veredicto

| Pregunta | Resultado |
|---|---|
| ¿Está implementado el ensamble de boosting? | **No** (`boosting_implementado = false`) |
| ¿Está implementado el procesamiento paralelo LSTM + convolucional + softmax? | **Parcial**: flujo LSTM+CNN+softmax con dos ramas concatenadas; sin ensamble ni multiplicadores por neurona |
| ¿`002-modelo-lstm` y `vision_pipeline` implementan lo mismo? | **No**: son componentes complementarios con roles distintos |

## 6. Brechas (Findings)

| ID | Brecha | Severidad | Remediación propuesta |
|---|---|---|---|
| F-001 | Ausencia total de boosting (sin estimadores independientes, reponderación ni voto ponderado) | alta | Implementar ensamble con K estimadores LSTM+CNN+softmax y combinación ponderada (SAMME/AdaBoost o stacking) |
| F-002 | Las ramas se concatenan, no se combinan como predicciones | alta | Definir salida por estimador, pesos aprendidos y agregación final |
| F-003 | No hay metadatos/contrato de ensamble (pesos, desempeño por estimador) | media | Extender contratos de corrida/métricas y glosario |
| F-004 | No hay comparación experimental ensamble vs. rama única | media | Añadir ablación y métricas comparativas |
| F-005 | La neurona personalizada con multiplicadores de la propuesta no existe | baja | Documentar desviación en `research.md` D4 o implementarla en iteración futura |
| F-006 | `vision_pipeline` no aporta modelo clasificador | informativa | Mantener como extractor; no esperar boosting en ese componente |
