# Research: Criterios de auditoría de modelos y boosting

**Feature**: `006-auditoria-ensemble-boosting` | **Fecha**: 2026-12-26

## D1. Definición de "modelo" en cada componente

- `002-modelo-lstm`: red neuronal de clasificación LSEC (`ConvLSTM2D → CNN → softmax`), entrenada
  en el propio proyecto con TensorFlow/Keras.
- `vision_pipeline`: modelos preentrenados de MediaPipe descargados (`pose_landmarker_lite`,
  `holistic_landmarker`, `selfie_segmenter`) usados para landmarks/segmentación, más modelos
  Pydantic de contratos de datos del dataset.

Decisión: el inventario clasifica cada elemento como `neural_entrenado`, `preentrenado_externo` o
`contrato_datos`.

## D2. Criterios de ensamble de boosting

Un ensamble de boosting se verifica si existe evidencia de:

1. Varios estimadores base entrenados de forma independiente o secuencial.
2. Reponderación de muestras según error (AdaBoost/SAMME) o ajuste sobre residuos/gradientes.
3. Combinación ponderada de predicciones/probabilidades (voto con pesos o suma aditiva).
4. Pesos del ensamble aprendidos y registrados en artefactos/contratos.
5. Métricas comparativas ensamble vs. estimador individual.

## D3. Criterios de procesamiento paralelo LSTM + convolucional + softmax

1. Procesamiento recurrente LSTM (o ConvLSTM) sobre la secuencia de frames.
2. Etapa convolucional (ConvLSTM2D/Conv2D) para extraer estructura espacial.
3. Salida softmax por clase.
4. Ramas/neuronas procesadas en paralelo y combinadas para generar un modelo estable.
5. Correspondencia explícita con `plan sistema/propuesta_arquitectura.md` y
   `specs/005-modelo-lstm/research.md` D4.

## D4. Evidencia mínima

Cada criterio de la matriz debe citar `archivo:línea` o una ausencia verificable (búsqueda sin
resultados). El veredicto será `implementado`, `parcial` o `ausente` para boosting, y el estado
detallado por criterio.

## D5. Decisión sobre alcance

La auditoría no implementa boosting: documenta la brecha y deja la remediación priorizada en
`plan.md` para una iteración posterior.
