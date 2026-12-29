# Idea Intake: Modelo de doble flujo (CNN sobre frames + LSTM sobre keypoints)

- **Slug**: modelo-doble-stream
- **Created**: 2026-12-28
- **Source**: Texto ingresado por el usuario, referencias al repositorio (`vision_pipeline`, `002-modelo-lstm`) e imagen de referencia adjunta (`media_1798512086223_cfb272f1.jpg`).
- **Type**: new-capability

## Idea (as captured)

> Crea un modelo de doble stream que combine los modelos de vision_pipeline con `002-modelo-lstm` mediante un doble flujo, que reciba por una rama los frames para la extracción de características usando redes neuronales convolucionales, mientras que la otra rama recibe los keypoints de esos frames, procesándolos con LSTM. Ambas entradas se procesan y combinan en un vector de características para luego pasar a un clasificador que determina la glosa o seña. La imagen puede usarse como referencia

**Referencia visual adjunta**: diagrama conceptual de una arquitectura de doble flujo (*dual-stream*) donde una secuencia de video se divide en dos ramas paralelas —selección de frames hacia un extractor visual que produce un vector de apariencia ($A_j^i$) y extracción de landmarks de pose hacia un extractor que produce un vector de pose ($P_j^i$)—, cuyos vectores se concatenan ($A_j^i \oplus P_j^i$) antes de pasar a una etapa de clasificación con salida de probabilidades (*Softmax*).

## Restated

Se propone crear un modelo clasificador de glosas/señas LSEC con arquitectura de doble flujo que integre elementos de `vision_pipeline` y `002-modelo-lstm`: una rama convolucional (CNN) dedicada a extraer características visuales de los frames y una rama recurrente (LSTM) dedicada a procesar las secuencias de keypoints de esos mismos frames. Las representaciones de ambas ramas se combinan en un vector conjunto de características que alimenta a un clasificador final para predecir la glosa o seña.

## Origin & Context

- **Raised by**: Usuario del proyecto (sesión interactiva).
- **Trigger**: [NEEDS CLARIFICATION: ¿Qué necesidad o limitación específica de los modelos actuales (`vision_pipeline` y `002-modelo-lstm`) motiva crear este modelo combinado?]
- **Codebase pointers**:
  - `vision_pipeline/` (clasificador LSTM sobre keypoints Holistic en `vision_pipeline/src/vision_pipeline/clasificacion/`).
  - `002-modelo-lstm/` (modelo híbrido `ConvLSTM2D + CNN` sobre frames y mapas de calor en `002-modelo-lstm/src/modelo_lstm/`).

## First-Glance Unknowns

- [NEEDS CLARIFICATION: ¿Dónde vivirá este nuevo modelo dentro del repositorio: como un módulo/proyecto independiente separado o integrado en `vision_pipeline` o `002-modelo-lstm`?]
- [NEEDS CLARIFICATION: ¿Qué dataset exacto consumirá (p. ej. `dataset_augmented`, `dataset_out`, ambos) y con qué resolución, número de frames y conjunto de keypoints?]
- [NEEDS CLARIFICATION: ¿Qué tipo de clasificador final se espera tras la fusión de características (p. ej. MLP/Dense + Softmax, o bloque de atención/Transformer como en la imagen de referencia)?]
- [NEEDS CLARIFICATION: ¿Cuál es el entorno de ejecución objetivo para inferencia y entrenamiento (GPU/servidor, CPU local, exportación a TFLite para Android `TraductorLSEC`) y cuáles son las restricciones de latencia o tamaño?]
- [NEEDS CLARIFICATION: ¿Se requiere mecanismo de rechazo/estado `indeterminado` y contratos de paquete como en `vision_pipeline`, o clasificación cerrada con glosario y BLEU como en `002-modelo-lstm`, o una combinación de ambos?]
- [NEEDS CLARIFICATION: ¿Qué métricas y umbrales definirán si el modelo de doble flujo supera a los modelos actuales?]
