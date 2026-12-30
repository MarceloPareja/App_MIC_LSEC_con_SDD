# Captura de Idea: Arquitectura bi-stream 3D CNN + LSTM para `002-modelo-lstm`

- **Slug**: bistream-cnn-lstm
- **Created**: 2026-12-30
- **Source**: texto ingresado por el usuario + referencia al repositorio (`002-modelo-lstm/`)
- **Type**: improvement

## Idea (as captured)

> Modifica el modelo de 002-lstm para trabajar con dos entradas separadas. Una debe recibir la secuencia de frames de la seña, y la otra debe recibir los conjuntos de keypoints. La entrada de frames debe pasar por dos capas continuas de 3D CNN con sus respectivos max pooling para obtener información espaciotemporal hasta crear un vector de características. Por otra parte, la entrada de keypoints debe simplemente compactarse en un vector de características. Ambos vectores de características se combinan y pasan por un conjunto de capas LSTM, batch normalization y dropout antes de llegar a un clasificador softmax.

## Restated

Se propone reemplazar o modificar la arquitectura actual de `002-modelo-lstm` para adoptar un esquema de dos entradas separadas: una rama visual que procesa la secuencia de frames mediante dos bloques consecutivos de convolución 3D (`3D CNN`) con `MaxPooling` hasta obtener un vector de características espaciotemporales, y una rama de keypoints que compacta los conjuntos de landmarks en un vector de características. Ambas representaciones se combinan y alimentan un bloque recurrente de capas `LSTM` con `BatchNormalization` y `Dropout` antes de la capa final de clasificación `softmax`.

## Origin & Context

- **Raised by**: Usuario del proyecto (durante el trabajo en la rama `feature/012-optimizacion-lstm-kfold`, con la arquitectura actual `002-modelo-lstm/docs/arquitectura_modelo.md` abierta)
- **Trigger**: [NEEDS CLARIFICATION: qué problema observado en la arquitectura actual `ConvLSTM2D` de 4 canales —p. ej., precisión, consumo de memoria/cómputo, convergencia o separación entre señal visual y keypoints— motiva explorar esta arquitectura bi-stream]

## First-Glance Unknowns

- [NEEDS CLARIFICATION: ¿La combinación de vectores y el bloque LSTM operan sobre una secuencia temporal por paso `T` (p. ej., preservando la dimensión temporal tras la 3D CNN para alimentar la LSTM) o sobre un único vector colapsado?]
- [NEEDS CLARIFICATION: ¿Qué grupos y campos exactos de keypoints entran en la rama de keypoints (solo `pose`/`left_hand`/`right_hand` o también `face`; coordenadas `x, y, z`, `visibility`, `presence`) y cómo se representan puntos faltantes o no detectados?]
- [NEEDS CLARIFICATION: ¿Qué formato visual recibe la entrada de frames (escala de grises o RGB, resolución espacial y cantidad de frames `T`)?]
- [NEEDS CLARIFICATION: ¿Este cambio reemplaza la arquitectura actual de `002-modelo-lstm` o debe coexistir como variante seleccionable para comparar resultados en los mismos k-folds?]
- [NEEDS CLARIFICATION: ¿Qué criterios cuantitativos (métricas de clasificación, memoria en Colab GPU, tiempo por época o compatibilidad con exportación/inferencia existente) definirían si la nueva arquitectura es superior?]
