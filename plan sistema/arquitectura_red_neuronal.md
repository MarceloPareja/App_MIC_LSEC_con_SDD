## Capa 1 (preentrenada con mediapipe y sus etiquetas)

cada nodo output inicial, debe reconocer los dedos, los ojos, cejas, boca, brazo y el tracto superior de la persona en ciertos frames de movimiento en el video/ conjunto de imágenes

## Capa 2 (LSTM/RELU/DROPOUT/SOFTMAX)

El video ademas de separar por frames (10) separadas por palabras/frases y cargados en batch de 10(frames)x10(agrupaciones de frame)

- Cada conexión de nodos tendra un peso y sesgo inicial entre 0.00 - 1.00
- Capa LSTM 10 nodos de 10 inputs (7 nodos manos y brazos, 3 nodos cara y tracto superior)
- Capa RELU Escondida para activación de neuronas durante el cálculo inicial
- Capa Dropout/Clasificación
- Capa Softmax para estandarizar valores con mayor cuidado y su uso para formulas de cambios de peso y sesgo
- Outputs de palabras/frases escogidas

## Capa Escondida (Segmentación de Morfemas[Palabras o expresiones])

Capa para separar de un video continuo de señas,  separar señas entre si para su carga al modelo LSTM-RL-DP-SFT y su clasificación para la capa de presentación