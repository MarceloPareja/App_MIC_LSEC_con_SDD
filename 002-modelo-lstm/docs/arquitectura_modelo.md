# Arquitectura por capas del modelo `bistream_mobilenetv3_lstm_lsec`

Documentación técnica de la red neuronal **bi-stream** definida en [model.py](../src/modelo_lstm/model.py) (`build_model`), la preparación de las dos entradas en [preprocessing.py](../src/modelo_lstm/preprocessing.py) y [sequences.py](../src/modelo_lstm/sequences.py), la exportación dual en [export.py](../src/modelo_lstm/export.py) y la evaluación enriquecida en [evaluate.py](../src/modelo_lstm/evaluate.py) y [graficos.py](../src/modelo_lstm/graficos.py). Trazable a [specs/013-bistream-mobilenet-lstm/spec.md](../../specs/013-bistream-mobilenet-lstm/spec.md).

---

## 1. Visión general

El modelo `bistream_mobilenetv3_lstm_lsec` reemplaza la arquitectura anterior `ConvLSTM2D` de 4 canales por una red **bi-stream de dos entradas separadas**:

$$\begin{cases} \text{Frames } (T, 224, 224, 3) \longrightarrow \texttt{MobileNetV3Small (ImageNet)} \longrightarrow \texttt{LSTM (128)} \\ \text{Keypoints } (T, 285) \longrightarrow \texttt{Dense (128, ReLU)} \end{cases} \longrightarrow \text{Fusión } (T, 256) \longrightarrow \texttt{LSTM + BN + Dropout} \longrightarrow \text{Clasificador conservado } \texttt{softmax}$$

- **Objetivo**: clasificar secuencias delimitadas de señas LSEC en `N` glosas (`n_classes`), combinando representaciones visuales preentrenadas en ImageNet con la geometría exacta de los 57 keypoints LSEC (`pose`, `left_hand`, `right_hand`).
- **Dimensiones por defecto**:
  - `B`: tamaño del lote (`batch_size = 4` en `configs/train.json`).
  - `T`: pasos temporales (`max_frames = 15`, rango `10..15`).
  - `H × W × 3`: resolución visual `224 × 224 × 3` (frames grises de `dataset_out` replicados a 3 canales en `[0.0, 1.0]` y reescalados internamente a `[-1.0, 1.0]`).
  - `D_kp = 285`: `57` keypoints (`15` pose + `21` mano izquierda + `21` mano derecha) × `5` valores (`[x_norm, y_norm, z_norm, visibilidad, mascara]`).
  - `N`: número de clases activas (`n_classes`, p. ej. `325`).

---

## 2. Entradas bi-stream y manejo de keypoints faltantes

| Entrada (`name`) | Forma | Descripción |
| --- | --- | --- |
| `frames` | `(B, T, 224, 224, 3)` | Secuencia de keyframes `float32` en `[0.0, 1.0]` redimensionados a `224×224` y replicados a 3 canales (en RAM la caché base mantiene 1 canal `uint8`). |
| `keypoints` | `(B, T, 285)` | Vector determinista de `57` keypoints (`pose`: 15, `left_hand`: 21, `right_hand`: 21) × `[x_norm, y_norm, z_norm, visibilidad, mascara]`. |

**Normalización y relleno de keypoints ([preprocessing.py](../src/modelo_lstm/preprocessing.py)):**
- **Centro anatómico:** promedio de los puntos válidos presentes en `{left_shoulder, right_shoulder, nose}` de `pose` (respaldo `(0.5, 0.5, 0.0)`).
- **Escala:** distancia euclidiana 2D entre `left_shoulder` y `right_shoulder` (respaldo `1.0`), con recorte a `[-5.0, 5.0]`.
- **Relleno hacia adelante (`forward_fill`, activado por defecto):** un punto faltante o con confianza `< 0.20` hereda coordenadas y visibilidad de su última detección válida previa (`mascara = 1.0`).
- **Omisión sin historial / primer frame:** si no existe historial previo o `forward_fill` está desactivado, todo punto con confianza `< 0.20` o `out_of_frame=True` se omite como `[0.0, 0.0, 0.0, 0.0, 0.0]` (`mascara = 0.0`).

---

## 3. Diagrama de arquitectura y despliegue dual

```mermaid
flowchart TD
    IN_F["frames (InputLayer)<br/>(B, T, 224, 224, 3)"] --> SC["frames_rescaling<br/>Rescaling(2.0, -1.0)"]
    SC --> MB["mobilenetv3_frames<br/>TimeDistributed(MobileNetV3Small, ImageNet, pooling=avg)<br/>(B, T, 576)"]
    MB --> VL["visual_lstm<br/>LSTM(128, return_sequences=True, dropout=0.2)<br/>(B, T, 128)"]

    IN_K["keypoints (InputLayer)<br/>(B, T, 285)"] --> KC["keypoints_compact<br/>TimeDistributed(Dense 128, relu)<br/>(B, T, 128)"]

    VL --> FUS["fusion_bistream<br/>Concatenate(axis=-1)<br/>(B, T, 256)"]
    KC --> FUS

    subgraph REC["Bloque recurrente combinado"]
        L1["fusion_lstm_1: LSTM(128, return_sequences=True)"] --> BN1["fusion_bn_1: BatchNormalization"]
        BN1 --> D1["fusion_drop_1: Dropout(0.3)"]
        D1 --> L2["fusion_lstm_2: LSTM(128, return_sequences=False)"]
        L2 --> BN2["fusion_bn_2: BatchNormalization"]
        BN2 --> D2["fusion_drop_2: Dropout(0.3)"]
    end

    FUS --> L1

    subgraph CLF["Cabeza clasificadora conservada de 002-modelo-lstm"]
        C1["dense_features: Dense(128, relu)"] --> C2["dropout: Dropout(0.4)"]
        C2 --> OUT["softmax: Dense(N, softmax, use_bias=True, float32)"]
    end

    D2 --> C1
    OUT --> KERAS["best_model.keras<br/>(Despliegue en la nube)"]
    OUT --> TFL["best_model_fp16.tflite<br/>(Respaldo local móvil FP16, diff <= 0.02)"]
    OUT --> GLO["glosario.json<br/>(Sesgos de capa softmax)"]
```

---

## 4. Tabla resumen por bloque

| # | Capa (`name`) | Tipo | Salida | Detalles clave |
| ---: | --- | --- | --- | --- |
| 1 | `frames` | `InputLayer` | `(B, T, 224, 224, 3)` | Frames RGB en `[0, 1]` |
| 2 | `frames_rescaling` | `Rescaling` | `(B, T, 224, 224, 3)` | Escala a `[-1, 1]` para MobileNetV3 |
| 3 | `mobilenetv3_frames` | `TimeDistributed(MobileNetV3Small)` | `(B, T, 576)` | Pesos ImageNet; congelado por defecto (`backbone_trainable_layers=0`), BN siempre congelado |
| 4 | `visual_lstm` | `LSTM` (`return_sequences=True`) | `(B, T, 128)` | Extrae dinámica espaciotemporal preservando `T` |
| 5 | `keypoints` | `InputLayer` | `(B, T, 285)` | 57 puntos LSEC × 5 campos normalizados |
| 6 | `keypoints_compact` | `TimeDistributed(Dense)` | `(B, T, 128)` | Activación `relu` |
| 7 | `fusion_bistream` | `Concatenate(axis=-1)` | `(B, T, 256)` | Fusión paso a paso |
| 8 | `fusion_lstm_1` → `fusion_bn_1` → `fusion_drop_1` | `LSTM(128, seq=True)` + `BN` + `Dropout(0.3)` | `(B, T, 128)` | Modelado temporal multimodal |
| 9 | `fusion_lstm_2` → `fusion_bn_2` → `fusion_drop_2` | `LSTM(128, seq=False)` + `BN` + `Dropout(0.3)` | `(B, 128)` | Resumen de secuencia completa |
| 10 | `dense_features` | `Dense(128, relu)` | `(B, 128)` | Cabeza clasificadora conservada |
| 11 | `dropout` | `Dropout(0.4)` | `(B, 128)` | Regularización previa a clasificación |
| 12 | `softmax` | `Dense(N, softmax, use_bias=True, float32)` | `(B, N)` | Probabilidades y sesgos para `glosario.json` |
