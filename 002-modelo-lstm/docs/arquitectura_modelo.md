# Arquitectura por capas del modelo `lstm_cnn_lsec`

Documentación técnica de la red neuronal híbrida definida en [model.py](../src/modelo_lstm/model.py) (`build_model`) y de la preparación del tensor de entrada en [preprocessing.py](../src/modelo_lstm/preprocessing.py) y [sequences.py](../src/modelo_lstm/sequences.py).

---

## 1. Visión general

El modelo `lstm_cnn_lsec` es una red híbrida **espacio-temporal de doble rama** con estructura:

$$\text{Entrada 4 canales } (T, H, W, 4) \longrightarrow \text{Doble rama } \texttt{ConvLSTM2D} \longrightarrow \text{Fusión} \longrightarrow \text{CNN refinadora} \longrightarrow \text{Clasificador denso } \texttt{softmax}$$

- **Objetivo**: clasificar secuencias delimitadas de señas LSEC en `N` glosas (`n_classes`), combinando en un mismo tensor la apariencia visual en escala de grises y los mapas de calor (*heatmaps*) de los keypoints de MediaPipe.
- **Dimensiones parametrizables**:
  - `B`: tamaño del lote (`batch_size`, `4` por defecto en `configs/train.json`).
  - `T`: pasos temporales (`max_frames`, `15` por defecto, rango `10..15`).
  - `H × W`: resolución espacial (`image_size`, `128 × 128` por defecto, mínimo `64 × 64`).
  - `N`: número de clases activas (`n_classes`, p. ej. `325` en el `dataset_out` de referencia).
- **Total de parámetros (para `T=15`, `H=W=128`, `N=325`)**: **450,853** (~1.72 MB en `float32`), de los cuales **450,437** son entrenables y **416** son no entrenables (medias y varianzas móviles de `BatchNormalization`).

---

## 2. Composición del tensor de entrada `(B, T, H, W, 4)`

Cada frame de la secuencia se transforma en un tensor `float32` normalizado en `[0.0, 1.0]` con **4 canales** ([preprocessing.py](../src/modelo_lstm/preprocessing.py)):

| Canal | Origen | Descripción |
|---:|---|---|
| `0` | Keyframe (`uint8` → `float32 / 255`) | Imagen del cuadro en escala de grises redimensionada a `H × W`. |
| `1` | Heatmap `pose` | Mapa de calor gaussiano (`sigma = 2.0`, círculos de radio `2` ponderados por `visibility`) de los **15 puntos** LSEC de torso/cabeza/brazos. |
| `2` | Heatmap `left_hand` | Mapa de calor gaussiano de los **21 puntos** de la mano izquierda. |
| `3` | Heatmap `right_hand` | Mapa de calor gaussiano de los **21 puntos** de la mano derecha. |

```mermaid
flowchart LR
    IMG["Keyframe gris (H, W, 1)"] --> CAT["Concatenación de canales"]
    KP_P["Keypoints pose (15 pts) -> GaussianBlur"] --> CAT
    KP_L["Keypoints left_hand (21 pts) -> GaussianBlur"] --> CAT
    KP_R["Keypoints right_hand (21 pts) -> GaussianBlur"] --> CAT
    CAT --> SEQ["Secuencia temporal (T, H, W, 4)"]
```

*(Nota: los 26 puntos faciales LSEC se conservan al leer `dataset_out` por consistencia con `holistic_lsec.json`, pero la entrada actual del modelo utiliza los 4 canales anteriores).*

---

## 3. Diagrama de arquitectura completa

```mermaid
flowchart TD
    IN["frames (InputLayer)<br/>Salida: (B, T, H, W, 4)"]

    subgraph RAMA_A["Rama A — Alta capacidad (32 -> 64 filtros)"]
        A1["branch_a_convlstm_1 (ConvLSTM2D)<br/>32 filtros 3x3 | tanh / sigmoid<br/>Salida: (B, T, H, W, 32)"]
        A2["branch_a_bn_1 (TimeDistributed BN)<br/>Salida: (B, T, H, W, 32)"]
        A3["branch_a_drop_1 (Dropout 0.2)<br/>Salida: (B, T, H, W, 32)"]
        A4["branch_a_convlstm_2 (ConvLSTM2D)<br/>64 filtros 3x3 | tanh / sigmoid<br/>Salida: (B, H, W, 64)"]
        A5["branch_a_bn_2 (BatchNormalization)<br/>Salida: (B, H, W, 64)"]
        A1 --> A2 --> A3 --> A4 --> A5
    end

    subgraph RAMA_B["Rama B — Compacta (16 -> 32 filtros)"]
        B1["branch_b_convlstm_1 (ConvLSTM2D)<br/>16 filtros 3x3 | tanh / sigmoid<br/>Salida: (B, T, H, W, 16)"]
        B2["branch_b_bn_1 (TimeDistributed BN)<br/>Salida: (B, T, H, W, 16)"]
        B3["branch_b_drop_1 (Dropout 0.2)<br/>Salida: (B, T, H, W, 16)"]
        B4["branch_b_convlstm_2 (ConvLSTM2D)<br/>32 filtros 3x3 | tanh / sigmoid<br/>Salida: (B, H, W, 32)"]
        B5["branch_b_bn_2 (BatchNormalization)<br/>Salida: (B, H, W, 32)"]
        B1 --> B2 --> B3 --> B4 --> B5
    end

    IN --> A1
    IN --> B1

    CONC["branches (Concatenate)<br/>Salida: (B, H, W, 96)"]
    A5 --> CONC
    B5 --> CONC

    subgraph CNN["Bloque CNN refinador espacial"]
        C1["cnn_refine_1 (Conv2D)<br/>64 filtros 3x3 | relu<br/>Salida: (B, H, W, 64)"]
        C2["cnn_bn_1 (BatchNormalization)<br/>Salida: (B, H, W, 64)"]
        C3["cnn_refine_2 (Conv2D)<br/>32 filtros 3x3 | relu<br/>Salida: (B, H, W, 32)"]
        C4["gap (GlobalAveragePooling2D)<br/>Salida: (B, 32)"]
        C1 --> C2 --> C3 --> C4
    end

    CONC --> C1

    subgraph CLF["Cabeza de clasificación"]
        D1["dense_features (Dense)<br/>128 neuronas | relu<br/>Salida: (B, 128)"]
        D2["dropout (Dropout 0.4)<br/>Salida: (B, 128)"]
        OUT["softmax (Dense float32)<br/>N neuronas | softmax<br/>Salida: (B, N)"]
        D1 --> D2 --> OUT
    end

    C4 --> D1
```

---

## 4. Tabla detallada por capa (dimensiones, neuronas/filtros, activaciones y parámetros)

Dimensiones evaluadas para la configuración de referencia (`T = 15`, `H = 128`, `W = 128`, `N = 325`):

| # | Capa (`name`) | Tipo | Entrada | Salida | Filtros / Neuronas | Activación | Parámetros |
|---:|---|---|---|---|---|---|---:|
| 1 | `frames` | `InputLayer` | `(B, 15, 128, 128, 4)` | `(B, 15, 128, 128, 4)` | 4 canales | — | 0 |
| 2 | `branch_a_convlstm_1` | `ConvLSTM2D` (`3×3`, `same`, `return_sequences=True`) | `(B, 15, 128, 128, 4)` | `(B, 15, 128, 128, 32)` | 32 filtros (4 compuertas) | `tanh` / rec. `sigmoid` | 41,600 |
| 3 | `branch_a_bn_1` | `TimeDistributed(BatchNormalization)` | `(B, 15, 128, 128, 32)` | `(B, 15, 128, 128, 32)` | 32 canales | — | 128 |
| 4 | `branch_a_drop_1` | `Dropout (rate=0.2)` | `(B, 15, 128, 128, 32)` | `(B, 15, 128, 128, 32)` | — | — | 0 |
| 5 | `branch_a_convlstm_2` | `ConvLSTM2D` (`3×3`, `same`, `return_sequences=False`) | `(B, 15, 128, 128, 32)` | `(B, 128, 128, 64)` | 64 filtros (4 compuertas) | `tanh` / rec. `sigmoid` | 221,440 |
| 6 | `branch_a_bn_2` | `BatchNormalization` | `(B, 128, 128, 64)` | `(B, 128, 128, 64)` | 64 canales | — | 256 |
| 7 | `branch_b_convlstm_1` | `ConvLSTM2D` (`3×3`, `same`, `return_sequences=True`) | `(B, 15, 128, 128, 4)` | `(B, 15, 128, 128, 16)` | 16 filtros (4 compuertas) | `tanh` / rec. `sigmoid` | 11,584 |
| 8 | `branch_b_bn_1` | `TimeDistributed(BatchNormalization)` | `(B, 15, 128, 128, 16)` | `(B, 15, 128, 128, 16)` | 16 canales | — | 64 |
| 9 | `branch_b_drop_1` | `Dropout (rate=0.2)` | `(B, 15, 128, 128, 16)` | `(B, 15, 128, 128, 16)` | — | — | 0 |
| 10 | `branch_b_convlstm_2` | `ConvLSTM2D` (`3×3`, `same`, `return_sequences=False`) | `(B, 15, 128, 128, 16)` | `(B, 128, 128, 32)` | 32 filtros (4 compuertas) | `tanh` / rec. `sigmoid` | 55,424 |
| 11 | `branch_b_bn_2` | `BatchNormalization` | `(B, 128, 128, 32)` | `(B, 128, 128, 32)` | 32 canales | — | 128 |
| 12 | `branches` | `Concatenate (axis=-1)` | `(B, 128, 128, 64)` + `(B, 128, 128, 32)` | `(B, 128, 128, 96)` | 96 canales | — | 0 |
| 13 | `cnn_refine_1` | `Conv2D` (`3×3`, `same`) | `(B, 128, 128, 96)` | `(B, 128, 128, 64)` | 64 filtros | `relu` | 55,360 |
| 14 | `cnn_bn_1` | `BatchNormalization` | `(B, 128, 128, 64)` | `(B, 128, 128, 64)` | 64 canales | — | 256 |
| 15 | `cnn_refine_2` | `Conv2D` (`3×3`, `same`) | `(B, 128, 128, 64)` | `(B, 128, 128, 32)` | 32 filtros | `relu` | 18,464 |
| 16 | `gap` | `GlobalAveragePooling2D` | `(B, 128, 128, 32)` | `(B, 32)` | 32 valores | — | 0 |
| 17 | `dense_features` | `Dense` | `(B, 32)` | `(B, 128)` | 128 neuronas | `relu` | 4,224 |
| 18 | `dropout` | `Dropout (rate=0.4)` | `(B, 128)` | `(B, 128)` | — | — | 0 |
| 19 | `softmax` | `Dense` (`use_bias=True`, `dtype="float32"`) | `(B, 128)` | `(B, 325)` | `N` neuronas (`325`) | `softmax` | 41,925 |

> **Nota sobre la capa final (`softmax`)**: su número de parámetros depende directamente del vocabulario activo `N` según la fórmula `(128 + 1) × N = 129 × N`. Para `N = 325`, aporta `41,925` parámetros. Además, los sesgos (`bias`) aprendidos en esta capa alimentan el campo `value` de `glosario.json`.

---

## 5. Explicación detallada de cada bloque y capa

### 5.1 Entrada (`frames`)
Recibe un lote de secuencias de forma `(B, T, H, W, 4)`. No tiene pesos entrenables; define el contrato espacial y temporal del grafo.

### 5.2 Doble rama recurrente convolucional (`branch_a` y `branch_b`)
Ambas ramas reciben la misma entrada `frames` en paralelo, pero con distinta capacidad de filtros (`32 → 64` en Rama A frente a `16 → 32` en Rama B) para capturar dinámicas espacio-temporales a dos niveles de riqueza representacional:

1. **`ConvLSTM2D` capa 1 (`branch_a_convlstm_1`, `branch_b_convlstm_1`)**:
   - Sustituye las multiplicaciones matriciales de una LSTM clásica por convoluciones 2D de kernel `3×3` con `padding="same"`, preservando la geometría espacial `(H, W)` a lo largo del tiempo.
   - `return_sequences=True`: entrega un mapa de activaciones para cada uno de los `T` frames (`(B, T, H, W, F)`).
   - **Activaciones**: `activation="tanh"` (acotada en `[-1, 1]`, estable en `mixed_float16`) para el estado candidato/salida y `recurrent_activation="sigmoid"` para las compuertas de entrada (*input*), olvido (*forget*) y salida (*output*).
   - `unroll`: se desactiva automáticamente en GPU (`unroll=False`) para evitar picos de RAM durante el trazado del grafo, y se activa en CPU (`unroll=True`) para acelerar secuencias cortas.
   - **Fórmula de parámetros**: $4 \times [(k_h \cdot k_w \cdot C_{\text{in}} + k_h \cdot k_w \cdot F) + 1] \times F$.
2. **`TimeDistributed(BatchNormalization)` (`branch_a_bn_1`, `branch_b_bn_1`)**:
   - Normaliza cada canal de forma independiente manteniendo la dimensión temporal `T` para estabilizar las distribuciones de activaciones antes de la segunda capa recurrente.
3. **`Dropout(0.2)` (`branch_a_drop_1`, `branch_b_drop_1`)**:
   - Apaga aleatoriamente el 20 % de las activaciones durante entrenamiento para reducir el sobreajuste entre las dos etapas `ConvLSTM2D`.
4. **`ConvLSTM2D` capa 2 (`branch_a_convlstm_2`, `branch_b_convlstm_2`)**:
   - `return_sequences=False`: colapsa la dimensión temporal `T` devolviendo únicamente el estado final resumido `(B, H, W, F_b)` tras haber procesado toda la trayectoria de la seña.
5. **`BatchNormalization` (`branch_a_bn_2`, `branch_b_bn_2`)**:
   - Re-escala el mapa espacial final de cada rama antes de fusionarlas.

### 5.3 Fusión de ramas (`branches`)
- **`Concatenate(axis=-1)`**: concatena los 64 canales de `branch_a` con los 32 canales de `branch_b` en un único mapa espacial de **96 canales** `(B, H, W, 96)`.

### 5.4 Bloque CNN refinador espacial (`cnn_refine_1`, `cnn_bn_1`, `cnn_refine_2`, `gap`)
Procesa el resumen espacio-temporal fusionado como una imagen multicanal 2D:
1. **`cnn_refine_1` (`Conv2D`, 64 filtros `3×3`, `relu`)**: combina características provenientes de ambas ramas reduciendo de 96 a 64 canales.
2. **`cnn_bn_1` (`BatchNormalization`)**: normaliza los 64 canales intermedios.
3. **`cnn_refine_2` (`Conv2D`, 32 filtros `3×3`, `relu`)**: comprime la representación espacial a 32 mapas de características.
4. **`gap` (`GlobalAveragePooling2D`)**: promedia espacialmente cada uno de los 32 mapas `(H × W)` en un único escalar, pasando de `(B, H, W, 32)` a un vector compacto `(B, 32)` invariante a la resolución espacial y sin añadir parámetros (evita el sobreajuste de un `Flatten` gigante).

### 5.5 Cabeza de clasificación (`dense_features`, `dropout`, `softmax`)
1. **`dense_features` (`Dense`, 128 neuronas, `relu`)**: proyecta el vector de 32 características a un espacio latente no lineal de 128 dimensiones.
2. **`dropout` (`Dropout(0.4)`)**: regularización fuerte (40 %) antes de la capa de salida, crítica dado el bajo número de videos originales por clase.
3. **`softmax` (`Dense`, `N` neuronas, `softmax`, `dtype="float32"`)**: produce la distribución de probabilidad sobre las `N` glosas del vocabulario ($\sum_{i=1}^{N} p_i = 1$). El vector de sesgos (`bias`) de esta capa se exporta a `glosario.json`.

---

## 6. Compilación y entrenamiento

Configuración definida en [model.py](../src/modelo_lstm/model.py) y [train.py](../src/modelo_lstm/train.py):

| Componente | Configuración |
|---|---|
| **Optimizador** | `Adam(learning_rate=config.learning_rate, clipnorm=1.0)` (`1e-3` por defecto; `clipnorm=1.0` estabiliza gradientes recurrentes) |
| **Función de pérdida** | `SparseCategoricalCrossentropy` (etiquetas enteras `0 .. N-1`) |
| **Precisión numérica** | `mixed_float16` automático en GPU (con `softmax` en `float32`); `float32` en CPU |
| **Regularización de entrenamiento** | `Dropout(0.2)` en ramas, `Dropout(0.4)` en cabeza densa, `BatchNormalization`, `ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6)` y `EarlyStopping(monitor="val_loss", patience=10)` |
| **Criterio de selección de checkpoint** | Mejor `val_macro_f1` calculado sobre las clases presentes en validación del pliegue |
