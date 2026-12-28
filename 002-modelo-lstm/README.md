# modelo-lstm

Modelo híbrido `ConvLSTM2D → CNN → softmax` para interpretar señas LSEC a partir del dataset
filtrado por `vision_pipeline` (feature 004).

## Qué hace

- Consume `dataset_augmented/` (splits `entrenamiento`/`validacion`/`prueba` con cualquier variante de extracción o aumentación) o `dataset_out/`, manteniendo su ejecución independiente de `vision_pipeline`.
- Entrena una red recurrente convolucional con dos ramas, una CNN refinadora y salida softmax.
- Mantiene `glosario.json` con `index`, `name` y `value` aprendido durante el entrenamiento.
- Evalúa con accuracy, precisión, recall, macro-F1, top-3, matriz de confusión y
  **BLEU-1 a BLEU-4** por muestra y por contexto.
- Expone una CLI con `train`, `evaluate`, `predict` y `validate-glossary`.

## Requisitos

- Python 3.11–3.13 (probado con TensorFlow 2.22 sobre Python 3.13).
- Dataset `dataset_out/` generado por el pipeline 004.

## Instalación

```powershell
cd 002-modelo-lstm
# En Windows conviene crear el venv en una ruta corta: TensorFlow excede el
# límite de 260 caracteres si el entorno queda muy profundo.
python -m venv C:\Users\<usuario>\.venvs\lsec-ml
C:\Users\<usuario>\.venvs\lsec-ml\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Si tu instalación de Windows tiene rutas largas habilitadas, un `.venv` local también funciona.
Con Python 3.11/3.12 usa `py -3.12 -m venv ...` en lugar de `python -m venv`.

## Uso

```powershell
python -m modelo_lstm train --config configs/train.json
python -m modelo_lstm evaluate --model artifacts/<run>/best_model.keras --run-dir artifacts/<run>
python -m modelo_lstm predict --model artifacts/<run>/best_model.keras --glossary artifacts/<run>/glosario.json --sample <carpeta-muestra>
python -m modelo_lstm validate-glossary --model artifacts/<run>/best_model.keras --glossary artifacts/<run>/glosario.json
```

Ver `specs/005-modelo-lstm/quickstart.md` para el flujo completo.

## Estructura

```text
src/modelo_lstm/
├── config.py         # validación de configuración
├── dataset.py        # descubrimiento, entidades y splits
├── preprocessing.py  # imagen + heatmaps de landmarks
├── sequences.py      # padding/truncado
├── glossary.py       # glosario JSON
├── bleu.py           # BLEU-1..4
├── model.py          # ConvLSTM2D + CNN + softmax
├── train.py          # entrenamiento
├── evaluate.py       # métricas y matriz de confusión
├── predict.py        # inferencia
└── cli.py            # comandos
```

## Rendimiento en CPU

El paquete fija `TF_ENABLE_ONEDNN_OPTS=0` antes de importar TensorFlow. En Windows,
la ruta oneDNN de `ConvLSTM2D` resultó ~30 veces más lenta (339 s vs 11 s por muestra
de 10×64×64 en la prueba de referencia). Si tu entorno no tiene ese problema puedes
exportar `TF_ENABLE_ONEDNN_OPTS=1`. Para el dataset real se recomienda GPU.

Medición de referencia con 64×64, 10 frames y CPU: la primera inferencia tarda ~10 s
(incluye trazado del grafo) y las siguientes ~1.1–1.3 s. A 128×128 el costo por
inferencia crece aproximadamente 4×, por lo que el criterio de < 2 s se cumple en
estado estable a 64×64 y requiere GPU a 128×128.

Reproducibilidad verificada con `scripts/check_reproducibility.py`: dos
entrenamientos con semilla 42 dieron `delta_macro_f1 = 0.000000` y una diferencia
máxima en los valores del glosario de `5.8e-11` (redondeo de punto flotante).

## Limitaciones

- No exporta a TFLite/ONNX en v1.
- BLEU-1 es el criterio principal con etiquetas de una palabra; BLEU-2..4 cobran sentido con el
  interpretador a oración.
