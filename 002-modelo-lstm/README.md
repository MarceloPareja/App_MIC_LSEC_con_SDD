# modelo-lstm

Modelo híbrido `ConvLSTM2D → CNN → softmax` para interpretar señas LSEC directamente a partir de
`dataset_out/` generado por `vision_pipeline` (feature 004/011).

## Qué hace

- Consume directamente `dataset_out/` (vía `index.csv` o recorrido de carpetas, aceptando muestras
  `ok` y `partial`), manteniendo compatibilidad con `dataset_augmented/` y ejecución independiente de
  `vision_pipeline`.
- Entrena con **validación cruzada k-fold** (`k = 3` o `k = 4`, agrupada por video original y
  estratificada por clase, mínimo 2 videos por clase) sin fuga de datos.
- Aplica **aumentación dirigida on-the-fly** solo en entrenamiento a partir de un pool aleatorio de
  5 técnicas sincronizadas entre keyframes y keypoints (`rotacion_ligera`, `traslacion`, `escala`,
  `ruido_gaussiano` y `cambio_contraste`; `espejado_horizontal` excluido), completando cada clase
  hasta `objetivo_por_clase` (4 por defecto) sin escribir archivos en disco.
- Optimiza memoria y tiempo: caché en RAM de datos base (`uint8` + keypoints con límite LRU),
  barajado en Python sin buffer gigante en `tf.data` y **una sola pasada de validación por época**.
- Publica el modelo final y `glosario.json` del pliegue con mejor `macro-F1`, junto con
  `pliegues.json`, `predicciones_oof.json` y `reporte_kfold.json` (métricas por pliegue, media,
  desviación estándar, OOF, duración por época y pico de RAM).
- Evalúa sobre predicciones fuera de pliegue (`oof`) con accuracy, precisión, recall, macro-F1,
  top-3, matriz de confusión y **BLEU-1 a BLEU-4**.

## Requisitos

- Python 3.11–3.13 (probado con TensorFlow 2.22).
- Dataset `dataset_out/` generado por `vision_pipeline`.

## Instalación

### Local (Windows)

```powershell
cd 002-modelo-lstm
python -m venv C:\Users\<usuario>\.venvs\lsec-ml
C:\Users\<usuario>\.venvs\lsec-ml\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### Google Colab (GPU)

```bash
git clone <url-del-repo> /content/App_MIC_LSEC_con_SDD
cd /content/App_MIC_LSEC_con_SDD/002-modelo-lstm
# Usar --no-deps para conservar el TensorFlow con CUDA preinstalado de Colab
pip install --no-deps -e .
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

Mantén `dataset_out` en el disco local de Colab (`/content/dataset_out`) durante el entrenamiento
y guarda los artefactos en Drive al terminar (o mediante `--output-dir`).

## Uso

```powershell
# Entrenamiento k-fold directamente sobre dataset_out
python -m modelo_lstm train --config configs/train.json --dataset-root ../dataset_out --k-folds 3

# Entrenar solo un pliegue (útil para benchmark de rendimiento en Colab GPU)
python -m modelo_lstm train --config configs/train.json --dataset-root /content/dataset_out --k-folds 3 --solo-pliegue 0 --epochs 3 --batch-size 4

# Validación rápida sin entrenar
python -m modelo_lstm train --config configs/train.json --dataset-root ../dataset_out --dry-run

# Evaluación sobre predicciones fuera de pliegue (OOF)
python -m modelo_lstm evaluate --model artifacts/<run>/best_model.keras --run-dir artifacts/<run> --dataset-root ../dataset_out

# Inferencia y validación de glosario
python -m modelo_lstm predict --model artifacts/<run>/best_model.keras --glossary artifacts/<run>/glosario.json --sample <carpeta-muestra>
python -m modelo_lstm validate-glossary --model artifacts/<run>/best_model.keras --glossary artifacts/<run>/glosario.json
```

Ver `specs/012-optimizacion-lstm-kfold/quickstart.md` para los escenarios de validación completos.

## Estructura

```text
src/modelo_lstm/
├── config.py         # validación de configuración (k_folds, aumentación, caché)
├── dataset.py        # descubrimiento dataset_out/index.csv y particionado k-fold sin fuga
├── cache.py          # caché base en memoria (uint8 + keypoints) con política LRU
├── aumentacion.py    # pool aleatorio de 5 técnicas sincronizadas + plan dirigido por época
├── preprocessing.py  # imagen + heatmaps de landmarks
├── sequences.py      # padding/truncado determinista desde disco o memoria
├── glossary.py       # glosario JSON
├── bleu.py           # BLEU-1..4
├── model.py          # ConvLSTM2D + CNN + softmax (con learning_rate configurable)
├── train.py          # bucle k-fold, validación única por época, OOF y reporte_kfold.json
├── evaluate.py       # métricas OOF (y compatibilidad legacy) + matriz de confusión
├── predict.py        # inferencia
└── cli.py            # comandos train, evaluate, predict, validate-glossary
```

## Rendimiento

- El paquete fija `TF_ENABLE_ONEDNN_OPTS=0` antes de importar TensorFlow para evitar la degradación
  de `ConvLSTM2D` en CPU Windows (no afecta a GPU en Google Colab).
- Cada corrida registra `duracion_seg` por época en `pliegue_<i>/history.csv`,
  `duracion_epocas_seg` por pliegue y `pico_ram_mb` en `reporte_kfold.json` para facilitar
  comparaciones reproducibles en Colab GPU.
