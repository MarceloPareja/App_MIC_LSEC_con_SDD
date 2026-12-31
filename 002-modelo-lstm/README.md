# modelo-lstm

Modelo **bi-stream `MobileNetV3Small (ImageNet) + Keypoints + LSTM → softmax`** para interpretar señas LSEC directamente a partir de `dataset_out/` generado por `vision_pipeline`.

## Qué hace

- Recibe **dos entradas separadas y alineadas temporalmente**:
  1. `frames`: secuencia de keyframes `224×224×3` procesada mediante `MobileNetV3Small` preentrenado en ImageNet (congelado inicialmente por defecto, con *fine-tuning* parcial configurable) + capa `LSTM`.
  2. `keypoints`: secuencia de vectores compactados de `285` valores (`57` puntos LSEC de `pose`, `left_hand` y `right_hand` × `[x_norm, y_norm, z_norm, visibilidad, mascara]`, normalizados respecto al centro anatómico de hombros + nariz y escala entre hombros), aplicando `forward_fill` por defecto u omitiendo puntos sin historial con confianza `< 0.20`.
- Fusiona ambas ramas y las procesa con capas `LSTM`, `BatchNormalization` y `Dropout` antes de la **cabeza clasificadora conservada** (`dense_features → dropout → softmax` en `float32` con sesgos para `glosario.json`).
- Entrena con **validación cruzada k-fold** (`k = 3` o `4`, agrupada por video original y estratificada sin fuga), **aumentación dirigida on-the-fly** (5 técnicas sin espejado) y **caché base LRU en RAM** (`uint8` 1 canal + keypoints).
- Soporta **despliegue dual** para la arquitectura cliente-servidor con respaldo local:
  - **Nube:** `best_model.keras`
  - **Respaldo local móvil:** `best_model_fp16.tflite` (cuantización `FP16`, validado contra `.keras` con discrepancia `<= 0.02` y latencias `p50_ms`/`p95_ms`).
- Evalúa predicciones OOF generando `metrics.json` con estadísticas extendidas estilo `vision_pipeline` (`tp`/`fp`/`fn`, `macro`, `ponderado`, `indeterminados`, `cobertura_predicciones`, distribución de confianza, latencia, BLEU-1..4), `confusion_matrix.png` y 6 gráficos PNG en `graficos/`.

## Requisitos

- Python 3.11–3.13 (probado con TensorFlow 2.22).
- Dataset `dataset_out/` generado por `vision_pipeline`.

## Instalación

### Local (Windows)

```powershell
cd 002-modelo-lstm
python -m venv .venv-lstm
.\.venv-lstm\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### Google Colab (GPU)

```bash
git clone <url-del-repo> /content/App_MIC_LSEC_con_SDD
cd /content/App_MIC_LSEC_con_SDD/002-modelo-lstm
pip install --no-deps -e .
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

## Uso

```powershell
# Entrenamiento k-fold directamente sobre dataset_out (224x224, MobileNetV3Small ImageNet)
python -m modelo_lstm train --config configs/train.json --dataset-root ../dataset_out --k-folds 3

# Hito temprano de 1 pliegue en Colab GPU
python -m modelo_lstm train --config configs/train.json --dataset-root /content/dataset_out --k-folds 3 --solo-pliegue 0 --epochs 10 --batch-size 4

# Validación rápida sin entrenar
python -m modelo_lstm train --config configs/train.json --dataset-root ../dataset_out --dry-run

# Evaluación OOF (metrics.json extendido + confusion_matrix.png + 6 gráficos en graficos/)
python -m modelo_lstm evaluate --model artifacts/<run>/best_model.keras --run-dir artifacts/<run> --dataset-root ../dataset_out

# Exportación dual a TFLite FP16 para respaldo local móvil
python -m modelo_lstm export-tflite --model artifacts/<run>/best_model.keras --output artifacts/<run>/best_model_fp16.tflite

# Inferencia (.keras o .tflite) y validación de glosario
python -m modelo_lstm predict --model artifacts/<run>/best_model.keras --glossary artifacts/<run>/glosario.json --sample <carpeta-muestra>
python -m modelo_lstm validate-glossary --model artifacts/<run>/best_model.keras --glossary artifacts/<run>/glosario.json

# Probador visual de aumentación on-the-fly (modo directo o modo catálogo)
python -m modelo_lstm augmentation-tester --frames-dir ../dataset_out/<subset>/<clase>/<variante>/frames --keypoints ../dataset_out/<subset>/<clase>/<variante>/keypoints.json --seed 42
python -m modelo_lstm.augmentation_tester --dataset-root ../dataset_out --sample-id <sample_id> --config configs/train.json --seed 42
```

## Probador visual de aumentación (`augmentation_tester`)

- Selecciona automáticamente el frame con mayor confianza promedio sobre los **83 puntos LSEC** (`pose`, `face`, `left_hand`, `right_hand`, desempate por menor índice) y lo preprocesa al mismo formato del entrenamiento (`224×224` escala de grises).
- Consume exactamente las mismas transformaciones registradas en `modelo_lstm.aumentacion.REGISTRO_TECNICAS`:
  - `imagen_y_keypoints` (`rotacion_ligera`, `traslacion`, `escala`, `ruido_gaussiano`): guarda `<tecnica>_frame.png` y `<tecnica>_comparacion.png` (lado a lado: frame aumentado + keypoints sobre fondo blanco).
  - `solo_imagen` (`cambio_contraste`): guarda únicamente `<tecnica>_frame.png` (**sin** gráfico de keypoints).
  - `solo_keypoints` (futuras técnicas): guarda `<tecnica>_keypoints.png` sobre fondo blanco sin frame.
- Para incorporar una transformación nueva, basta registrarla una única vez mediante `registrar_tecnica(DefinicionTecnica(...))` en `src/modelo_lstm/aumentacion.py`; tanto el entrenamiento *on-the-fly* como `augmentation_tester` la consumirán automáticamente.
- Las salidas se escriben por defecto en `out/augmentation_tester/<sample_id>/` (ignorado por Git) junto con `resumen_aumentacion.json`.

Ver [docs/arquitectura_modelo.md](docs/arquitectura_modelo.md), `specs/013-bistream-mobilenet-lstm/quickstart.md` y `specs/014-augmentation-tester/quickstart.md` para detalles de arquitectura y escenarios de validación.
