# Guía de Validación Rápida (Quickstart): `013-bistream-mobilenet-lstm`

**Feature**: `013-bistream-mobilenet-lstm` | **Date**: 2026-12-30

## Prerrequisitos

- Entorno Python 3.11–3.13 con `002-modelo-lstm` instalado (`pip install -e ".[dev]"` en local, o `pip install --no-deps -e .` en Google Colab GPU).
- Para entrenamiento real: acceso a internet en la primera corrida para descargar pesos `ImageNet` de `MobileNetV3Small` (en pruebas unitarias se usa `backbone_weights=None`).
- Dataset `dataset_out/` generado por `vision_pipeline`.

---

## Escenario 1 — Suite automatizada (unidad, regresión, exportación TFLite y gráficos)

```powershell
cd 002-modelo-lstm
pytest
```

**Resultado esperado:**
- Pasan todas las pruebas nuevas (arquitectura bi-stream de dos entradas, `MobileNetV3Small`, compactación de keypoints `285` con referencia hombros+nariz, `forward_fill` + omisión `< 0.20`, conservación de cabeza `dense_features`/`softmax`, exportación `.keras` + `.tflite` `FP16` con discrepancia `<= 0.02` y generación de los 6 gráficos PNG) junto con las pruebas de regresión de k-fold, aumentación, caché y glosario.

---

## Escenario 2 — Validación rápida sin entrenar (`dry-run`)

```powershell
cd 002-modelo-lstm
python -m modelo_lstm train --config configs/train.json --dataset-root ../dataset_out --dry-run
```

**Resultado esperado:**
- Valida `image_size = [224, 224]`, descubre `dataset_out`, construye los pliegues sin fuga y confirma el plan de aumentación y caché sin errores.

---

## Escenario 3 — Hito temprano de convergencia en Colab GPU (1 pliegue)

```bash
cd /content/App_MIC_LSEC_con_SDD/002-modelo-lstm
python -m modelo_lstm train \
  --config configs/train.json \
  --dataset-root /content/dataset_out \
  --k-folds 3 \
  --solo-pliegue 0 \
  --epochs 10 \
  --batch-size 4
```

**Resultado esperado:**
- `val_loss` desciende claramente por debajo del azar uniforme ($\ln(325) \approx 5.7838$), sin colapso de modo (múltiples clases predichas únicas) y con pico de RAM dentro del presupuesto estable de Colab (`<= 7.3 GB`).

---

## Escenario 4 — Evaluación extendida, exportación TFLite y predicción

```powershell
cd 002-modelo-lstm
# 1. Evaluación OOF con métricas extendidas (estilo vision_pipeline) y 6 gráficos PNG
python -m modelo_lstm evaluate --model artifacts/<run>/best_model.keras --run-dir artifacts/<run> --dataset-root ../dataset_out

# 2. Exportación y validación dual (.keras -> .tflite FP16)
python -m modelo_lstm export-tflite --model artifacts/<run>/best_model.keras --output artifacts/<run>/best_model_fp16.tflite --dataset-root ../dataset_out

# 3. Validación de glosario e inferencia individual
python -m modelo_lstm validate-glossary --model artifacts/<run>/best_model.keras --glossary artifacts/<run>/glosario.json
python -m modelo_lstm predict --model artifacts/<run>/best_model.keras --glossary artifacts/<run>/glosario.json --sample <carpeta-muestra>
```

**Resultado esperado:**
- Se generan `metrics.json` (con `tp/fp/fn`, `macro`, `ponderado`, `indeterminados`, `cobertura_predicciones`, distribución de confianza y latencias `p50_ms`/`p95_ms`), `confusion_matrix.png` y los 6 gráficos en `artifacts/<run>/graficos/`.
- `best_model_fp16.tflite` se valida sobre muestras reales con discrepancia máxima `<= 0.02` frente a `best_model.keras` y coincidencia en la glosa predicha.
