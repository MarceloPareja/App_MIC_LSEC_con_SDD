# Quickstart — Modelo LSTM–CNN

**Feature**: `005-modelo-lstm`

Guía ejecutable para validar la funcionalidad de punta a punta.

---

## 1. Requisitos

- Python 3.11–3.13 (probado con TensorFlow 2.22 en Python 3.13).
- Dataset `dataset_out/` generado por el pipeline 004.
- ~8 GB de RAM recomendados; GPU opcional.

## 2. Crear el entorno

```powershell
cd 002-modelo-lstm
# Ruta corta para evitar el límite de 260 caracteres de Windows con TensorFlow.
python -m venv C:\Users\<usuario>\.venvs\lsec-ml
C:\Users\<usuario>\.venvs\lsec-ml\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## 3. Configurar la corrida

Editar `configs/train.json`:

```json
{
  "dataset_root": "../dataset_out",
  "variant": "uniform",
  "subsets": ["lexical_level", "fruits_subset"],
  "max_frames": 15,
  "image_size": [128, 128],
  "batch_size": 8,
  "epochs": 30,
  "learning_rate": 0.001,
  "seed": 42,
  "class_weight": true,
  "glossary_snapshots": false,
  "output_dir": "artifacts",
  "run_name": "lstm_cnn"
}
```

## 4. Validar el dataset antes de entrenar

```powershell
python -m modelo_lstm train --config configs/train.json --dry-run
```

Debe reportar cuántas muestras se descubrieron y cuántas se omitieron por errores.

## 5. Entrenar

```powershell
python -m modelo_lstm train --config configs/train.json
```

Salida esperada:

```text
artifacts/20261211-120000_lstm_cnn/
├── best_model.keras
├── history.csv
├── glosario.json
├── split.json
├── run_config.json
└── metrics.json
```

Verificar el glosario:

```powershell
python -m modelo_lstm validate-glossary `
  --model artifacts/20261211-120000_lstm_cnn/best_model.keras `
  --glossary artifacts/20261211-120000_lstm_cnn/glosario.json
```

Debe terminar con `Glosario válido: N palabras`.

## 6. Evaluar con precisión y BLEU

```powershell
python -m modelo_lstm evaluate `
  --model artifacts/20261211-120000_lstm_cnn/best_model.keras `
  --run-dir artifacts/20261211-120000_lstm_cnn `
  --dataset-root ../dataset_out `
  --split test
```

Revisar `metrics.json`:

- `classification.accuracy`, `precision_macro`, `f1_macro`, `top3_accuracy`.
- `bleu.corpus.bleu_1..4`.
- `bleu.per_context` (por `subset` o `contexts.json`).
- `per_class_bleu`.

## 7. BLEU contextual opcional

Crear `contexts.json`:

```json
{
  "vb_000001": "compras",
  "vb_000002": "compras",
  "fruit_manzana_001": "frutas"
}
```

Y ejecutar:

```powershell
python -m modelo_lstm evaluate ... --contexts contexts.json
```

Sin `--contexts`, el BLEU contextual se agrupa por `subset` y se declara
`context_source = "subset"`.

## 8. Predecir una muestra

```powershell
python -m modelo_lstm predict `
  --model artifacts/20261211-120000_lstm_cnn/best_model.keras `
  --glossary artifacts/20261211-120000_lstm_cnn/glosario.json `
  --sample ../dataset_out/lexical_level/comprar_comida/vb_000001
```

Salida esperada (JSON):

```json
{
  "schema_version": "1.0",
  "sample_id": "vb_000001",
  "predicted": { "index": 3, "name": "comprar_comida", "value": -0.0421 },
  "probability": 0.87,
  "top3": [
    { "index": 3, "name": "comprar_comida", "probability": 0.87 },
    { "index": 7, "name": "pedir_ayuda", "probability": 0.09 },
    { "index": 1, "name": "gasolina", "probability": 0.02 }
  ],
  "model": "best_model.keras",
  "glossary": "glosario.json"
}
```

## 9. Pruebas

```powershell
pytest
```

- Pruebas unitarias sin TensorFlow: config, dataset, preprocessing, sequences, glossary, BLEU.
- Pruebas con TensorFlow: formas del modelo y softmax (se omiten si no está instalado).
- Smoke: fixture sintético, 1 época, artefactos y glosario.

## 10. Criterios de aceptación rápidos

| Criterio | Cómo verificarlo |
|---|---|
| SC-001 | Existen los 7 artefactos de la corrida |
| SC-002 | `validate-glossary` reporta 100 % de clases |
| SC-003 | Ningún `sample_id` repetido en `split.json` |
| SC-004 | Repetir `train` con misma semilla y comparar macro-F1 |
| SC-005 | `metrics.json` → `classification.f1_macro >= 0.70` |
| SC-006 | `metrics.json` → `bleu.corpus.bleu_1 >= 0.75` y `bleu_4 >= 0.40` |
| SC-007 | `predict` individual < 2 s en estado estable a 64×64 (la primera llamada incluye trazado del grafo) |
| SC-008 | Una muestra corrupta no aborta la corrida |

## 11. Problemas comunes

- **TensorFlow no instala**: usar Python 3.12 y `pip install tensorflow`.
- **`dataset_out` no existe**: generar el dataset con el pipeline 004 o usar
  `python -m modelo_lstm train --dataset-root <ruta>`.
- **Memoria insuficiente**: bajar `batch_size` o `image_size`.
- **Clases con muy pocas muestras**: revisar advertencias de `split.json`; macro-F1 puede ser
  inestable.
- **BLEU-4 bajo**: esperado con etiquetas de una palabra; usar BLEU-1 como criterio principal.
