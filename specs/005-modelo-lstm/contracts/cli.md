# Contrato de CLI — `modelo-lstm`

**Feature**: `005-modelo-lstm` | **Versión**: 1.0

Todos los comandos se ejecutan desde `002-modelo-lstm/` con el entorno virtual activado.

```text
python -m modelo_lstm <comando> [opciones]
```

Comandos: `train`, `evaluate`, `predict`, `validate-glossary`.

---

## `train`

Entrena el modelo, guarda checkpoints y actualiza el glosario.

```powershell
python -m modelo_lstm train --config configs/train.json
```

| Opción | Tipo | Default | Descripción |
|---|---|---|---|
| `--config` | path | `configs/train.json` | Configuración completa |
| `--dataset-root` | path | `dataset_out` | Raíz del dataset del 004 |
| `--variant` | str | `uniform` | Variante a usar (v1: solo `uniform`) |
| `--subsets` | lista | `lexical_level,fruits_subset` | Subsets separados por coma |
| `--seed` | int | `42` | Semilla |
| `--epochs` | int | `30` | Épocas |
| `--batch-size` | int | `8` | Tamaño de lote |
| `--max-frames` | int | `15` | 10–15 |
| `--output-dir` | path | `artifacts` | Directorio de salidas |
| `--run-name` | str | `lstm_cnn` | Nombre de la corrida |
| `--glossary-snapshots` | flag | off | Escribe el glosario por época |

**Salidas**: `artifacts/<run_id>/best_model.keras`, `history.csv`, `glosario.json`, `split.json`,
`run_config.json`, `metrics.json`.

**Códigos de salida**: `0` éxito; `2` configuración o dataset inválido; `3` error de entrenamiento.

---

## `evaluate`

Evalúa un modelo y calcula clasificación + BLEU.

```powershell
python -m modelo_lstm evaluate `
  --model artifacts/20261211_lstm_cnn/best_model.keras `
  --dataset-root dataset_out `
  --run-dir artifacts/20261211_lstm_cnn
```

| Opción | Tipo | Default | Descripción |
|---|---|---|---|
| `--model` | path | — | Modelo `.keras` (obligatorio) |
| `--run-dir` | path | — | Directorio con `split.json` y `glosario.json` |
| `--dataset-root` | path | `dataset_out` | Raíz del dataset |
| `--split` | str | `test` | `val` o `test` |
| `--contexts` | path | `null` | JSON `sample_id → context_id` |
| `--output` | path | `<run-dir>/metrics.json` | Archivo de métricas |

**Salidas**: `metrics.json`, `confusion_matrix.png`.

**Códigos de salida**: `0` éxito; `2` modelo/split inválido; `3` error de evaluación.

---

## `predict`

Predice una muestra individual.

```powershell
python -m modelo_lstm predict `
  --model artifacts/20261211_lstm_cnn/best_model.keras `
  --glossary artifacts/20261211_lstm_cnn/glosario.json `
  --sample dataset_out/lexical_level/comprar_comida/vb_000001
```

| Opción | Tipo | Default | Descripción |
|---|---|---|---|
| `--model` | path | — | Modelo `.keras` (obligatorio) |
| `--glossary` | path | — | `glosario.json` (obligatorio) |
| `--sample` | path | — | Carpeta de la muestra o `keypoints.json` |
| `--variant` | str | `uniform` | Variante |
| `--json` | flag | on | Salida JSON (por defecto) |

**Salida**: JSON conforme a `prediction.schema.json`.

**Códigos de salida**: `0` éxito; `2` muestra inválida; `3` error de inferencia.

---

## `validate-glossary`

Valida el glosario contra las clases del modelo.

```powershell
python -m modelo_lstm validate-glossary `
  --model artifacts/20261211_lstm_cnn/best_model.keras `
  --glossary artifacts/20261211_lstm_cnn/glosario.json
```

Comprueba: esquema, índices contiguos, nombres únicos, valores finitos y cobertura exacta de clases.

**Códigos de salida**: `0` válido; `2` inválido con detalle del problema.

---

## Variables de entorno

| Variable | Uso |
|---|---|
| `LSEC_DATASET_ROOT` | Override de `--dataset-root` |
| `TF_CPP_MIN_LOG_LEVEL` | Nivel de logs de TensorFlow |
