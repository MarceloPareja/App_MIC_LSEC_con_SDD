# Contrato de CLI — `modelo-lstm` (k-folds y aumentación dirigida)

**Feature**: `012-optimizacion-lstm-kfold` | **Versión**: 2.0

Extiende el contrato base de `005-modelo-lstm` conservando los comandos `train`, `evaluate`, `predict` y `validate-glossary`.

```text
python -m modelo_lstm <comando> [opciones]
```

---

## `train`

Ejecuta validación cruzada `k`-fold directamente sobre `dataset_out` con aumentación dirigida on-the-fly, caché base en memoria y validación única por época.

```powershell
python -m modelo_lstm train --config configs/train.json --dataset-root ../dataset_out --k-folds 3
```

| Opción | Tipo | Default | Descripción |
|---|---|---|---|
| `--config` | path | `configs/train.json` | Archivo de configuración JSON |
| `--dataset-root` | path | `../dataset_out` | Raíz de `dataset_out` (o dataset compatible) |
| `--variant` | str | `all` | Variante de extracción (`all`, `motion`, `uniform`, etc.) |
| `--subsets` | lista | `lexical_level,fruits_subset` | Subconjuntos separados por coma |
| `--k-folds` | int | `3` | Número de pliegues (`3` o `4`) |
| `--solo-pliegue` | int | `null` | Opcional: entrena únicamente el pliegue indicado (`0..k-1`), útil para mediciones de rendimiento |
| `--objetivo-por-clase` | int | `4` | Secuencias objetivo por clase en entrenamiento (`>= 2`) |
| `--max-transformaciones` | int | `2` | Máximo de transformaciones distintas por secuencia sintética (`1..5`) |
| `--limite-cache-mb` | int | `1024` | Límite de memoria RAM para caché base en MB (`>= 16`) |
| `--seed` | int | `42` | Semilla reproducible |
| `--epochs` | int | `30` | Épocas por pliegue |
| `--batch-size` | int | `8` | Tamaño de lote |
| `--max-frames` | int | `15` | Cuadros por secuencia (`10..15`) |
| `--learning-rate` | float | `0.001` | Tasa de aprendizaje aplicada al optimizador |
| `--output-dir` | path | `artifacts` | Directorio de salidas |
| `--run-name` | str | `lstm_cnn` | Nombre de la corrida |
| `--glossary-snapshots` | flag | off | Escribe snapshots del glosario por época dentro de cada pliegue |
| `--dry-run` | flag | off | Valida dataset, clases excluidas y pliegues sin entrenar |

**Salidas en `artifacts/<run_id>/`**:
- `run_config.json` (conforme a `run-config-kfold.schema.json`)
- `pliegues.json` (conforme a `pliegues.schema.json`)
- `reporte_kfold.json` (conforme a `reporte-kfold.schema.json`)
- `predicciones_oof.json`
- `best_model.keras` y `glosario.json` (del pliegue elegido como modelo final)
- `pliegue_0/`, …, `pliegue_{k-1}/`: `best_model.keras`, `glosario.json`, `history.csv`, `split.json`, `metricas_val.json`, `estadisticas_aumentacion.json`

**Códigos de salida**: `0` éxito; `2` configuración, `k` o dataset inválido (mensaje en español); `3` error de ejecución.

---

## `evaluate`

Evalúa una corrida k-fold sobre sus predicciones fuera de pliegue (`oof`, por defecto cuando existe `predicciones_oof.json` en `--run-dir`) o una corrida legacy por `split` (`val` / `test`).

```powershell
python -m modelo_lstm evaluate `
  --model artifacts/<run_id>/best_model.keras `
  --run-dir artifacts/<run_id> `
  --dataset-root ../dataset_out
```

| Opción | Tipo | Default | Descripción |
|---|---|---|---|
| `--model` | path | — | Modelo `.keras` (obligatorio) |
| `--run-dir` | path | — | Carpeta de la corrida con `glosario.json` y `predicciones_oof.json` (o `split.json`) |
| `--dataset-root` | path | `../dataset_out` | Raíz del dataset |
| `--split` | str | `auto` (`oof` en k-fold, `test` en legacy) | `oof`, `val` o `test` |
| `--contexts` | path | `null` | JSON opcional `sample_id -> context_id` para BLEU contextual |
| `--output` | path | `<run-dir>/metrics.json` | Archivo de salida de métricas |

**Salidas**: `metrics.json` (compatible con `005-modelo-lstm/contracts/metrics.schema.json`), `confusion_matrix.png`.

---

## `predict` y `validate-glossary`

Sin cambios de interfaz respecto a `005-modelo-lstm/contracts/cli.md`; consumen directamente `artifacts/<run_id>/best_model.keras` y `artifacts/<run_id>/glosario.json`.
