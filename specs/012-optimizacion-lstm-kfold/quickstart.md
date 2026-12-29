# Guía rápida de validación: Optimización LSTM con k-folds y aumentación dirigida on-the-fly

**Feature**: `012-optimizacion-lstm-kfold` | **Fecha**: 2026-12-29

Esta guía documenta los escenarios ejecutables para validar extremo a extremo la funcionalidad en local y en Google Colab GPU.

---

## Prerrequisitos

- Repositorio clonado con `002-modelo-lstm/` y `dataset_out/` generado por `vision_pipeline`.
- Entorno Python 3.11–3.13 con dependencias instaladas:
  - **En local (Windows)**:
    ```powershell
    cd 002-modelo-lstm
    .\.venv-lstm\Scripts\Activate.ps1
    pip install -e ".[dev]"
    ```
  - **En Google Colab (GPU)**:
    ```bash
    cd /content/App_MIC_LSEC_con_SDD/002-modelo-lstm
    pip install --no-deps -e .
    python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
    ```

---

## Escenario 1: Suite de pruebas automatizadas (local, sin dataset real)

Verifica particionado k-fold sin fuga, exclusión de clases con `< 2` videos, pool de aumentación sin espejado, coherencia geométrica imagen+keypoints, caché sin relecturas de disco, validación única por época, reproducibilidad y esquemas JSON.

```powershell
cd 002-modelo-lstm
pytest
python -m compileall -q src tests
```

**Resultado esperado**: todas las pruebas pasan sin omitir pruebas de `modelo_lstm` por falta de dependencias y los esquemas de [contracts/](contracts/) validan sin errores.

---

## Escenario 2: Entrenamiento k-fold completo directamente desde `dataset_out`

Ejecuta una corrida k-fold con un único comando (SC-007), sin generar `dataset_augmented/`:

```powershell
cd 002-modelo-lstm
python -m modelo_lstm train --config configs/train.json --dataset-root ../dataset_out --k-folds 3
```

Para inspección rápida sin entrenar (valida descubrimiento, clases excluidas y asignación de pliegues):

```powershell
python -m modelo_lstm train --config configs/train.json --dataset-root ../dataset_out --k-folds 3 --dry-run
```

**Resultado esperado**:
- Se crea `artifacts/<run_id>/` con `run_config.json`, `pliegues.json`, `reporte_kfold.json`, `predicciones_oof.json`, `best_model.keras`, `glosario.json` y subcarpetas `pliegue_0/`, `pliegue_1/`, `pliegue_2/`.
- `dataset_out/` no sufre ninguna modificación ni creación de archivos (SC-003).
- `reporte_kfold.json` muestra métricas por pliegue, media, desviación estándar, métricas OOF y el índice de `pliegue_modelo_final`.

---

## Escenario 3: Evaluación OOF, validación de glosario e inferencia

```powershell
cd 002-modelo-lstm
python -m modelo_lstm evaluate --model artifacts/<run_id>/best_model.keras --run-dir artifacts/<run_id> --dataset-root ../dataset_out
python -m modelo_lstm validate-glossary --model artifacts/<run_id>/best_model.keras --glossary artifacts/<run_id>/glosario.json
python -m modelo_lstm predict --model artifacts/<run_id>/best_model.keras --glossary artifacts/<run_id>/glosario.json --sample ../dataset_out/fruits_subset/badea/fruit_badea_badea1
```

**Resultado esperado**:
- `evaluate` genera `metrics.json` y `confusion_matrix.png` sobre las predicciones fuera de pliegue.
- `validate-glossary` termina con código `0`.
- `predict` devuelve JSON válido con clase predicha, probabilidad y top-3.

---

## Escenario 4: Medición de rendimiento en Google Colab GPU (SC-004 y SC-005)

Protocolo repetible para comparar la versión previa (commit base) frente a esta versión optimizada:

1. Copiar `dataset_out` (910 videos, 325 clases) al disco local de Colab (`/content/dataset_out`), evitando leer desde Google Drive montado.
2. Ejecutar 1 pliegue con 3 épocas, `128×128`, `15` frames y el mismo `--batch-size` (p. ej. `4` en T4) en ambas versiones, registrando:
   - Tipo de GPU de Colab, versión de TensorFlow y NumPy.
   - Tiempo de época 1, época 2 y época 3.
   - Pico de memoria RAM de la sesión (RSS del proceso).
3. Verificar que:
   - El tiempo promedio de las épocas 2 y 3 se reduce al menos un **30 %** (SC-004).
   - El pico de RAM se reduce al menos un **50 %** (SC-005).
