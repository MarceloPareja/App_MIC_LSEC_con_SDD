# Plan de Implementación: Optimización del modelo LSTM con k-folds y aumentación dirigida on-the-fly

**Branch**: `012-optimizacion-lstm-kfold` | **Date**: 2026-12-29 | **Spec**: [spec.md](spec.md)

**Input**: Especificación funcional en `specs/012-optimizacion-lstm-kfold/spec.md`

---

## Summary

Optimizar el paquete `002-modelo-lstm` para que entrene directamente sobre `dataset_out` mediante validación cruzada estratificada y agrupada por video original (`k ∈ {3, 4}`, mínimo 2 videos por clase), aplicando aumentación dirigida *on-the-fly* a partir de un pool aleatorio de 5 transformaciones (`rotacion_ligera`, `traslacion`, `escala`, `ruido_gaussiano` y `cambio_contraste`, excluyendo `espejado_horizontal`) aplicadas de forma sincronizada a keyframes y keypoints. Adicionalmente, eliminar la doble validación por época, reemplazar el buffer completo de `shuffle` en `tf.data` por barajado en Python y cachear únicamente los datos base en formato compacto (`uint8` + keypoints) con límite de memoria configurable, reduciendo al menos 30 % el tiempo de épocas 2+ y 50 % el pico de RAM en Google Colab GPU.

---

## Technical Context

**Language/Version**: Python 3.11–3.13 (entorno local `.venv-lstm` en Windows y entorno GPU de Google Colab).

**Primary Dependencies**: TensorFlow `>=2.16,<3.0`, Keras, OpenCV (`opencv-python`), NumPy, Pydantic v2, scikit-learn (`StratifiedGroupKFold`, `f1_score`), Matplotlib, NLTK. Sin nuevas dependencias externas.

**Storage**: Archivos locales (`dataset_out/` como entrada de solo lectura; `artifacts/<run_id>/` como salida con `.keras`, `.json`, `.csv`, `.png`; sin escritura en `dataset_out/`).

**Testing**: `pytest` + `jsonschema` + `python -m compileall -q src tests` sobre fixtures sintéticos en `002-modelo-lstm/tests/`.

**Target Platform**: Google Colab con GPU NVIDIA (objetivo principal de entrenamiento y benchmarking) y Windows/Linux CPU para desarrollo y pruebas automatizadas.

**Project Type**: Paquete Python CLI (`modelo-lstm`) dentro de `002-modelo-lstm/`.

**Performance Goals**:
- Reducción ≥ 30 % en tiempo de épocas 2 y siguientes frente a la versión actual en Google Colab GPU (`dataset_out` completo: 910 videos, 325 clases, 1 pliegue, 3 épocas, `128×128`, `15` frames).
- Reducción ≥ 50 % en pico de memoria RAM durante la misma medición.
- Reproducibilidad: diferencia de macro-F1 OOF < 1 % entre dos corridas con la misma semilla.

**Constraints**:
- Sin cambios en la arquitectura `ConvLSTM2D → CNN → softmax`, ni en el formato de `glosario.json`, ni en la interfaz de `predict`/`validate-glossary`.
- `espejado_horizontal` estrictamente prohibido.
- Cero fuga de datos entre entrenamiento y validación (agrupación estricta por `source_sample_id`).
- Código nuevo, nombres de configuración, mensajes y documentación en español.

**Scale/Scope**: Dataset de referencia de 910 videos originales en 325 clases (170 clases con 2 videos, 86 con 3, 41 con 4, 28 con 5–8); `k ∈ {3, 4}`; ~250 MB estimados en caché base `uint8` a `128×128`.

---

## Constitution Check

*GATE: Evaluado antes de Phase 0 y re-verificado tras Phase 1.*

| Principio / Regla | Estado | Evidencia / Cumplimiento |
|---|---|---|
| **I. Arquitectura cliente-servidor y MVC** | PASS | `002-modelo-lstm` es un componente offline desacoplado de la app Android y del backend; separa descubrimiento/particionado (`dataset.py`), caché (`cache.py`), aumentación (`aumentacion.py`), modelo (`model.py`), entrenamiento (`train.py`) y evaluación (`evaluate.py`). |
| **II. Código y documentación en español** | PASS | Todos los módulos nuevos (`cache.py`, `aumentacion.py`), campos de configuración nuevos, esquemas, mensajes de error y documentación están en español; se preservan los identificadores existentes de la CLI y `glosario.json` por compatibilidad. |
| **III. Pruebas antes de implementación** | PASS | El plan establece pruebas unitarias, de contrato y de integración sobre fixture sintético antes de implementar cada módulo (TDD). |
| **IV. Calidad, regresión y rendimiento** | PASS | Se mantienen las pruebas de regresión de `002-modelo-lstm` (`pytest` + `compileall`) y se define un protocolo repetible en [quickstart.md](quickstart.md) para medir SC-004 y SC-005 en Colab GPU. |
| **V. Diseño trazable con UML** | PASS | Se incluyen diagramas UML de componentes y secuencia en este plan con trazabilidad directa FR → módulos → contratos → pruebas. |
| **Privacidad y Git** | PASS | Ningún video, frame, keypoint, caché ni modelo `.keras` se versiona; no se escribe ningún archivo en `dataset_out/`. |

**Resultado del gate (pre-Phase 0 y post-Phase 1)**: **PASS** sin violaciones ni excepciones que justificar.

---

## Diseño UML y Trazabilidad

### Diagrama de componentes

```mermaid
flowchart LR
    DS["dataset_out (solo lectura)"] --> DISC["dataset.py (Descubrimiento + K-Fold agrupado)"]
    CFG["config.py (TrainConfig + Aumentación + Caché)"] --> DISC
    CFG --> CACHE["cache.py (CacheMuestrasBase uint8 + LRU)"]
    CFG --> AUG["aumentacion.py (Pool 5 técnicas + Plan dirigido)"]
    DISC --> CACHE
    CACHE --> AUG
    AUG --> PREP["preprocessing.py + sequences.py (4 canales)"]
    PREP --> TRAIN["train.py (Bucle K-Fold + ValidacionUnicaPorEpoca)"]
    MODEL["model.py (ConvLSTM2D + CNN + Adam lr)"] --> TRAIN
    TRAIN --> ART["artifacts/<run_id>/ (pliegues, OOF, reporte, best_model)"]
    ART --> EVAL["evaluate.py (Métricas OOF + BLEU + Confusión)"]
    ART --> PRED["predict.py + glossary.py"]
```

### Diagrama de secuencia por pliegue y época

```mermaid
sequenceDiagram
    participant CLI as cli.py
    participant TR as train.py
    participant DS as dataset.py
    participant CA as cache.py
    participant AU as aumentacion.py
    participant MD as model.py

    CLI->>TR: train(config)
    TR->>DS: discover_samples() + construir_pliegues(k)
    DS-->>TR: DocumentoPliegues + clases excluidas
    TR->>CA: crear CacheMuestrasBase(limite_mb)
    loop Para cada pliegue i en 0..k-1
        TR->>MD: build_model(n_clases, max_frames, image_size, learning_rate)
        loop Para cada época e
            TR->>AU: planificar_epoca(train_pliegue, objetivo_por_clase, seed, i, e)
            AU->>CA: obtener_muestra_base(sample_id)
            CA-->>AU: MuestraCacheada (uint8 + keypoints)
            AU-->>TR: lotes (base + sintéticas on-the-fly)
            TR->>MD: fit(train_dataset sin validation_data)
            TR->>CA: obtener muestras validación (sin aumentación)
            TR->>MD: model(x_val, training=False) [1 sola pasada]
            TR->>TR: calcular val_loss, val_accuracy, val_macro_f1 (clases presentes)
            TR->>TR: guardar mejor checkpoint + probabilidades OOF del pliegue
        end
        TR->>TR: guardar artefactos en pliegue_i/
    end
    TR->>TR: consolidar predicciones_oof.json, reporte_kfold.json y publicar mejor pliegue
```

### Matriz de trazabilidad resumida

| Requisitos | Módulos principales | Contratos / Artefactos | Pruebas clave |
|---|---|---|---|
| FR-001..FR-003 | `dataset.py`, `config.py` | `cli.md`, `configs/train.json` | `test_dataset.py` (descubrimiento `dataset_out`, `index.csv`, `partial`/`failed`) |
| FR-004..FR-008 | `dataset.py`, `config.py`, `train.py` | `pliegues.schema.json` | `test_kfold.py` (cero fuga, `k ∈ {3,4}`, exclusión `<2`, determinismo) |
| FR-009..FR-018 | `aumentacion.py`, `preprocessing.py`, `sequences.py` | `run-config-kfold.schema.json`, `estadisticas_aumentacion.json` | `test_aumentacion.py` (5 técnicas, rechazo espejado, sincronía geométrica, déficit exacto, reproducibilidad) |
| FR-019..FR-023 | `cache.py`, `train.py` | `quickstart.md` (protocolo Colab) | `test_cache.py`, `test_train_opt.py` (0 relecturas disco en época 2+, límite LRU, 1 pasada validación/época, sin shuffle gigante) |
| FR-024..FR-030 | `train.py`, `evaluate.py`, `model.py`, `cli.py` | `reporte-kfold.schema.json`, `cli.md` | `test_contracts.py`, `test_smoke.py`, `test_model.py`, `test_cli.py` |

---

## Project Structure

### Documentation (this feature)

```text
specs/012-optimizacion-lstm-kfold/
├── spec.md                              # Especificación funcional aprobada
├── plan.md                              # Este archivo (/speckit-plan)
├── research.md                          # Decisiones técnicas (Phase 0)
├── data-model.md                        # Entidades y reglas de validación (Phase 1)
├── quickstart.md                        # Escenarios de validación local y Colab (Phase 1)
├── checklists/
│   └── requirements.md                  # Checklist de calidad (16/16)
├── contracts/
│   ├── cli.md                           # Contrato actualizado de CLI
│   ├── pliegues.schema.json             # Esquema de pliegues.json
│   ├── reporte-kfold.schema.json        # Esquema de reporte_kfold.json
│   └── run-config-kfold.schema.json     # Esquema de run_config.json v2.0
└── tasks.md                             # Generado posteriormente por /speckit-tasks
```

### Source Code (repository root)

```text
002-modelo-lstm/
├── configs/
│   ├── dataset.json                     # Actualizado con dataset_root ../dataset_out
│   └── train.json                       # Actualizado con k_folds, aumentacion y cache
├── src/modelo_lstm/
│   ├── config.py                        # ConfiguracionAumentacion, ConfiguracionCache, k_folds
│   ├── dataset.py                       # Descubrimiento desde index.csv/dataset_out + construir_pliegues()
│   ├── cache.py                         # [NUEVO] CacheMuestrasBase (uint8 + keypoints + LRU)
│   ├── aumentacion.py                   # [NUEVO] Pool de 5 técnicas sincronizadas + plan dirigido
│   ├── preprocessing.py                 # Soporte para construir tensores desde arrays uint8/keypoints
│   ├── sequences.py                     # Construcción de secuencias desde MuestraCacheada o SampleRecord
│   ├── model.py                         # Aplicar config.learning_rate en Adam
│   ├── train.py                         # Bucle k-fold, ValidacionUnicaPorEpoca, reporte_kfold y OOF
│   ├── evaluate.py                      # Evaluación sobre predicciones_oof.json + compatibilidad legacy
│   └── cli.py                           # Flags --k-folds, --solo-pliegue, --objetivo-por-clase, etc.
└── tests/
    ├── conftest.py                      # Fixtures de dataset_out con index.csv y clases desbalanceadas
    ├── test_config.py                   # Validación k_folds, exclusión espejado, rangos
    ├── test_dataset.py                  # Descubrimiento dataset_out + index.csv
    ├── test_kfold.py                    # [NUEVO] Pruebas de particionado k-fold sin fuga
    ├── test_aumentacion.py              # [NUEVO] Pruebas del pool y aumentación dirigida
    ├── test_cache.py                    # [NUEVO] Pruebas de caché base, LRU y cero relecturas
    ├── test_train_opt.py                # [NUEVO] Pruebas de validación única por época y reporte k-fold
    ├── test_contracts.py                # Validación contra esquemas de 005 y 012
    ├── test_model.py                    # Verificación de learning_rate aplicado
    ├── test_cli.py                      # Nuevas banderas CLI y códigos de error
    └── test_smoke.py                    # Flujo completo k-fold + evaluate OOF + predict + validate-glossary
```

**Structure Decision**: Se evoluciona el paquete existente `002-modelo-lstm/` agregando únicamente dos módulos enfocados y en español (`cache.py` y `aumentacion.py`) para mantener responsabilidades claras sin duplicar clasificadores ni tocar `vision_pipeline/` o `android/`.

---

## Complexity Tracking

No hay violaciones a la constitución que justificar; la tabla no aplica.
