# Implementation Plan: Modelo bi-stream MobileNetV3 + Keypoints + LSTM para LSEC

**Branch**: `013-bistream-mobilenet-lstm` | **Date**: 2026-12-30 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/013-bistream-mobilenet-lstm/spec.md` + decisiones de planificación (conservar la cabeza clasificadora de `002-modelo-lstm`, usar pesos ImageNet para `MobileNetV3Small`, e incorporar las estadísticas y gráficos de evaluación de `vision_pipeline`).

## Summary

Reemplazar la arquitectura actual `ConvLSTM2D` de 4 canales en `002-modelo-lstm/` (que presenta colapso de modo con `0.44%–0.55%` de precisión OOF) por un modelo **bi-stream de dos entradas separadas**:
1. **Rama visual (`frames`):** secuencia de keyframes `224×224×3` procesada frame a frame por `MobileNetV3Small` preentrenado en ImageNet (congelado inicialmente por defecto, con *fine-tuning* parcial configurable) + capa `LSTM(128, return_sequences=True)`.
2. **Rama de keypoints (`keypoints`):** secuencia de vectores compactados de `285` valores por frame (`57` puntos de `pose`, `left_hand`, `right_hand` × `5` campos `[x_norm, y_norm, z_norm, visibilidad, mascara]`, normalizados respecto al centro anatómico de hombros + nariz y escala entre hombros, con `forward_fill` por defecto y omisión de puntos sin historial `< 0.20`) proyectada a un vector compacto por paso temporal.
3. **Fusión y clasificador conservado:** concatenación temporal de ambas ramas → bloque `LSTM + BatchNormalization + Dropout` → **cabeza clasificadora conservada de `002-modelo-lstm`** (`dense_features (Dense 128, relu)` → `dropout (0.4)` → `softmax (Dense n_classes, use_bias=True, dtype="float32")`) compatible con `glosario.json`.
4. **Exportación dual y evaluación enriquecida:** artefacto `.keras` (nube) + exportación y validación `.tflite` `FP16` (respaldo local móvil, discrepancia `<= 0.02`), más estadísticas y suite completa de 6 gráficos PNG equivalentes a `vision_pipeline` (`matriz_confusion`, `metricas_por_clase`, `curvas_precision_recall`, `historial_entrenamiento`, `distribucion_confianza`, `curvas_roc`) y métricas de latencia.

## Technical Context

**Language/Version**: Python 3.11–3.13 (entorno actual de `002-modelo-lstm`)

**Primary Dependencies**: TensorFlow / Keras (`tf.keras.applications.MobileNetV3Small`, `tf.lite.TFLiteConverter`), NumPy, OpenCV (`cv2`), Pydantic v2, scikit-learn, Matplotlib, NLTK (BLEU)

**Storage**: Archivos locales en disco (`dataset_out/`, `artifacts/<run_id>/` con `.keras`, `.tflite`, JSON, CSV y PNG); caché LRU en RAM (`uint8` 1 canal + keypoints base, límite configurable `1024 MB`)

**Testing**: `pytest` (suite actual de 86 pruebas en `002-modelo-lstm/tests/` + pruebas nuevas de arquitectura bi-stream, keypoints, exportación TFLite y gráficos)

**Target Platform**: Entrenamiento en Google Colab GPU (Linux CUDA) y pruebas locales en Windows CPU; artefactos destinados a servidor en la nube (`.keras`) y respaldo local móvil Android (`.tflite` `FP16`)

**Project Type**: Paquete Python CLI autónomo (`002-modelo-lstm`, independiente de `vision_pipeline` en tiempo de ejecución)

**Performance Goals**: Superar el colapso de modo (`val_loss < 5.7838`), apuntar a `accuracy >= 0.80` OOF; mantener pico de RAM `<= 7.3 GB` en Colab GPU y tiempo por época comparable o menor a `157–164 s`; registrar latencias `p50_ms` / `p95_ms` de `.keras` y `.tflite`

**Constraints**: Reemplazo directo del modelo actual (sin coexistencia); 910 videos / 325 clases fijas en `dataset_out`; validación cruzada k-fold sin fuga preservada; exportación TFLite `FP16` con discrepancia máxima `<= 0.02` y coincidencia top-1 frente a `.keras`; código y documentación en español

**Scale/Scope**: 1 paquete (`002-modelo-lstm`), ~10 módulos modificados/añadidos en `src/modelo_lstm/`, actualización de `configs/train.json`, `docs/arquitectura_modelo.md`, `README.md` y suite de pruebas en `tests/`

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- **I. Arquitectura cliente-servidor y MVC**: **PASA.** El plan produce artefactos duales verificados: `.keras` para el backend en la nube y `.tflite` (`FP16`) para el respaldo local en la app móvil, preservando la separación de responsabilidades.
- **II. Código y documentación en español**: **PASA.** Nuevos módulos (`export.py`, `graficos.py`), funciones, configuraciones, mensajes de error y `docs/arquitectura_modelo.md` se redactan en español (conservando identificadores técnicos necesarios de Keras/TensorFlow y compatibilidad de claves existentes).
- **III. Pruebas antes de implementación**: **PASA.** Las pruebas unitarias, de contrato y de regresión se definen y escriben antes de implementar cada bloque en `tasks.md`.
- **IV. Calidad, regresión y rendimiento**: **PASA.** Se mantienen las pruebas de regresión de k-fold, aumentación, caché y glosario; se añaden mediciones explícitas de latencia (`p50_ms`, `p95_ms`, `tasa_menor_1s`) para `.keras` y `.tflite` con descripción del equipo.
- **V. Diseño trazable con UML**: **PASA.** Se actualizará `002-modelo-lstm/docs/arquitectura_modelo.md` con diagramas Mermaid actualizados de arquitectura bi-stream, componentes y flujo de exportación dual, vinculados a `specs/013-bistream-mobilenet-lstm/`.
- **Restricciones del sistema (MediaPipe + red recurrente + glosario + privacidad)**: **PASA.** Se preservan los keypoints MediaPipe, el modelado recurrente (`LSTM`), la generación de `glosario.json` desde los sesgos de `softmax` y la exclusión de videos/artefactos del control de versiones.

*Re-verificación Post-Phase 1:* Todos los gates se mantienen en **PASA** sin violaciones ni desviaciones.

## Project Structure

### Documentation (this feature)

```text
specs/013-bistream-mobilenet-lstm/
├── spec.md                                     # Especificación funcional y aclaraciones
├── plan.md                                     # Este plan de implementación
├── research.md                                 # Decisiones técnicas (Phase 0)
├── data-model.md                               # Entidades, tensores y configuración (Phase 1)
├── quickstart.md                               # Escenarios de validación end-to-end (Phase 1)
├── contracts/
│   ├── bistream-model-contract.json            # Contrato de entradas/salidas del modelo
│   └── export-and-evaluation-contract.json     # Contrato de exportación dual y evaluación
├── checklists/
│   └── requirements.md                         # Checklist de calidad de la especificación
└── tasks.md                                    # Generado por /speckit-tasks (siguiente fase)
```

### Source Code (repository root)

```text
002-modelo-lstm/
├── configs/
│   └── train.json                              # image_size=[224,224], secciones modelo/keypoints/exportacion/evaluacion
├── docs/
│   └── arquitectura_modelo.md                  # Documentación actualizada con diagramas Mermaid bi-stream y exportación
├── README.md                                   # Comandos actualizados (incl. export-tflite y nuevos gráficos)
├── src/modelo_lstm/
│   ├── config.py                               # ConfiguracionModelo, ConfiguracionKeypoints, ConfiguracionExportacion, ConfiguracionEvaluacion
│   ├── preprocessing.py                        # forward_fill, filtrado <0.20, normalización hombros+nariz, vector 285, frames 224x224x3
│   ├── sequences.py                            # SecuenciaBiStream (frames + keypoints + mask) con padding/submuestreo sincronizado
│   ├── cache.py                                # Caché LRU uint8 224x224 + keypoints base
│   ├── aumentacion.py                          # Aumentación sincronizada adaptada a 224x224 antes de compactar keypoints
│   ├── model.py                                # Arquitectura bi-stream (MobileNetV3Small+LSTM + Keypoints -> LSTM+BN+Dropout -> clasificador conservado)
│   ├── export.py                               # [NUEVO] Exportación dual .keras + .tflite FP16, validación numérica <=0.02 y latencias
│   ├── graficos.py                             # [NUEVO] Suite de 6 gráficos PNG estilo vision_pipeline adaptada a 325 clases
│   ├── train.py                                # Generador tf.data de 2 entradas, k-fold, exportación opcional y history.csv
│   ├── evaluate.py                             # Estadísticas extendidas estilo vision_pipeline (tp/fp/fn, macro/ponderado, confianza, latencia) + graficos/
│   ├── predict.py                              # Inferencia bi-stream (.keras y soporte de validación .tflite)
│   └── cli.py                                  # Subcomando export-tflite y flags de configuración bi-stream
└── tests/
    ├── test_model.py                           # Pruebas de arquitectura bi-stream, 2 entradas, MobileNetV3Small y cabeza conservada
    ├── test_preprocessing.py                   # Pruebas de forward_fill, umbral <0.20, centro hombros+nariz y vector 285
    ├── test_export.py                          # [NUEVO] Pruebas de exportación TFLite FP16 y paridad <=0.02 frente a .keras
    ├── test_evaluate.py                        # Pruebas de estadísticas extendidas estilo vision_pipeline y 6 gráficos PNG
    ├── test_train.py / test_kfold.py / ...     # Regresión adaptada a dos entradas y resolución configurable
```

**Structure Decision**: Se mantiene `002-modelo-lstm/` como paquete Python autónomo (sin importar código de `vision_pipeline` en tiempo de ejecución para preservar la portabilidad en Google Colab), replicando e integrando en `evaluate.py` y el nuevo módulo `graficos.py` las estadísticas y gráficos de `vision_pipeline`, y añadiendo `export.py` para la exportación dual `.keras` / `.tflite`.

## Complexity Tracking

No se presentan violaciones a la Constitución; no requiere justificaciones de complejidad adicionales.
