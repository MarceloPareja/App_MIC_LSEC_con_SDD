# Decisión: Reemplazo de `002-modelo-lstm` por arquitectura bi-stream (visual 2D preentrenado + keypoints → LSTM)

- **Slug**: bistream-cnn-lstm
- **Decided**: 2026-12-30
- **Verdict**: go
- **Artifacts reviewed**: `intake.md` | `research.md` | `problem.md` | `concept.md`

## Scorecard

| Criterion | Rating | Justification |
|-----------|--------|---------------|
| Problem validity | strong | Tres corridas k-fold completas (`run1–run3`) confirman colapso total del modelo actual (`accuracy` OOF `0.44%–0.55%`, `val_loss >= 5.81`, solo `5–6/325` clases predichas). |
| Evidence strength | strong | Basado en métricas reproducibles de `002-modelo-lstm/artifacts/`, auditoría directa del código y literatura externa sobre ISLR en datasets pequeños y TFLite. |
| Value vs. inaction | strong | No actuar deja `002-modelo-lstm` inutilizable al nivel del azar tras ~1–2 h de GPU y >7 GB de RAM por corrida, bloqueando inferencia en nube y respaldo local. |
| Feasibility / appetite | adequate | La Opción B tiene apetito razonable (`medium`, 1–2 semanas) y elimina los cuellos de botella estructurales detectados, aunque el objetivo `accuracy >= 0.80` con ~2–3 videos/clase es exigente y requiere validación temprana en 1 pliegue. |
| Strategic fit | strong | Alinea con `.specify/memory/constitution.md`: preserva preprocesamiento MediaPipe, red recurrente (`LSTM`) y glosario, y habilita exportación dual `.keras` (nube) + TFLite (respaldo local cliente-servidor). |
| Risk posture | adequate | Riesgos clave identificados y mitigables: sobreajuste por escasez de datos (mitigado con *transfer learning* 2D + keypoints exactos), inestabilidad con `batch_size = 4`, y presupuesto de RAM/tamaño en Colab y TFLite. |

## Verdict & Rationale

**Veredicto: `go`.** El problema está sólidamente demostrado con evidencia empírica (`strong`) y el costo de inacción es alto (`strong`): el modelo `ConvLSTM2D` actual no aprende sobre `dataset_out` y desperdicia cómputo. La **Opción B** (bi-stream con extractor visual 2D preentrenado ligero + rama de keypoints normalizados → secuencia temporal `LSTM`) supera a la propuesta inicial de `3D CNN` desde cero (Opción A) en resistencia al sobreajuste con 2–3 videos por clase y en compatibilidad/eficiencia para exportación dual a `.keras` y TFLite, a la vez que evita perder la señal visual ante fallas de MediaPipe (Opción C). El principal riesgo residual —la exigencia de alcanzar `accuracy >= 0.80` con 325 clases y datos limitados— debe gestionarse mediante un hito de validación temprana en 1 pliegue durante la especificación e implementación.

## If needs-clarification

- No aplica (veredicto `go`).

## If go — Handoff to `/speckit-specify`

- **Problem**: El modelo actual `ConvLSTM2D` de 4 canales en `002-modelo-lstm` colapsa al nivel del azar (`accuracy` OOF `0.44%–0.55%`, `macro-F1 <= 0.00032`, `val_loss >= 5.81`, `5–6/325` clases predichas) sobre `dataset_out` (910 videos / 325 clases), impidiendo obtener un clasificador LSEC funcional para despliegue en la nube y respaldo local.
- **Chosen approach**: **Opción B — Arquitectura bi-stream con dos entradas separadas**:
  1. **Rama visual:** secuencia de frames procesada paso a paso por un extractor convolucional 2D compacto preentrenado (con estrategia controlada de congelamiento/ajuste fino).
  2. **Rama de keypoints:** secuencia de keypoints (`pose`, `left_hand`, `right_hand` ya manejados en `002-modelo-lstm`) compactada y normalizada en coordenadas, gestionando puntos faltantes con `forward_fill` u omitiendo puntos sin historial con confianza `< 20%` (`< 0.20`).
  3. **Fusión y modelado temporal:** combinación alineada temporalmente de ambas ramas hacia capas `LSTM` con normalización estable para lotes pequeños y `Dropout` hasta la cabeza `softmax` (preservando la generación de `glosario.json`).
- **In scope / out of scope**:
  - *En alcance:* reemplazo directo del modelo actual en `002-modelo-lstm` (sin coexistencia), adaptación de preprocesamiento/secuencias/caché/entrenamiento k-fold/evaluación OOF/predicción a dos entradas, pruebas unitarias y de regresión, verificación de exportación dual **`.keras` (nube)** y **TFLite (respaldo local)**, y actualización de `docs/arquitectura_modelo.md`.
  - *Fuera de alcance:* modificar `vision_pipeline`, regenerar `dataset_out`, recolectar nuevos videos, alterar el esquema k-fold sin fuga de `012-optimizacion-lstm-kfold`, o implementar el código de integración en `android/` o el backend en la nube.
- **Success metrics**:
  - Objetivo principal: **`accuracy >= 0.80`** OOF (baseline: `0.44%–0.55%`).
  - Eliminación del colapso de modo: `val_loss` muy por debajo de $\ln(325) \approx 5.7838$ (baseline: `5.81–6.65`), crecimiento sustancial de clases predichas únicas, `macro-F1`, `top-3` y `BLEU-1` OOF.
  - Eficiencia en Colab GPU: pico de RAM y tiempo por época iguales o inferiores a la línea base (`<= 7.2 GB` RAM, `<= 157–164 s/época`).
  - Exportación verificada tanto a `.keras` como a `.tflite` funcional con inferencia válida.
- **Carried-forward open questions**:
  - Validar en un hito temprano (1 pliegue en Colab GPU) si el techo real con 325 clases y ~2–3 videos/clase permite alcanzar `accuracy >= 0.80` o si conviene incluir métricas diagnósticas por soporte de clase / top-k además del umbral principal.
  - Definir en `/speckit-specify` y `/speckit-plan`: el tamaño/formato exacto del tensor visual (grises vs RGB replicado para el backbone 2D preentrenado), la normalización exacta de la rama de keypoints y su comportamiento ante `forward_fill` desactivado con confianza `< 0.20`, la estrategia de normalización con `batch_size = 4`, y el tamaño máximo aceptable del artefacto `.tflite` para respaldo local móvil.
