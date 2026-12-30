# Definición del Problema: Colapso de aprendizaje y desaprovechamiento multimodal en `002-modelo-lstm`

- **Slug**: bistream-cnn-lstm
- **Created**: 2026-12-30
- **Inputs used**: `intake.md` | `research.md`

## Problem Statement

El responsable de entrenamiento y evaluación de `002-modelo-lstm` no logra que el clasificador actual aprenda a discriminar las 325 glosas de LSEC disponibles en `dataset_out` (910 videos, ~2–3 videos originales por clase): en tres corridas k-fold completas el modelo colapsa a predecir solo 5–6 clases, con desempeño equivalente al azar (`accuracy` OOF `0.44%–0.55%`, `macro-F1` `≤ 0.00032`, `val_loss ≥ 5.81`), consumiendo entre `5.9` y `7.3 GB` de RAM y `157–312 s` por época. Sin superar este colapso y aprovechar de forma efectiva tanto la secuencia visual como los keypoints disponibles en `dataset_out`, el proyecto no cuenta con un modelo de reconocimiento de señas utilizable ni con una base válida para iterar o evaluar mejoras.

## Affected Users & Stakeholders

- **Users**: Desarrollador / investigador responsable de entrenar y evaluar `002-modelo-lstm` — invierte ~1–2 horas de cómputo en Colab GPU por corrida k-fold obteniendo un modelo que no aprende ni discrimina glosas, bloqueando el avance del reconocimiento de LSEC.
- **Stakeholders**: Equipo del proyecto `App_MIC_LSEC_con_SDD` y usuarios finales de la app móvil `TraductorLSEC` — requieren un clasificador de glosas preciso que funcione bajo el esquema **cliente-servidor (modelo `.keras` en la nube) con respaldo local (TFLite en el dispositivo)**.

## Goals

- **Prioridad 1 — Precisión y superación del colapso:** reemplazar el modelo actual de `002-modelo-lstm` para salir del colapso de modo y alcanzar un aprendizaje discriminativo sólido sobre las glosas de `dataset_out` bajo validación cruzada k-fold sin fuga, apuntando al umbral objetivo de `accuracy >= 0.80`.
- **Aprovechamiento multimodal coherente:** utilizar la secuencia visual de frames y los mismos grupos de keypoints manejados hasta ahora (`pose`, `left_hand`, `right_hand`; con el conjunto LSEC de `dataset_out`), aplicando `forward_fill` para puntos faltantes u omitiendo puntos sin `forward_fill` cuando su confianza sea menor al `20%` (`< 0.20`).
- **Prioridad 2 — Eficiencia de entrenamiento y despliegue dual:** mantener el entrenamiento viable en Google Colab GPU (y pruebas en CPU local) y asegurar que el modelo resultante sea exportable tanto a **`.keras`** (despliegue en la nube) como a **TFLite** (respaldo local en la app móvil).
- **Comparabilidad reproducible:** conservar trazabilidad de métricas OOF, glosario y reportes k-fold para contrastar directamente contra la línea base (`run1`, `run2_tanh_float16`, `run3_ampliar_margen_earlystopping`).

## Non-Goals

- Mantener la arquitectura `ConvLSTM2D` actual en paralelo (el objetivo es reemplazarla, no conservar ambas).
- Modificar el pipeline de extracción `vision_pipeline` o recolectar nuevos videos fuera de `dataset_out` (las limitaciones actuales de datos se mantienen como restricción dada).
- Alterar el esquema de validación cruzada agrupada por video original ni la ausencia de fuga de datos establecida en `012-optimizacion-lstm-kfold`.
- Implementar el código de integración en la app Android (`android/`) o el servidor en la nube dentro de este alcance (el requisito aquí es la **compatibilidad de exportación** a `.keras` y TFLite).

## Success Metrics

- **Precisión / `accuracy` OOF (objetivo principal):** alcanzar al menos **`accuracy >= 0.80`** (`80%`) (baseline: `0.44%–0.55%` en `run1–run3`).
- **Pérdida de validación (`val_loss` por pliegue):** descender de forma consistente muy por debajo del nivel de azar uniforme ($\ln(325) \approx 5.7838$) (baseline: `5.81–6.65` en `run1–run3`).
- **Diversidad de predicciones OOF (ausencia de colapso de modo):** eliminar el colapso de modo reflejado en `macro-F1`, `top-3`, `BLEU-1` y cobertura de clases predichas sobre las 325 glosas activas (baseline: `5–6 / 325` clases predichas únicas, `4–5 / 325` clases con `F1 > 0`, `macro-F1 = 0.00012–0.00032`, `top-3 = 0.88%–0.99%`, `BLEU-1 = 0.0056–0.0079`).
- **Eficiencia de recursos en Colab GPU (prioridad secundaria):** mantener el pico de RAM dentro del presupuesto estable de Colab y el tiempo por época igual o inferior a la línea base optimizada (baseline: pico RAM `5,930–7,286 MB`; tiempo por época `157–164 s` en `run2–run3`, `312 s` en `run1`).
- **Compatibilidad de exportación (prioridad secundaria):** artefacto exportable y validable tanto en formato **`.keras`** (nube) como en **TFLite** (respaldo local móvil) sin operadores incompatibles bloqueantes.

## Cost of Inaction

Si no se reemplaza o corrige el modelo actual, `002-modelo-lstm` seguirá produciendo clasificadores equivalentes al azar (acertando ~4–5 de 910 señas) a pesar de las optimizaciones de k-fold y aumentación ya construidas en `012-optimizacion-lstm-kfold`. Cada corrida seguirá consumiendo ~1–2 horas de GPU y >7 GB de RAM sin generar un artefacto útil para inferencia en la nube ni para respaldo local en TFLite.

## Open Questions

Todas las preguntas abiertas iniciales han sido respondidas por el responsable del proyecto (2026-12-30):

- **Umbral de desempeño:** mínimo `80%` de precisión (`accuracy >= 0.80`).
- **Relación con el modelo actual:** reemplazo directo (no coexistencia).
- **Despliegue / exportación:** compatible tanto con `.keras` (servidor en la nube) como con TFLite (respaldo local en app móvil cliente-servidor).
- **Keypoints y faltantes:** mismos puntos manejados hasta ahora; faltantes gestionados con `forward_fill`, u omitiendo puntos si no hay `forward_fill` y su confianza es `< 20%` (`0.20`).
- **Prioridad y restricciones:** (1) precisión, (2) eficiencia de entrenamiento y despliegue; sin restricciones de arquitectura, únicamente limitación de datos (`910` videos / `325` clases).

### Riesgo crítico a evaluar en la siguiente fase (`shape`)

- [NEEDS CLARIFICATION: dado que existen solo ~2–3 videos originales por clase en 325 clases (limitación de datos fija), evaluar en `/speckit-assess-shape` qué alternativas arquitectónicas —incluyendo o comparando la propuesta bi-stream `3D CNN + LSTM` frente a otras familias sin restricción de arquitectura— tienen viabilidad real de acercarse al objetivo de `accuracy >= 0.80` y cumplir con exportación TFLite + `.keras`.]
