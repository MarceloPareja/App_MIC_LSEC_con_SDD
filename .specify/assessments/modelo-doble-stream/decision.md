# Decision: Clasificador de doble flujo para glosas LSEC

- **Slug**: modelo-doble-stream
- **Decided**: 2026-12-29
- **Verdict**: go
- **Artifacts reviewed**: intake.md | research.md | problem.md | concept.md

## Scorecard

| Criterion | Rating | Justification |
|-----------|--------|---------------|
| Problem validity | adequate | El repositorio confirma una brecha técnica real entre dos extremos (`vision_pipeline` ultra-compacto y `002-modelo-lstm` pesado en CPU y sin TFLite), aunque falta validar con métricas medidas cuánto se beneficia el desempeño al combinar ambas señales (research § Prior Art, problem § Problem Statement). |
| Evidence strength | adequate | La evidencia técnica interna es sólida y verificada (código, contratos, latencia en CPU y volumen real de `dataset_augmented`: 320 clases, 421 muestras originales en entrenamiento). Las brechas de evidencia (líneas base medidas y demanda en app) están explícitamente documentadas (research § Data & Constraints, confianza global `medium`). |
| Value vs. inaction | adequate | Medir las líneas base y evolucionar el doble flujo ligero evita seguir manteniendo dos modelos desconectados sin evidencia comparativa y reduce el riesgo de adoptar una arquitectura inviable en latencia o propensa a sobreajuste. |
| Feasibility / appetite | adequate | La Option A tiene un apetito acotado (`small–medium`, 1–2 semanas) al reutilizar el clasificador multimodal, los contratos de evaluación y la exportación TFLite existentes, anteponiendo una ronda de líneas base comparables. |
| Strategic fit | strong | Encaja con la constitución del proyecto (flujo MediaPipe → preparación → red recurrente → respuesta, pruebas antes de implementación, mediciones de latencia, privacidad y código en español) y complementa el `go` previo de `two-pipelines`. |
| Risk posture | adequate | Los riesgos críticos —sobreajuste por ~1.32 videos originales/clase, duplicación con `modo="regiones"`, latencia `< 1 s` y portabilidad TFLite— están identificados y mitigados al elegir Option A y excluir backbones/Transformers pesados. Quedan decisiones operativas abiertas para resolver en especificación. |

## Verdict & Rationale

**Go** para pasar a especificación bajo la **Option A — Líneas base medidas + evolución del doble flujo ligero existente**. Todos los criterios del scorecard alcanzan al menos `adequate` (con `strong` en encaje estratégico), y la opción recomendada equilibra la necesidad de combinar señales visuales (CNN) y geométricas/temporales (LSTM) con las restricciones reales del repositorio: escasez de videos originales por clase en `dataset_augmented`, objetivo de latencia `< 1 s` y compatibilidad TFLite. La condición clave del handoff es establecer primero las líneas base medidas de los modelos actuales sobre el mismo split reservado y resolver en `/speckit-specify` si el equipo confirma la ruta ligera (Option A) o prefiere explícitamente un prototipo GPU/backend desacoplado sobre frames completos (Option B).

## If go — Handoff to `/speckit-specify`

- **Problem**: Quien desarrolla y evalúa el reconocimiento de glosas individuales LSEC sobre `dataset_augmented` (320 clases, ~1.32 videos originales/clase en entrenamiento) carece de un clasificador equilibrado y medido frente a líneas base que combine información visual y dinámica de keypoints sin caer ni en falta de capacidad ni en latencias inviables o falta de portabilidad.
- **Chosen approach**: **Option A** — medir primero las líneas base de los modelos existentes sobre `dataset_augmented` y evolucionar el clasificador de doble flujo ligero existente (rama LSTM sobre keypoints normalizados + rama CNN ligera sobre regiones visuales → vector combinado de características → clasificador final), preservando reproducibilidad, trazabilidad y portabilidad TFLite.
- **In scope / out of scope**:
  - **Dentro**: glosas individuales sobre `dataset_augmented` (cualquier variante de extracción/aumentación); medición reproducible de líneas base (`vision_pipeline` y `002-modelo-lstm`) sobre el mismo conjunto reservado; evolución del doble flujo CNN + LSTM con fusión explícita de características; evaluación de exactitud, macro-F1, matriz de confusión, control de sobreajuste y latencia p95; exportación ligera TFLite y manejo de resultados indeterminados.
  - **Fuera**: señas continuas, segmentación de video continuo, oraciones y WER; bloques Transformer pesados o 3D-CNN/Video Swin entrenados desde cero; cambios en captura/preprocesamiento MediaPipe; integración en producción con Android `TraductorLSEC` o nube en esta iteración; versionar videos reales o pesos; eliminar `002-modelo-lstm` antes de validar resultados.
- **Success metrics**: 0 % fuga entre particiones; variación `< 1 %` en macro-F1 por semilla; exactitud y macro-F1 en prueba reservada que superen a las líneas base medidas y apunten a las metas del proyecto (≥80 % exactitud en clases elegibles / ≥0.70 macro-F1); latencia p95 `< 1000 ms` en ≥95 % de secuencias válidas en el entorno objetivo; 100 % de predicciones trazables.
- **Carried-forward open questions**:
  - [NEEDS CLARIFICATION: confirmar si se procede con la evolución ligera en `vision_pipeline` (Option A) o con un paquete separado sobre frames completos en GPU/backend (Option B)]
  - [NEEDS CLARIFICATION: definir el entorno objetivo principal de inferencia (CPU local/TFLite, Android o backend con GPU)]
  - [NEEDS CLARIFICATION: fijar el alcance de clases para la evaluación (las 320 clases completas de `dataset_augmented` o solo clases con soporte mínimo de videos independientes, p. ej. ≥3)]
  - [NEEDS CLARIFICATION: confirmar el contrato de salida requerido (estado `indeterminado` por cobertura/confianza, glosario + BLEU, o ambos)]
  - [NEEDS CLARIFICATION: verificar si `espejado_horizontal` en `dataset_augmented` debe mantenerse o filtrarse para señas asimétricas]
