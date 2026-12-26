# Decision: Dos flujos de MediaPipe con preprocesamiento compartido y versionado

- **Slug**: two-pipelines
- **Decided**: 2026-12-26
- **Verdict**: go
- **Artifacts reviewed**: intake.md | research.md | problem.md | concept.md

## Scorecard

| Criterion | Rating | Justification |
|-----------|--------|---------------|
| Problem validity | strong | El repositorio demuestra una brecha concreta: el clasificador es un prototipo local con preparación fija y la app versionada no tiene flujo MediaPipe; las specs 004–006 excluyen captura en vivo e integración con la app (research § Prior Art, problem § Problem Statement). |
| Evidence strength | adequate | La evidencia interna del repositorio es sólida y citada (código, configuraciones, specs y contratos). La demanda del usuario y el contexto de mercado son bajos y marcados como ASSUMPTION o NEEDS CLARIFICATION (research § Users & Demand, § Market & Context; confianza global medium). |
| Value vs. inaction | adequate | Sin la iniciativa, el clasificador sigue aislado de la app y limitado a configuración fija; el riesgo de desajuste entrenamiento-inferencia crece si se integra sin normalización equiparable. El coste cuantificado de la inacción sigue sin medirse. |
| Feasibility / appetite | adequate | La opción recomendada tiene apetito medium y reutiliza piezas existentes (pipeline con fuente cámara/archivo, preparación por hombros, variantes de muestreo, `probar-video`). Queda pendiente definir si el flujo de app corre en dispositivo o backend y cómo incorporar MediaPipe en Android. |
| Strategic fit | adequate | Encaja con el flujo de interpretación de la constitución (captura, preprocesamiento MediaPipe, preparación, inferencia LSTM y respuesta) y con la privacidad y trazabilidad exigidas. La arquitectura cliente-servidor podría condicionar la ubicación del flujo de app, punto a resolver en especificación. |
| Risk posture | adequate | Los riesgos mayores están identificados y mitigados en el concepto: la divergencia entre flujos se ataca con un núcleo versionado y paridad verificable, y se evita duplicar el pipeline. Persisten riesgos abiertos: ausencia de MediaPipe en Gradle, plataforma del flujo de app y reglas de aumento frente a particiones. |

## Verdict & Rationale

**Go** para llevar el problema a especificación con la Option A (dos flujos separados sobre un núcleo de preprocesamiento compartido, apetito medium). El problema está bien delimitado y respaldado por el estado real del repositorio; la evidencia interna es adecuada y la alternativa de duplicar pipelines queda descartada por riesgo de divergencia. La debilidad principal es la ausencia de validación de demanda y de decisión sobre la plataforma del flujo de app, que se trasladan como preguntas obligatorias a `/speckit.specify` y deben resolverse antes de fijar arquitectura o alcance definitivo. La recomendación no depende de construir un marco genérico de experimentos ni de prometer la meta de exactitud con datos sintéticos.

## If go — Handoff to `/speckit.specify`

- **Problem**: Quien entrena no puede ajustar de forma controlada y reproducible el muestreo, aumento y normalización del dataset, y la app no tiene un flujo consistente de extracción y normalización de keypoints para video grabado o en vivo, con riesgo de desajuste entre entrenamiento e inferencia.
- **Chosen approach**: Option A — flujo de entrenamiento configurable y flujo de app ligero que solo extrae keypoints, aplica filtros y normaliza, ambos apoyados en una definición versionada y verificable del preprocesamiento.
- **In scope / out of scope**:
  - Dentro: glosas individuales; muestreo, aumento y normalización configurables y reproducibles en entrenamiento; flujo de app para video grabado y stream en vivo; paridad de preprocesamiento verificable; métricas de evaluación y cobertura de entradas.
  - Fuera: segmentación de video continuo, oraciones y WER; vocabulario fuera de `lexical_level` y `LSecFruits_subset`; audio; cambio de arquitectura de la red o cuantización; panel gráfico de configuración; versionar datos reales; ubicación backend/nube del flujo de app a definir.
- **Success metrics**: 100 % de secuencias válidas con glosa o indeterminado trazable; exactitud ≥ 80 % en muestras reservadas elegibles; 0 fugas entre particiones; ≥ 95 % de respuestas en menos de 1 s desde el último keyframe; paridad medida de valores normalizados entre entrenamiento y app; cobertura de sesiones válidas de app con resultado; reproducibilidad documentada de cada configuración de entrenamiento.
- **Carried-forward open questions**:
  - [NEEDS CLARIFICATION: interfaz y persona usuaria que configura muestreo, aumento y normalización]
  - [NEEDS CLARIFICATION: técnicas concretas de aumento y normalización requeridas y su justificación]
  - [NEEDS CLARIFICATION: ejecución del flujo de app en Android en dispositivo o en backend Python, con latencia, tamaño y privacidad]
  - [NEEDS CLARIFICATION: requisitos de video grabado y stream en vivo de la app]
  - [NEEDS CLARIFICATION: mecanismo de versionado y verificación de paridad entre ambos flujos]
  - [NEEDS CLARIFICATION: relación de la propuesta con el pipeline actual y `probar-video`; ¿núcleo compartido o reemplazo?]
  - [NEEDS CLARIFICATION: preservación de particiones y evaluación al exponer aumento configurable]
  - [NEEDS CLARIFICATION: demanda validada o caso de uso medible que justifique el apetito medium]
