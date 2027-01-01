# Decisión: Encuadre anatómico adaptativo y análisis en 480×480

- **Slug**: encuadre-adaptativo
- **Decided**: 2026-12-31
- **Verdict**: go
- **Artifacts reviewed**: `intake.md`, `research.md`, `problem.md`, `concept.md`

## Scorecard

| Criterion | Rating | Justification |
|-----------|--------|---------------|
| Problem validity | strong | La auditoría de los 910 videos en `dataset_out` confirma 0 % de activación de `adaptive_signer` y 43.8 % de área en bandas negras en el 100 % de las muestras. |
| Evidence strength | strong | Respaldado por datos de los 910 `metadata.json`, benchmark `256×256` vs `480×480` (`-2.0 %` tiempo), prototipos sobre videos `16:9` y móviles `9:16` (`short1.mp4`, `short2.mp4`) e inspección de `framing.schema.json`. |
| Value vs. inaction | strong | Corregir el encuadre ahora evita entrenar `013-bistream-mobilenet-lstm` y futuros modelos visuales sobre frames con casi la mitad de píxeles desperdiciados y sesgo de formato `16:9` vs `9:16`. |
| Feasibility / appetite | strong | La Opción A tiene apetito `small` (días), respeta el contrato simétrico `pad: [pad_x, pad_y]`, no excede el presupuesto de tiempo (`SC-006 <= +15 %`) y es compatible con los consumidores actuales. |
| Strategic fit | strong | Completa el objetivo real de `005-encuadre-video` y mejora la calidad de entrada visual para los modelos multimodales LSEC y la futura paridad con captura móvil `9:16`. |
| Risk posture | adequate | Los riesgos clave (salto de escala en frame 0, padding excesivo en planos cerrados `9:16`, contrato `framing.schema.json`) están mitigados; queda el costo de ~1 h de regeneración de `dataset_out` y validar empíricamente la ganancia en macro-F1/accuracy. |

## Verdict & Rationale

**Veredicto: `go`.** El problema está verificado empíricamente sobre el 100 % del dataset actual (`0/910` activaciones de encuadre adaptable), la evidencia técnica es sólida y la **Opción A** resuelve el problema dentro de un apetito `small` sin romper contratos ni penalizar el tiempo de ejecución. Conviene ejecutarlo antes de avanzar con entrenamientos extensos de modelos visuales sobre `dataset_out`. Se reconoce explícitamente que la mejora en macro-F1 / accuracy sigue siendo una hipótesis a confirmar tras regenerar el dataset y que subir a `480×480` tras filtros no garantiza por sí solo mayor cobertura de manos en MediaPipe.

## If go — Handoff to `/speckit-specify`

- **Problem**: El encuadre adaptable actual en `vision_pipeline` no se activa en planos de medio cuerpo (`0/910` videos en `dataset_out`), dejando 43.8 % del lienzo `640×640` en franjas negras y generando desacople visual entre videos `16:9` del dataset y grabaciones móviles `9:16`.
- **Chosen approach**: **Opción A — Encuadre anatómico dinámico con EMA desde frame 0 y letterboxing simétrico en una dimensión**, tomando cabeza (con margen) y cadera (detectada o estimada desde hombros) como límites verticales, y la distancia máxima de hombros a muñeca (brazo extendido) como límite horizontal; aplicando *letterboxing* simétrico exclusivo de una sola dimensión (tope de 30 px del video original distribuidos 15 px arriba y 15 px abajo en videos verticales, o usando el mayor lado si excede ambas dimensiones); manteniendo los filtros existentes tras encuadrar el RGB original, normalizando los keypoints al nuevo encuadre, subiendo `analysis_size` de `256×256` a `480×480` y regenerando `dataset_out`.
- **In scope / out of scope**:
  - *In scope:* Lógica de encuadre anatómico y *letterboxing* adaptativo en `vision_pipeline`, inicialización y suavizado EMA desde el frame 0, actualización de `analysis_size` a `480×480`, normalización de keypoints al encuadre, compatibilidad con `framing.schema.json` / `metadata.schema.json` y regeneración de `dataset_out`.
  - *Out of scope:* Cambios en arquitecturas o entrenamiento de `002-modelo-lstm` / `013-bistream-mobilenet-lstm`, reemplazo de MediaPipe Holistic, cambio de orden de filtros respecto a MediaPipe, implementación en `android/` y versionado de `framing.schema.json` a padding asimétrico de 4 lados.
- **Success metrics**:
  - Activación de `adaptive_signer` en ≥ 95 % de los 910 videos válidos de `dataset_out` (baseline: 0 %).
  - Mediana de área de relleno negro ≤ 25 % en videos `16:9` sin cortar cabeza ni manos visibles (baseline: 43.8 %).
  - En videos verticales `9:16`, relleno exclusivo de una sola dimensión y nunca superior al *letterbox* estándar (`43.8 %`) en planos cerrados (`short1.mp4`).
  - Sin salto de escala en el frame 0 (EMA inicializado desde el primer frame).
  - Mediana de duración por video ≤ +15 % respecto al baseline (`3.85 s/video`).
  - 100 % de conformidad con `framing.schema.json`, `metadata.schema.json` y consumo sin errores por `002-modelo-lstm`.
- **Carried-forward open questions**:
  - ¿Cuál es la mejora real en métricas de clasificación (macro-F1 / accuracy) al reentrenar los modelos consumidores sobre el `dataset_out` regenerado frente a `full_frame_fallback`?
