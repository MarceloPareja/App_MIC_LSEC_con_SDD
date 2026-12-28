# Quickstart: Auditoría 002 vs vision_pipeline y boosting

**Feature**: `006-auditoria-ensemble-boosting`

## Prerrequisitos

- Repositorio en la rama `006-auditoria-ensemble-boosting`.
- No requiere TensorFlow ni dataset: la auditoría es documental.

## Revisar la auditoría

1. Abrir `specs/006-auditoria-ensemble-boosting/audit-002-vs-vision-pipeline.md`.
2. Leer el inventario de modelos de `002-modelo-lstm` y `vision_pipeline`.
3. Revisar la matriz de conformidad y el veredicto de boosting.
4. Revisar las brechas y la remediación propuesta en `plan.md`.

## Reproducir la evidencia

```powershell
# Evidencia de ramas paralelas y softmax del modelo 002
Select-String -Path 002-modelo-lstm/src/modelo_lstm/model.py -Pattern "conv_lstm_branch|Concatenate|softmax"

# Evidencia de modelos MediaPipe y contratos en vision_pipeline
Select-String -Path vision_pipeline/src/vision_pipeline/models.py -Pattern "MODEL_URLS|holistic|selfie_segmenter"
Select-String -Path vision_pipeline/src/vision_pipeline/dataset/models.py -Pattern "class .*BaseModel"

# Ausencia de boosting en código y specs
Get-ChildItem -Recurse -Include *.py,*.md | Select-String -Pattern "AdaBoost|GradientBoosting|SAMME|boosting"
```

## Métricas

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .specify/extensions/metricas/scripts/powershell/estado.ps1
```

Las sesiones de la iteración (especificar, planificar, tareas e implementar) se registran en
`metricas/sesiones/` con `horas_humano` y `horas_agente`.
