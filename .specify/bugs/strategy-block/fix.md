# Bug Fix: Estrategias no uniformes bloquean el entrenamiento

- **Slug**: strategy-block
- **Fixed**: 2026-12-26
- **Assessment**: ./assessment.md
- **Status**: applied

## Summary

La auditoría dejó de exigir literalmente `uniform` y ahora valida la variante base declarada en `config.particiones.variante_base`. `uniform` se mantiene como valor predeterminado y como función de compatibilidad para consumidores del clasificador 006.

## Changes

| File | Change | Notes |
|------|--------|-------|
| `vision_pipeline/src/vision_pipeline/clasificacion/auditoria.py` | modified | Se generalizó la validación a `_validar_variante`; los motivos ahora usan la variante efectiva (`motion_ausente`, `quality_invalido`, etc.). |
| `vision_pipeline/tests/test_clasificacion_auditoria.py` | added tests | Se cubren `motion` como variante base y el reporte de una variante base ausente. |

## Diff Highlights

- `auditar_dataset` obtiene `particiones.variante_base` de la configuración, con valor predeterminado `uniform`.
- El pre-scan y la validación de cada muestra usan esa variante para cargar keypoints y metadatos.
- `_validar_uniforme` permanece como envoltorio compatible que delega en `_validar_variante(..., "uniform")`.

## Tests Added or Updated

- `vision_pipeline/tests/test_clasificacion_auditoria.py::test_variante_base_configurable_acepta_motion` — una muestra solo `motion` resulta elegible cuando `variante_base=motion`.
- `vision_pipeline/tests/test_clasificacion_auditoria.py::test_variante_base_ausente_informa_la_variante_configurada` — una base ausente produce `quality_ausente`, sin forzar `uniform_ausente`.

## Local Verification

- `python -m compileall -q src tests` → correcto.
- `python -m pytest tests/test_clasificacion_auditoria.py -q` → no pudo recopilarse porque el intérprete actual no tiene instalado `numpy` (`ModuleNotFoundError`).

## Deviations from Assessment

No se modificaron `cli.py` ni `flujo_entrenamiento.py`: el flujo ya entrega a la auditoría la configuración efectiva, que contiene `particiones.variante_base`. Tampoco fue necesario cambiar el contrato 007.

## Follow-ups

- Ejecutar las pruebas en el entorno de clasificación Python 3.11 con `numpy` instalado.
- Ejecutar una corrida real con `motion` y verificar que las particiones y el informe ya no indiquen `uniform_ausente`.
- Mantener `uniform` como valor predeterminado del CLI independiente de la feature 006.
