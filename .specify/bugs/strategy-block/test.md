# Bug Verification: Estrategias no uniformes bloquean el entrenamiento

- **Slug**: strategy-block
- **Tested**: 2026-12-26
- **Assessment**: ./assessment.md
- **Fix**: ./fix.md
- **Result**: verified

## Summary

La reproducción automatizada del fallo ya no marca como ausente `uniform` una muestra que usa `motion` como variante base. Las pruebas nuevas y la regresión del flujo de entrenamiento pasan en el entorno `.venv-clasificacion`.

## Checks Performed

| Check | Command / Action | Result | Notes |
|-------|------------------|--------|-------|
| Reproduction (post-fix) | Pruebas sintéticas `test_variante_base_configurable_acepta_motion` y `test_variante_base_ausente_informa_la_variante_configurada` | pass | `motion` resulta elegible; una base ausente produce el motivo de su propia variante. |
| New / updated tests | `.venv-clasificacion\Scripts\python.exe -m pytest tests/test_clasificacion_auditoria.py -q` | pass | 10 pruebas pasaron. |
| Regression suite | `.venv-clasificacion\Scripts\python.exe -m pytest tests/test_flujos_entrenamiento.py -q` | pass | 9 pruebas pasaron. |
| Combined regression | `.venv-clasificacion\Scripts\python.exe -m pytest tests/test_clasificacion_auditoria.py tests/test_flujos_entrenamiento.py -q` | pass | 19 pruebas pasaron. |
| Syntax check | `.venv-clasificacion\Scripts\python.exe -m compileall -q src tests` | pass | Sin errores de compilación. |

## Output Excerpts

```text
..........                                                               [100%]
.........                                                                [100%]
...................                                                      [100%]
```

## Residual Risks

- No se repitió una ejecución completa sobre los 1.218 videos; se validó el equivalente automatizado y el flujo mediante sus pruebas.
- La política del CLI independiente de la feature 006 conserva `uniform` como valor predeterminado y no fue modificada.
- La ejecución real debe confirmar que el dataset regenerado contiene la variante configurada y que no hay exclusiones independientes, como `equivalencia_sin_revisar`.

## Recommendation

Cerrar el bug: la causa identificada está corregida y las pruebas de auditoría y del flujo pasan en el entorno de clasificación. Como verificación operativa adicional, ejecutar una corrida real con `motion` sobre el dataset preparado.
