# Bug Assessment: Estrategias no uniformes bloquean el entrenamiento

- **Slug**: strategy-block
- **Created**: 2026-12-26
- **Source**: pasted text
- **Verdict**: valid
- **Severity**: medium

## Report (verbatim or summarized)

> When using a different sampling strategy than `uniform` the model training fails and indicates that uniform is missing

El reporte corresponde a la ejecución del flujo 007 con estrategia `motion`, que terminó con `sin_datos_entrenamiento`.

## Symptom

Al configurar una estrategia válida distinta de `uniform`, el flujo audita las muestras como excluidas por `uniform_ausente`, deja cero clases particionadas y bloquea el entrenamiento. Se esperaba que el flujo aceptara la estrategia declarada y usara la variante base configurada para validación y prueba.

## Reproduction

1. Configurar `vision_pipeline/config/flujo_entrenamiento.json` con `muestreo.estrategia` igual a `motion` y `particiones.variante_base` igual a `motion`.
2. Ejecutar el flujo de entrenamiento con el dataset que contiene filas `motion` en su índice.
3. Revisar `ejecuciones-modelo/20261226-235728-glosas-1-0ee55989/informe.md` y `out/entrenamiento/007/inventario.json`.

Resultado observado: `clases_particionadas: 0`, `motivo: sin_datos_entrenamiento` y 1218 muestras excluidas con `uniform_ausente`.

## Suspected Code Paths

- `vision_pipeline/src/vision_pipeline/clasificacion/auditoria.py:131` — `_validar_uniforme` solo busca filas cuyo `variant` sea `uniform`.
- `vision_pipeline/src/vision_pipeline/clasificacion/auditoria.py:267-273` — el pre-scan de auditoría calcula la validez de `uniform` para cada muestra.
- `vision_pipeline/src/vision_pipeline/clasificacion/auditoria.py:395-398` — una muestra recibe `uniform_ausente` aunque su variante configurada sea otra.
- `vision_pipeline/src/vision_pipeline/flujos/flujo_entrenamiento.py:186-190` — el flujo sí compara entrenamiento con `config.muestreo.estrategia` y validación/prueba con `config.particiones.variante_base`.
- `specs/007-flujos-entrenamiento-procesamiento/contracts/flujo-entrenamiento.md:9-10` — el contrato 007 permite varias estrategias y dice `uniform` “o la declarada como base”.
- `specs/006-clasificador-glosas/contracts/evaluacion.md:7,15` — el contrato heredado del clasificador 006 exige `uniform` como variante de auditoría/base.

## Root Cause Hypothesis

**Confianza: alta.** El auditor de la feature 006 conserva una precondición rígida de `uniform`, mientras que el flujo 007 permite seleccionar otra estrategia y declarar su variante base. Esa regla rígida marca todas las muestras `motion`, `quality` o `histogram` como inválidas antes de particionar. El problema no es la ausencia de videos ni de keypoints `motion`, sino la incompatibilidad entre el contrato configurable de 007 y la implementación heredada del auditor.

## Proposed Remediation

**Preferred**: hacer que la auditoría reciba la variante base efectiva (y, si procede, las variantes de entrenamiento) desde la configuración del flujo. `_validar_uniforme` debe validar la variante solicitada, no un literal fijo, y los motivos deben conservar el nombre de la variante (`<variante>_ausente` o equivalente). La partición debe seguir usando la variante configurada para validación/prueba y la estrategia configurada para entrenamiento.

Como alternativa compatible con el contrato 006, conservar `uniform` como requisito mínimo del clasificador, pero hacer que el flujo 007 genere siempre `uniform` además de la estrategia elegida. Esta opción evita cambios en el auditor, pero obliga a producir y conservar una variante adicional aunque el usuario haya seleccionado `motion`.

**Files likely to change**:

- `vision_pipeline/src/vision_pipeline/clasificacion/auditoria.py`
- `vision_pipeline/src/vision_pipeline/clasificacion/cli.py`
- `vision_pipeline/src/vision_pipeline/flujos/flujo_entrenamiento.py`
- `vision_pipeline/tests/test_clasificacion_auditoria.py`
- `vision_pipeline/tests/test_flujos_entrenamiento.py`
- `specs/007-flujos-entrenamiento-procesamiento/contracts/flujo-entrenamiento.md` (si se elige formalizar la política)

**Tests to add or update**:

- Auditoría con solo `motion` y `variante_base=motion` produce muestras elegibles.
- Auditoría con una variante base ausente devuelve el motivo correspondiente y no fuerza `uniform_ausente`.
- Flujo 007 con `motion` particiona datos, entrena y registra la estrategia efectiva.
- Flujo 006 conserva su política de `uniform` cuando se ejecuta sin configuración 007.

## Risks & Considerations

- Cambiar la política heredada puede alterar la compatibilidad del CLI del clasificador 006.
- Validación y prueba deben utilizar una sola variante por video para evitar mezclar variantes entre particiones.
- Deben conservarse las trazas de configuración efectiva para que el paquete sea reproducible.
- La solución de generar siempre `uniform` incrementa tiempo y espacio de preparación del dataset.

## Open Questions

- [NEEDS CLARIFICATION: ¿Debe `uniform` seguir siendo obligatorio para el CLI independiente de la feature 006, o debe adoptar también la variante base configurable?]
