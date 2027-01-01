# Definición del Problema: Pérdida de resolución útil y encuadre inactivo en el preprocesamiento de video LSEC

- **Slug**: encuadre-adaptativo
- **Created**: 2026-12-31
- **Inputs used**: `intake.md`, `research.md`

## Problem Statement

Durante la preparación de datasets y pruebas con grabaciones de señas LSEC (`16:9` y `9:16`), el encuadre adaptable actual nunca se activa en los videos reales de medio cuerpo (`0 de 910` muestras en `dataset_out`) y recurre siempre a conservar el cuadro completo con bandas negras extensas (`43.8 %` del área útil). Como resultado, los modelos visuales consumidores reciben manos y rostro con baja resolución efectiva, sesgo visual dependiente del formato de grabación y un análisis de keypoints que no aprovecha un encuadre consistente del espacio sígnico.

## Affected Users & Stakeholders

- **Users**: Desarrollador / investigador de modelos LSEC — entrena y evalúa clasificadores visuales y multimodales (`002-modelo-lstm`, `013-bistream-mobilenet-lstm`) sobre frames donde casi la mitad del lienzo son franjas negras, y prueba videos móviles verticales (`9:16`) con encuadre inconsistente respecto al dataset `16:9`.
- **Users**: Futuros usuarios de la app móvil `TraductorLSEC` — grabarán señas principalmente en formato vertical (`9:16`), por lo que la brecha visual entre videos horizontales de entrenamiento y verticales de captura degrada la generalización [source: `research.md`, `ASSUMPTION` en impacto final en app].
- **Stakeholders**: Equipo/autor del proyecto MIC LSEC — decide si asumir el costo de regenerar `dataset_out` (~1 hora) y reentrenar los modelos existentes manteniendo compatibilidad con los contratos vigentes.

## Goals

- Maximizar la proporción del lienzo `640×640` ocupada por la persona y su espacio sígnico (cabeza, torso, brazos y manos) tanto en videos horizontales (`16:9`) como verticales (`9:16`), sin deformar la relación de aspecto ni cortar las manos.
- Lograr que el encuadre adaptable se active de forma confiable en planos de medio cuerpo y señas unimanuales (sin depender de piernas/pies ni de ambas manos simultáneamente visibles).
- Evitar franjas negras excesivas en videos verticales y prevenir saltos bruscos de escala al inicio de clips cortos que contaminen el muestreo temporal.
- Mantener el tiempo de procesamiento dentro de márgenes operativos razonables y preservar la compatibilidad con los contratos y modelos consumidores existentes.

## Non-Goals

- Rediseñar las arquitecturas de los modelos clasificadores (`002-modelo-lstm`, `013-bistream-mobilenet-lstm`) ni modificar su lógica de entrenamiento o aumentación.
- Reemplazar MediaPipe Holistic por otro detector de manos o resolver fallos intrínsecos de detección de palma bajo *motion blur* extremo / vista de canto.
- Cambiar el conjunto de filtros visuales existentes (`gaussian`, `saturation`, `grayscale`, `focus`) ni implementar la captura en vivo dentro de la app Android (`android/`).
- Eliminar la necesidad de regenerar `dataset_out` para reflejar los cambios en las muestras existentes.

## Success Metrics

- **Tasa de activación del encuadre adaptable:** ≥ 95 % de las muestras válidas de `dataset_out` procesadas con encuadre adaptable en lugar de `full_frame_fallback` (baseline: **0.0 %**, `0/910` muestras).
- **Reducción de área de relleno negro en videos `16:9`:** mediana de área en *letterbox* ≤ 25 % en videos `16:9` sin recortar cabeza ni manos visibles (baseline: **43.8 %** en el 100 % de los 910 videos).
- **Acotación de relleno en videos verticales `9:16`:** nunca superar el porcentaje de relleno del *letterbox* estándar (`43.8 %`) en planos cerrados como `test_videos/short1.mp4`, y aplicar relleno exclusivamente en una sola dimensión (horizontal o vertical) (baseline: `43.8 %` en `full_frame_fallback`).
- **Estabilidad temporal sin salto inicial:** 0 % de salto brusco de escala entre el primer frame y los siguientes que sesgue el muestreo `motion`, manteniendo suavidad en las transiciones (baseline: frame 0 siempre en `full_frame_fallback` con salto al activarse EMA).
- **Tiempo de procesamiento:** mediana de duración por muestra sin superar +15 % respecto al flujo actual (`SC-006` de `005-encuadre-video`) (baseline: **3.85 s/video**, ~60.55 min totales para 910 videos).
- **Compatibilidad contractual y de consumidores:** 100 % de las muestras regeneradas validan contra los contratos de `framing.schema.json` y `metadata.schema.json`, y son consumibles sin errores por `002-modelo-lstm` (baseline: 100 % válido).
- **Impacto en clasificación *(cualitativo/pendiente)*:** mejora o mantenimiento de macro-F1 / accuracy en los modelos consumidores tras reentrenar con `dataset_out` regenerado (baseline: desconocido).

## Cost of Inaction

Si no se aborda el problema, los modelos visuales (`002-modelo-lstm` y el próximo `013-bistream-mobilenet-lstm`) seguirán entrenándose sobre frames donde el 43.8 % del área son franjas negras horizontales, reduciendo el detalle disponible de manos y rostro al escalar a `128×128` o `224×224`. Además, persistirá el desacople visual entre el dataset `16:9` (bandas horizontales) y las grabaciones móviles `9:16` (bandas verticales), y el mecanismo de encuadre adaptable implementado en `005-encuadre-video` seguirá inoperante en el 100 % del dataset.

## Open Questions

- [NEEDS CLARIFICATION: ¿Cuál es la mejora real en métricas de clasificación (macro-F1 / accuracy) al entrenar un modelo sobre el dataset con el nuevo encuadre frente a `full_frame_fallback`?]
