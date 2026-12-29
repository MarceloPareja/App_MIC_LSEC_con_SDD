# Problem Definition: Brecha entre precisión visual y eficiencia temporal en la clasificación de glosas LSEC

- **Slug**: modelo-doble-stream
- **Created**: 2026-12-29
- **Inputs used**: intake.md | research.md

## Problem Statement

Quien desarrolla y evalúa la clasificación de glosas individuales de LSEC sobre el dataset aumentado (320 clases con ~1.32 videos originales por clase en entrenamiento) enfrenta hoy una brecha entre dos alternativas aisladas con compromisos extremos: una prioriza ligereza e invarianza geométrica con capacidad representacional muy reducida y riesgo de perder detalles visuales finos, mientras la otra procesa secuencias visuales densas con alto costo computacional, latencia inviable en CPU y sin portabilidad ligera. Al no existir un enfoque equilibrado ni mediciones comparativas contra líneas base, no es posible saber si combinar señales visuales y geométricas mejora realmente el reconocimiento de glosas dentro de los límites operativos del proyecto.

## Affected Users & Stakeholders

- **Users**: Responsable técnico / desarrollador de ML del proyecto — necesita entrenar, evaluar y comparar de forma reproducible un clasificador de glosas que aproveche tanto información visual como de pose/movimiento sobre `dataset_augmented`, sin quedar atrapado entre falta de capacidad o latencia prohibitiva.
- **Users (futuros / indirectos)**: Personas usuarias de `TraductorLSEC` (comunidad sorda y oyente) — dependen de que las glosas se reconozcan con alta precisión y en tiempos útiles (`< 1 s`), sin falsas confirmaciones cuando la señal es ambigua. `[NEEDS CLARIFICATION: confirmar si el destino inmediato del clasificador es la app móvil Android, un backend con GPU o un prototipo local de evaluación]`
- **Stakeholders**: Responsables del proyecto LSECInterpret — deciden el alcance técnico, el presupuesto de cómputo/mantenimiento y el cumplimiento de la constitución del proyecto (arquitectura cliente-servidor, pruebas previas, trazabilidad y privacidad).

## Goals

- Lograr un reconocimiento más confiable de glosas individuales de LSEC que aproveche de forma complementaria la información visual de los cuadros y la dinámica geométrica de los keypoints.
- Evitar el sobreajuste severo pese al bajo número de videos independientes por clase en `dataset_augmented` (~1.32 videos originales por clase en entrenamiento).
- Mantener la inferencia dentro de límites prácticos de latencia y recursos acordes al entorno objetivo del proyecto.
- Contar con evidencia cuantitativa comparable frente a las líneas base existentes del repositorio antes de comprometer mantenimiento adicional.
- Conservar la reproducibilidad, la separación de particiones sin fugas y la trazabilidad exigidas por la constitución del proyecto.

## Non-Goals

- Reconocimiento de lenguaje de señas continuo, segmentación automática de video continuo o construcción de oraciones completas (y métricas asociadas como WER).
- Procesamiento de audio o integración directa en producción con la aplicación móvil Android en esta etapa `[NEEDS CLARIFICATION: confirmar si la exportación móvil queda fuera o dentro del alcance inicial]`.
- Modificar el pipeline de captura o preprocesamiento de MediaPipe ya cubierto por la evaluación `two-pipelines`.
- Versionar videos reales, datasets o pesos entrenados en Git (prohibido por las reglas de privacidad del proyecto).
- Reemplazar o eliminar de inmediato los modelos existentes sin antes demostrar mejora medible frente a ellos.

## Success Metrics

- **Exactitud y macro-F1 en prueba reservada**: alcanzar o superar las metas previas del proyecto (≥80 % exactitud sobre clases elegibles según spec 006; ≥0.70 macro-F1 según spec 005) y superar de forma medible a las líneas base actuales sobre el mismo split reservado (baseline: unknown — pendiente de medición real sobre `dataset_augmented`).
- **Control de sobreajuste**: brecha acotada entre desempeño en entrenamiento y prueba reservada sobre las clases evaluadas (baseline: unknown).
- **Latencia de inferencia (p95)**: responder en `< 1000 ms` en ≥95 % de las secuencias válidas en el entorno objetivo documentado (baseline: ~1.1–1.3 s/muestra en CPU a 64×64 para `002-modelo-lstm`, ~4× mayor a 128×128; unknown para `vision_pipeline`).
- **Integridad de particiones**: 0 % de fuga de muestras originales o variantes entre entrenamiento, validación y prueba (baseline: 0 % en ambos componentes actuales).
- **Reproducibilidad**: variación `< 1 %` en macro-F1 entre ejecuciones repetidas con la misma semilla (baseline: `delta_macro_f1 = 0.000000` verificado en `002-modelo-lstm`).
- **Trazabilidad de resultados (cualitativa)**: 100 % de las predicciones evaluadas vinculadas a versión de modelo, configuración efectiva y, si aplica, motivo explícito de rechazo/incertidumbre (baseline: implementado en `vision_pipeline`, ausente en `002-modelo-lstm`).

## Cost of Inaction

Si no se resuelve esta brecha, el proyecto permanece dividido entre dos clasificadores desconectados con compromisos opuestos: un modelo ligero cuya capacidad podría resultar insuficiente al escalar a 320 glosas (y cuyo modo visual `regiones` aún no ha sido medido en `dataset_augmented`), y un modelo visual denso que no puede desplegarse de forma ligera ni correr en tiempo real en CPU. Además, sin líneas base medidas ni una decisión fundamentada, el equipo corre el riesgo de invertir esfuerzo en mantener arquitecturas redundantes o integrar en el sistema un clasificador que no cumpla simultáneamente precisión y latencia.

## Open Questions

- [NEEDS CLARIFICATION: ¿Cuáles son la exactitud, macro-F1 y latencia reales obtenidas hoy por `vision_pipeline` (`puntos` y `regiones`) y por `002-modelo-lstm` sobre `dataset_augmented`?]
- [NEEDS CLARIFICATION: ¿Cuál es el entorno objetivo de ejecución (backend con GPU, CPU local o dispositivo móvil Android con TFLite)?]
- [NEEDS CLARIFICATION: ¿El nuevo enfoque debe evolucionar/reemplazar uno de los componentes actuales o coexistir como un tercer paquete independiente para experimentación?]
- [NEEDS CLARIFICATION: ¿Debe exigirse mecanismo de abstención (`indeterminado` por cobertura/confianza), glosario con evaluación BLEU, o ambos?]
- [NEEDS CLARIFICATION: ¿La evaluación inicial debe abarcar las 320 clases de `dataset_augmented` o solo clases con soporte mínimo de videos originales (p. ej. ≥3 videos)?]
- [NEEDS CLARIFICATION: ¿El espejado horizontal incluido en `dataset_augmented` es semánticamente válido para todas las glosas de LSEC evaluadas o introduce ruido de etiqueta?]
