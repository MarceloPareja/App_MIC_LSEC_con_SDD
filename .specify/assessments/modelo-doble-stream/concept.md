# Concept: Clasificador de doble flujo para glosas LSEC

- **Slug**: modelo-doble-stream
- **Created**: 2026-12-29
- **Recommended option**: Option A — Líneas base medidas + evolución del doble flujo ligero existente

## Options

### Option A — Líneas base medidas + evolución del doble flujo ligero existente
- **Sketch**: Se miden primero las líneas base actuales sobre `dataset_augmented` (`vision_pipeline` en modo puntos/regiones y `002-modelo-lstm`) bajo el mismo conjunto reservado. Con esa evidencia, se evoluciona el enfoque multimodal ligero ya presente en `vision_pipeline` (rama recurrente sobre keypoints normalizados + rama convolucional ligera sobre regiones relevantes) para combinar ambas representaciones en un vector de características compartido antes del clasificador final, conservando la inferencia rápida en CPU, la portabilidad TFLite y el manejo de resultados indeterminados.
- **Appetite**: small–medium (1–2 semanas; incertidumbre media mientras no existan métricas base).
- **Trade-offs**: Minimiza el riesgo de sobreajuste en un dataset con ~1.32 videos originales por clase, preserva el objetivo de latencia `< 1 s`, mantiene compatibilidad con TFLite/Android y evita mantener un tercer clasificador en el repositorio. Sacrifica acceso visual al encuadre completo del video (opera sobre regiones focalizadas en manos/cara) y hereda las restricciones del paquete existente.
- **Rabbit holes**: Rediseñar el preprocesamiento de MediaPipe (ya cubierto por `two-pipelines`), incorporar extractores visuales incompatibles con TFLite ligero, o iterar indefinidamente hiperparámetros sobre clases con un solo video original.

### Option B — Modelo de doble flujo desacoplado sobre frames completos y keypoints
- **Sketch**: Se crea un clasificador independiente (separado de `vision_pipeline`, evolucionando `002-modelo-lstm` o en un módulo propio) que procesa en paralelo los frames completos mediante una rama CNN ligera y los keypoints de esos mismos frames mediante una rama LSTM. Ambas ramas producen vectores de características que se fusionan en un vector conjunto y alimentan un clasificador final de glosas, siguiendo de cerca el patrón conceptual de la imagen de referencia y consumiendo directamente `dataset_augmented`.
- **Appetite**: medium (2–4 semanas; incertidumbre alta por ajuste contra sobreajuste y costo de entrenamiento).
- **Trade-offs**: Aporta mayor fidelidad al concepto original de doble flujo sobre frames completos, desacoplamiento total respecto a `vision_pipeline` y flexibilidad para explorar estrategias de fusión y clasificación. Sacrifica simplicidad de mantenimiento (mantiene múltiples clasificadores), incrementa fuertemente el riesgo de sobreajuste con pocos videos por clase y compromete la latencia en CPU y la portabilidad a Android/TFLite.
- **Rabbit holes**: Adoptar un codificador Transformer completo con atención multicabeza (como en el diagrama de referencia) sin volumen de datos suficiente, entrenar extractores CNN profundos desde cero, o duplicar contratos de auditoría, particiones y evaluación ya existentes.

### Option C — No construir nueva arquitectura todavía (solo líneas base y curación de datos)
- **Sketch**: Se pospone cualquier modelo nuevo y se ejecuta una ronda estricta de medición de los modelos actuales sobre `dataset_augmented`, revisando además la validez semántica del espejado horizontal y el soporte mínimo de videos por clase antes de decidir si la brecha se debe a la arquitectura o a los datos.
- **Appetite**: small (días).
- **Trade-offs**: Costo mínimo, cero deuda arquitectónica nueva y ataque directo al mayor riesgo evidenciado (escasez de videos por clase). Sacrifica avanzar en la unificación de señales visuales y temporales si las líneas base efectivamente requieren una fusión más expresiva.
- **Rabbit holes**: Abrir un proyecto prolongado de recolección o re-etiquetado de videos antes de volver a evaluar el modelado.

## Recommendation

Se recomienda **Option A (Líneas base medidas + evolución del doble flujo ligero existente)**, condicionada a obtener primero las métricas base de los clasificadores actuales sobre `dataset_augmented`. Esta opción responde directamente a los objetivos de `problem.md` —aprovechar señales visuales y de keypoints, contener el sobreajuste con ~1.32 videos originales/clase, cumplir la latencia `< 1 s` y demostrar ganancia real frente a líneas base— sin multiplicar el costo de mantenimiento ni romper la ruta hacia TFLite/Android.

Si las líneas base demuestran que los recortes de regiones pierden contexto visual decisivo y el equipo confirma que el entorno objetivo es un backend con GPU (sin restricción de TFLite ligero), **Option B** pasa a ser la alternativa natural.

## Out of Scope (for the recommended option)

- Reconocimiento de señas continuas, segmentación automática de video continuo, construcción de oraciones y métricas WER.
- Bloques Transformer pesados o extractores 3D-CNN / Video Swin entrenados desde cero sobre el dataset actual.
- Cambios en el pipeline de captura, encuadre o extracción de landmarks de MediaPipe.
- Integración en producción con la app Android `TraductorLSEC` o despliegue en la nube en esta iteración.
- Versionado de videos reales, datasets o pesos entrenados en el repositorio.
- Eliminación o reemplazo inmediato de `002-modelo-lstm` antes de validar resultados comparativos.

## Assumptions to Validate

- Las métricas base sobre `dataset_augmented` mostrarán que la combinación de señal visual + keypoints mejora el desempeño frente a usar solo keypoints o solo el modelo `002-modelo-lstm`.
- La inferencia ligera en CPU/TFLite (`< 1 s`) sigue siendo una restricción prioritaria frente a ejecutar un modelo más pesado exclusivamente en GPU/backend.
- El usuario está dispuesto a evolucionar el clasificador multimodal existente en lugar de exigir un tercer paquete totalmente separado (o, en caso contrario, explicitará la preferencia por Option B en `/speckit-assess-decide`).
- Existe un subconjunto de clases con soporte suficiente de videos independientes (o un criterio acordado sobre las 320 clases) que permite evaluar generalización real sin memorizar aumentaciones.
- El efecto del espejado horizontal en `dataset_augmented` será verificado para asegurar que no introduce ruido de etiqueta en señas asimétricas.
