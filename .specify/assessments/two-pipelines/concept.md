# Concept: Dos flujos de MediaPipe con preprocesamiento compartido y versionado

- **Slug**: two-pipelines
- **Created**: 2026-12-26
- **Recommended option**: A — Dos flujos separados sobre un núcleo de preprocesamiento compartido

## Options

### Option A — Dos flujos separados sobre un núcleo de preprocesamiento compartido
- **Sketch**: Quien entrena dispone de un flujo de entrenamiento configurable (muestreo de frames, aumento de datos y normalización elegibles y registrados por experimento), mientras la app usa un flujo ligero que solo extrae keypoints, aplica los filtros acordados y normaliza videos grabados o en vivo. Ambos flujos son experiencias distintas, pero comparten una definición versionada de normalización y preprocesamiento que se verifica por paridad, de modo que lo ajustado en entrenamiento sea reproducible en la app.
- **Appetite**: medium
- **Trade-offs**: Gana configurabilidad real para entrenamiento y consistencia verificable entre desarrollo y app, reutilizando piezas ya existentes (pipeline con cámara/archivo, normalización por hombros, variantes de muestreo). Sacrifica la libertad total de dos implementaciones independientes y exige disciplina de versionado y pruebas de paridad. Riesgo principal: la app Android aún no tiene dependencia MediaPipe ni flujo de captura implementado; también queda por definir si el flujo de app corre en dispositivo o en backend.
- **Rabbit holes**: Convertir la configurabilidad de aumento en un marco genérico de experimentos; duplicar normalización entre lenguajes (Python/Kotlin) sin contrato de paridad; exponer aumento de datos antes de resolver que no rompa particiones ni fugue información; añadir MediaPipe a la app sin definir antes el alcance dispositivo/backend y el rendimiento.

### Option B — Dos pipelines MediaPipe totalmente independientes
- **Sketch**: Un pipeline dedicado exclusivamente al entrenamiento, altamente manipulable por la persona que entrena, conectado a la red neuronal; y otro pipeline independiente dentro de la app que solo extrae keypoints, filtra y normaliza video grabado o en vivo. Cada uno evoluciona con su propio código y configuración, sin núcleo compartido.
- **Appetite**: large
- **Trade-offs**: Maximiza la especialización de cada flujo y se acerca literalmente a la idea original. A cambio, duplica lógica ya existente (selección temporal, normalización, filtros, versionado fotométrico) y aumenta el riesgo de que entrenamiento y app diverjan en silencio, además de sumar mantenimiento y pruebas dobles. La integración con la app sigue siendo incierta (sin MediaPipe en Gradle, sin flujo de captura en la app versionada).
- **Rabbit holes**: Divergencia de normalización entre ambos pipelines; doble mantenimiento de filtros y versiones de MediaPipe; intentar cubrir dos plataformas (Python y Android) y todas las opciones de aumento/normalización en un solo esfuerzo; ausencia de datos que justifiquen la flexibilidad total.

### Option C — Configurabilidad de entrenamiento sin flujo de app
- **Sketch**: La persona que entrena obtiene control documentado y reproducible sobre muestreo, aumento de datos y normalización en el pipeline actual, y se mantiene la herramienta `probar-video` para ensayos manuales. La app no recibe un flujo de extracción/normalización en esta iniciativa; su integración se posterga.
- **Appetite**: small
- **Trade-offs**: Es lo más pequeño que entrega valor verificable en entrenamiento y evita tocar la app y su falta de infraestructura MediaPipe. Sacrifica el objetivo de cubrir video grabado y en vivo desde la app y la paridad entrenamiento-app, por lo que no cumpliría las métricas de cobertura de entradas de la app ni la meta de reconocimiento en uso real.
- **Rabbit holes**: Que la configurabilidad se quede en utilidades internas sin criterio de reproducibilidad; postergar indefinidamente la brecha de paridad con la app; sentir que el problema queda resuelto cuando solo se cubrió la mitad.

## Recommendation

Recomendar **Option A** (apetito medium). Es la única opción que atiende a la vez los goals de configurabilidad reproducible en entrenamiento y de preprocesamiento equivalente en la app, que son los que sostienen las métricas de exactitud reservada, paridad de preprocesamiento y cobertura de video grabado/en vivo. Reutiliza lo que ya funciona en el repo (pipeline con fuente cámara/archivo, preparación determinista por hombros, variantes de muestreo y `probar-video`) en lugar de recrearlo. Option B cumple la letra de la idea, pero la evidencia del repositorio señala que duplicar pipelines agrava el riesgo de divergencia y el coste de mantenimiento sin demanda validada; Option C es un buen primer paso si se decide reducir apetito, pero por sí sola no cubre el problema de la app. Si el alcance dispositivo/backend de la app o la demanda no se aclaran en la validación, la decisión debería reconsiderar reducir a Option C o no proceder.

## Out of Scope (for the recommended option)

- Segmentación de video continuo, composición de oraciones y medición de WER; se mantienen glosas individuales.
- Ampliar el vocabulario fuera de `lsec_lexical_level_1.0.0` (`lexical_level`) y `LSecFruits_subset`.
- Procesar la pista de audio del video.
- Cambiar la arquitectura base de la red o introducir cuantización.
- Versionar videos, frames, keypoints reales, modelos o datos personales en Git.
- Panel gráfico de configuración para entrenamiento (basta una interfaz acotada por definir en especificación: CLI/archivo de configuración).
- [NEEDS CLARIFICATION: despliegue en backend/nube frente a ejecución local en dispositivo, y su relación con el backend de inferencia de la app].

## Assumptions to Validate

- Existe demanda real de la persona que entrena por ajustar muestreo, aumento y normalización más allá de las cuatro variantes actuales; hoy no hay entrevistas ni métricas de uso.
- La app puede incorporar extracción de keypoints para video grabado y en vivo dentro del apetito medium, o bien delegarla en un servicio compartido; falta definir plataforma y presupuesto.
- La paridad de preprocesamiento puede definirse y comprobarse con un contrato versionado verificable entre Python y la app sin volver a dibujar el esqueleto ni alterar la alineación de puntos.
- Las técnicas de aumento y normalización que se expongan pueden acotarse sin romper las reglas de particiones ni la evaluación reservada.
- El rendimiento esperado (respuesta en menos de 1 s desde el último keyframe) sigue siendo alcanzable con el flujo de app acordado y un entorno de referencia documentado.
- La persona responsable del producto acepta un apetito medium y la deuda temporal de mantener un núcleo compartido versionado.
