# Problem Definition: Preprocesamiento configurable y consistente entre el entrenamiento del clasificador y la app

- **Slug**: two-pipelines
- **Created**: 2026-12-26
- **Inputs used**: intake.md, research.md

## Problem Statement

Quien entrena el clasificador de glosas no puede ajustar de forma controlada y reproducible el muestreo de frames, el aumento de datos ni la normalización de los videos del dataset, y la app móvil carece de un flujo propio y consistente de extracción de keypoints y normalización para videos grabados o streams en vivo. En consecuencia, el reconocimiento de señas queda limitado a un prototipo local desconectado de la app y existe riesgo de que el preprocesamiento usado al entrenar no coincida con el que recibe el modelo en el video real capturado por la persona usuaria.

## Affected Users & Stakeholders

- **Users**: persona responsable de entrenar y evaluar el clasificador — hoy depende de una preparación fija (10 pasos temporales y normalización por hombros en configuración estática) y de cuatro variantes de muestreo predefinidas, sin control expuesto sobre aumento de datos; no puede experimentar de forma sistemática (fuente: `specs/006-clasificador-glosas/spec.md`, `vision_pipeline/config/clasificacion.json`).
- **Users**: persona usuaria final de la app LSEC — necesita que la seña capturada por cámara o video grabado se reconozca de forma fiable; la app versionada es mínima y no integra MediaPipe, y la captura en vivo quedó fuera de alcance en las especificaciones previas (fuente: `specs/001-app-movil-lsec/spec.md`, `android/app/build.gradle.kts`, `specs/004-filtro-mediapipe/spec.md`, `specs/005-encuadre-video/spec.md`).
- **Stakeholders**: equipo de desarrollo e investigación LSEC — decide alcance, prioriza y debe cumplir la constitución (pruebas, trazabilidad, privacidad y documentación en español).
- **Stakeholders**: persona responsable de la evaluación y calidad del modelo — requiere que particiones, variantes y transformaciones no introduzcan fugas de datos y que la exactitud reportada sea válida (fuente: `specs/006-clasificador-glosas/contracts/evaluacion.md`).
- **Stakeholders**: [NEEDS CLARIFICATION: patrocinador o dueño de producto que financie y priorice la iniciativa, y responsable de privacidad/cumplimiento si la app trata video real de personas].

## Goals

- Que la persona que entrena pueda controlar, documentar y reproducir las decisiones de muestreo, aumento de datos y normalización aplicadas al dataset, sin invalidar la evaluación ni las particiones.
- Que el reconocimiento sobre videos grabados y streams en vivo de la app utilice una normalización y un preprocesamiento equivalentes a los del entrenamiento, de forma verificable, para reducir el desajuste entre desarrollo y uso real.
- Alcanzar el desempeño y la latencia ya planteados para el clasificador de glosas (exactitud reservada y respuesta bajo umbral de tiempo), medidos en condiciones documentadas.
- Cubrir el flujo de entrada real de la app (video grabado y video en vivo) con trazabilidad y manejo explícito de incertidumbre.

## Non-Goals

- Segmentación de video continuo, composición de oraciones y medición de WER; esta iteración se limita a glosas individuales.
- Ampliar el vocabulario fuera de `lsec_lexical_level_1.0.0` (`lexical_level`) y `LSecFruits_subset`.
- Procesar la pista de audio del video.
- Cambiar la arquitectura base de la red o introducir cuantización como parte de esta definición.
- Versionar videos, frames, keypoints reales, modelos o datos personales en Git.
- [NEEDS CLARIFICATION: alcance de despliegue en backend/nube frente a ejecución local en la app].

## Success Metrics

- 100 % de las secuencias válidas de prueba produce una glosa o un estado indeterminado trazable (baseline: no medido con datos reales).
- Exactitud ≥ 80 % sobre muestras reservadas de clases elegibles, contando las indeterminadas como errores (baseline: desconocido; solo existen verificaciones con datos sintéticos).
- 0 videos originales, duplicados o variantes cruzan particiones de entrenamiento, validación y prueba (baseline: regla definida, sin evaluación formal validada con datos reales).
- ≥ 95 % de las secuencias válidas responde en menos de 1 s desde el último keyframe con keypoints hasta el resultado del clasificador (baseline: desconocido).
- Paridad de preprocesamiento medida: para un mismo video de referencia, entrenamiento e inferencia en la app producen valores normalizados equivalentes dentro de una tolerancia definida (baseline: no existe medición; la app no implementa el flujo).
- Cualitativo: la persona que entrena puede justificar y reproducir con la configuración registrada cada experimento de muestreo, aumento y normalización aplicado (baseline: configuración fija en JSON y variantes predefinidas).
- Cobertura de entradas de la app: porcentaje de sesiones válidas de video grabado y en vivo que llegan a extracción y normalización de keypoints sin error bloqueante (baseline: 0 %, no implementado en la app versionada).

## Cost of Inaction

El clasificador seguiría siendo un prototipo local aislado sin conexión con la app ni cobertura de video en vivo, y la experimentación con datos quedaría limitada a la configuración fija actual. Si la app se integrara más adelante sin una correspondencia verificada de preprocesamiento, el modelo podría degradarse en condiciones reales y restar confianza a las personas usuarias; mientras tanto, el costo real de la inacción no está cuantificado. — [ASSUMPTION: magnitud del impacto no medida; NEEDS CLARIFICATION: urgencia y disparador].

## Open Questions

- [NEEDS CLARIFICATION: ¿Quién es el usuario que configura muestreo, aumento y normalización y qué interfaz necesita (CLI, archivo de configuración, panel)?]
- [NEEDS CLARIFICATION: ¿Qué técnicas de aumento de datos y normalización concretas se requieren además de las ya existentes, y con qué justificación basada en datos?]
- [NEEDS CLARIFICATION: ¿El procesamiento de la app debe ejecutarse en Android (en dispositivo) o en el backend Python, y qué implicaciones de tamaño, latencia y privacidad se aceptan?]
- [NEEDS CLARIFICATION: ¿Qué requisitos de video grabado y stream en vivo (resolución, FPS, duración, delimitación de la seña, orientación, espejado) debe cumplir la app?]
- [NEEDS CLARIFICATION: ¿Cómo se garantiza que ambos flujos compartan exactamente la misma versión de normalización, filtros y preprocesamiento fotométrico, y cómo se versiona y valida esa paridad?]
- [NEEDS CLARIFICATION: ¿La propuesta reemplaza o complementa el pipeline existente y `probar-video`, y se permite refactorizar a módulos compartidos en lugar de duplicar?]
- [NEEDS CLARIFICATION: ¿Cómo se mantiene la regla de particiones y evaluación (variantes agrupadas por video, sin fugas) al exponer el aumento de datos como configurable?]
- [NEEDS CLARIFICATION: ¿Existe demanda validada o un caso de uso medible que justifique esta iniciativa frente a extender el pipeline único actual?]
