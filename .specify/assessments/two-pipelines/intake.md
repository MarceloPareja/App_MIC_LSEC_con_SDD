# Idea Intake: Dos pipelines de MediaPipe separados para entrenamiento y app

- **Slug**: two-pipelines
- **Created**: 2026-12-26
- **Source**: pasted text
- **Type**: new-capability

## Idea (as captured)

> Use two different mediapipe pipelines, one for training, which will be connected to the neural network and will be highly manipulable and the user can decide on frame sampling, data augmentation and data normalisation techniques; it will receive the dataset videos as inputs. The other pipeline will be used by the app and it will only extract the keypoints, apply filters and normalize to enhance the detection and further classification; it will receive recorded videos or live video streams from the app as input.

## Restated

Se propone disponer de dos pipelines de MediaPipe distintos: uno orientado al entrenamiento, conectado a la red neuronal y configurable por el usuario en cuanto a muestreo de frames, aumento de datos y normalización, que recibe como entrada los videos del dataset; y otro utilizado por la app que solo extrae keypoints, aplica filtros y normaliza videos grabados o streams en vivo para mejorar la detección y la clasificación posterior.

## Origin & Context

- **Raised by**: [NEEDS CLARIFICATION: quién propone la idea]
- **Trigger**: [NEEDS CLARIFICATION: qué evento o necesidad motivó la propuesta]

## First-Glance Unknowns

- [NEEDS CLARIFICATION: ¿El pipeline de entrenamiento debe reutilizar los módulos existentes de `vision_pipeline/` (landmarks, filtros, acondicionamiento) o concebirse como un componente independiente?]
- [NEEDS CLARIFICATION: ¿Qué opciones concretas de muestreo de frames, aumento de datos y normalización debe exponer el pipeline de entrenamiento y mediante qué interfaz (CLI, archivo de configuración, API)?]
- [NEEDS CLARIFICATION: ¿El pipeline de la app se ejecuta en Android nativo o en el backend Python, y cómo se comparten o replican filtros y normalización entre ambos pipelines?]
- [NEEDS CLARIFICATION: ¿Qué tipos de videos grabados y streams en vivo debe soportar la app y con qué requisitos de rendimiento?]
- [NEEDS CLARIFICATION: ¿Cómo se asegura la consistencia de las transformaciones entre entrenamiento e inferencia para evitar desajuste entre ambos pipelines?]
