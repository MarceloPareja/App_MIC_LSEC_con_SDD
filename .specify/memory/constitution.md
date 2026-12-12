<!--
Sync Impact Report
==================
Version change: (none) → 1.0.0
Modified principles: N/A (constitución inicial)
Added sections: Core Principles (I–V), Restricciones Adicionales, Flujo de Desarrollo y Control, Governance
Removed sections: N/A
Follow-up TODOs: ninguno
-->

# App_MIC_LSEC_con_SDD Constitution

## Core Principles

### I. Reproducibilidad determinista (NON-NEGOTIABLE)

Todo entrenamiento y evaluación MUST ser reproducible: semilla fija registrada en la configuración,
`split.json` persistido y dependencias con versiones fijadas. Dos ejecuciones con la misma
configuración y semilla MUST producir métricas comparables (variación de macro-F1 menor al 1 %).
Los artefactos MUST incluir `run_config.json` con el commit, la semilla y los hiperparámetros usados.

**Rationale**: sin reproducibilidad no se puede auditar una mejora ni comparar arquitecturas.

### II. Integridad del dataset y splits sin fuga

Los datos de entrenamiento MUST provenir de `dataset_out/` generado por el pipeline 004, sin
reprocesar video ni reaplicar filtros. Todas las variantes de un mismo `sample_id` MUST permanecer
en el mismo split. Los splits MUST ser estratificados por clase y agrupados por muestra, y su
composición MUST quedar registrada en `split.json`.

**Rationale**: una fuga entre train/val/test infla las métricas y hace inválida la evaluación.

### III. Contratos versionados y trazabilidad de artefactos

Toda salida (glosario, métricas, configuración de corrida) MUST declarar `schema_version` y validarse
contra un esquema JSON. El glosario MUST contener exactamente una entrada por clase, con `name` y
`value` finitos. Cada corrida MUST producir un directorio identificable con modelo, historial,
métricas, matriz de confusión y glosario.

**Rationale**: los artefactos son consumidos por otras fases (app móvil, interpretador) y deben ser
estables y verificables.

### IV. Evaluación multicriterio

La evaluación MUST reportar, como mínimo: accuracy, precisión, recall, macro-F1, top-3 y **BLEU**
(BLEU-1 a BLEU-4 con suavizado) calculado sobre las muestras de prueba, comparando la interpretación
predicha con la referencia real. BLEU MUST reportarse por muestra y a nivel de corpus. Las métricas
MUST desglosarse por clase y acompañarse de matriz de confusión.

**Rationale**: la precisión por clase no captura qué tan cercana es la interpretación a la referencia
contextual; BLEU aporta esa medida de similitud secuencial.

### V. Reutilización y operación offline

El paquete MUST ser una CLI Python offline, ejecutable en CPU, que consuma el dataset existente y no
dependa de servicios externos ni de la app Android en esta fase. Se MUST reutilizar el contrato de
`keypoints.json`/`metadata.json` del 004 y evitar duplicar lógica de captura o filtrado.

**Rationale**: el objetivo es obtener un modelo entrenable y evaluable sin ampliar el alcance a
infraestructura móvil.

## Restricciones Adicionales

- **Stack**: Python 3.11/3.12, TensorFlow/Keras, NumPy, OpenCV, Pydantic 2, scikit-learn, pytest.
- **Datos**: variante `uniform` de `dataset_out/`, subsets `lexical_level` y `fruits_subset`.
- **Modelo**: `ConvLSTM2D → CNN refinadora → softmax`.
- **Salidas**: `best_model.keras`, `history.csv`, `metrics.json`, `confusion_matrix.png`,
  `glosario.json`, `split.json`, `run_config.json`.
- **Sin exportación móvil** en la versión 1; se evaluará TFLite/ONNX en una fase posterior.
- **Privacidad**: no se usan embeddings biométricos ni identificación de personas.

## Flujo de Desarrollo y Control

El desarrollo sigue Spec-Driven Development con Spec Kit 1.2.0 y la extensión `metricas`.
El orden obligatorio es: constitución → especificación → aclaración → plan → tareas → análisis →
implementación. Cada fase MUST registrar su sesión de métricas y los commits MUST usar el ámbito
`(005)` con trailer `Causa:` cuando se elimine o reescriba código. Una fase no MUST comenzar si la
anterior no está aprobada.

## Governance

Esta constitución prevalece sobre prácticas locales. Las enmiendas requieren documentación del
cambio, justificación y actualización de la versión según semver (MAJOR: eliminación o
redefinición de principios; MINOR: nuevo principio o guía sustancial; PATCH: aclaraciones).
Toda revisión MUST verificar el cumplimiento de los cinco principios. La complejidad añadida
MUST justificarse en `plan.md`; si un principio no puede cumplirse, se documenta la excepción y se
aprueba antes de implementar.

**Version**: 1.0.0 | **Ratified**: 2026-12-11 | **Last Amended**: 2026-12-11
