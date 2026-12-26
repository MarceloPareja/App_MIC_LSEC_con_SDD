# Implementation Plan: Clasificador de glosas individuales

**Branch**: `feature/006-clasificador-glosa` | **Feature**: `006-clasificador-glosas` | **Date**: 2026-12-23 | **Spec**: [spec.md](./spec.md)

**Input**: [Especificación de glosas individuales](./spec.md)

## Summary

Preparar secuencias MediaPipe de una sola seña, entrenar una red recurrente de diez unidades LSTM y exportar un artefacto TensorFlow Lite para inferencia local y validación de paridad. La salida identifica una glosa o un resultado indeterminado. La evaluación utiliza lexical level y fruits subset con separación verificable y revisión de etiquetas. Las oraciones y WER quedan fuera de esta iteración.

## Technical Context

**Language/Version**: Python 3.11 para entrenamiento, exportación e inferencia local.

**Primary Dependencies**: TensorFlow 2.16.1/Keras 3 como punto de partida reproducible, NumPy, Pydantic 2 y pytest. Reutilizar vision_pipeline y sus contratos. Verificar los operadores con el intérprete TFLite local.

**Storage**: Archivos locales versionados por esquema para configuración, vocabulario, particiones, informes y modelos. Datos sensibles, videos, cuadros, puntos identificables y pesos entrenados se guardan fuera del control de versiones.

**Testing**: Pruebas unitarias, de contrato, integración y regresión con pytest en vision_pipeline/tests. Comparación Keras/TFLite con entradas de referencia compartidas.

**Target Platform**: Prototipo local con entrenamiento e inferencia en Python conectado únicamente al pipeline MediaPipe. No se desplegará en línea ni se conectará a la app móvil en esta iteración.

**Project Type**: Biblioteca y CLI de clasificación dentro del pipeline Python.

**Performance Goals**: SC-004 exige respuesta en menos de un segundo para al menos el 95% de secuencias válidas después del último cuadro. Medir latencia p50/p95 y tasa de procesamiento del pipeline MediaPipe, la preparación y la inferencia por separado. Para SC-004 usar un reloj monotónico desde la disponibilidad del último keyframe y sus keypoints de MediaPipe hasta la emisión del resultado del clasificador. Registrar p50/p95, proporción menor de un segundo, equipo, configuración y calentamiento. SC-002 exige al menos 80% de exactitud sobre prueba elegible con indeterminadas como errores.

**Constraints**: Diez pasos temporales; siete unidades LSTM para manos y brazos y tres para cara y torso. Puntos por defecto, regiones de píxeles configurables de keyframes extraídos sin esqueletos dibujados. El núcleo del clasificador consume keyframes y keypoints ya delimitados, sin procesar videos completos. La utilidad opcional `probar-video` (`video_externo.py`) puede preparar keyframes desde un video externo reutilizando el pipeline MediaPipe y el muestreo del dataset para pruebas manuales, pero no forma parte del modelo ni de la evaluación. Evitar operadores Flex o personalizados en el artefacto TFLite base. Separar por video y hash, conservar juntas las variantes y documentar la limitación de no separar por intérprete.

**Scale/Scope**: El índice observado contiene 1.218 videos y cuatro variantes por video. La mayoría figura como parcial; cada variante requiere validación de cobertura. El tamaño del glosario evaluable se determina tras auditar independencia, etiquetas y calidad.

## Constitution Check

| Principio | Antes de investigación | Después del diseño |
|---|---|---|
| I. Cliente-servidor y MVC | El prototipo se limita a ejecución local | Desviación de alcance aprobada por el usuario en esta revisión para el prototipo local |
| II. Español | Cumple con nombres y documentación del equipo en español | Cumple. Se conservan nombres impuestos por APIs y formatos |
| III. Pruebas antes de implementación | Pruebas funcionales y de rendimiento previstas para el clasificador | Las pruebas locales preceden al código. Excepción de usabilidad aprobada por el usuario para este prototipo. Las pruebas de usabilidad se realizan exclusivamente en la app móvil según [001-app-movil-lsec](../001-app-movil-lsec/spec.md), especialmente SC-004, SC-005 y SC-007 |
| IV. Calidad y rendimiento | Cumple con medición y regresión previstas | Pruebas de compilación Python, conversión, paridad y benchmarks locales reproducibles previstas |
| V. UML y trazabilidad | Cumple con diagramas y referencias previstos | Cumple con diagramas de componentes, despliegue y secuencia incluidos |
| Privacidad | Cumple con exclusión de datos personales del repositorio | Cumple con inventarios seudonimizados y almacenamiento autorizado |

El principio I exige comunicación entre la app y un backend en la nube. Este clasificador es un prototipo de señas aisladas para comprobar el modelo base. El clasificador final tendrá un enfoque de señas continuas. El prototipo se ejecutará localmente, conectado únicamente al pipeline MediaPipe, sin despliegue en línea ni conexión con la app. El usuario aprobó mantener esta desviación de alcance en la revisión actual. La aprobación se limita al prototipo.

## Phase 0 — Research

[research.md](./research.md) documenta las decisiones sobre arquitectura, contratos existentes, particiones, conversión y métricas. Las excepciones de alcance de los principios I y III están aprobadas para esta iteración. Las verificaciones técnicas previstas siguen siendo necesarias antes de integrar. La revisión de etiquetas y la compatibilidad efectiva de operadores requieren evidencia durante la ejecución. signer_id no interviene en la partición del prototipo.

## Phase 1 — Design

- [data-model.md](./data-model.md) define muestras, particiones, entradas, artefactos y resultados.
- [contracts/entrada-salida.md](./contracts/entrada-salida.md) define tensores, estados, preprocesamiento y contrato de integración.
- [contracts/evaluacion.md](./contracts/evaluacion.md) define elegibilidad, métricas y criterios de publicación.
- [quickstart.md](./quickstart.md) describe la validación implementada y verificada en el prototipo local, y sus límites de privacidad y aceptación.

### Componentes UML

~~~plantuml
@startuml
component "Pipeline MediaPipe" as P
component "Importador de secuencias" as I
component "Preparador de entradas" as D
component "Red LSTM y entrenamiento" as R
component "Exportador TFLite" as E
component "Inferencia local" as S
component "Evaluador" as V
component "Herramienta de video externo (probar-video)" as H
artifact "Paquete de modelo" as M
P --> I : cuadros y metadatos
I --> D : secuencia
D --> R : tensores de entrenamiento
R --> E : modelo entrenado
E --> M : genera
S --> D : prepara entrada
S --> M : carga
V --> S : contrasta resultados
H --> P : video de prueba opcional
P --> H : keyframes delimitados
H --> S : infiere sobre secuencia preparada
@enduml
~~~

### Despliegue UML

~~~plantuml
@startuml
node "Equipo local" as PC {
  artifact "Pipeline Python / MediaPipe" as P
  artifact "Entrenamiento y exportación" as E
  artifact "Inferencia y evaluación local" as I
  artifact "Datos autorizados" as D
  artifact "Paquete TFLite" as M
  P --> D
  E --> D
  E --> M
  I --> M
}
@enduml
~~~

### Secuencia UML

~~~plantuml
@startuml
participant "Pipeline MediaPipe" as P
participant "Inferencia local" as S
participant "Preparador" as D
participant "Intérprete TFLite" as M
P -> S : secuencia de una seña
S -> D : validar y preparar
alt evidencia suficiente
  D --> S : tensor y cobertura
  S -> M : inferir
  M --> S : probabilidades
  S --> P : glosa o indeterminado y versión
else entrada inválida o insuficiente
  D --> S : motivo
  S --> P : error o indeterminado
end
@enduml
~~~

### Flujo opcional de prueba con video externo

`probar-video` es una herramienta de validación manual separada del núcleo del
clasificador. Parte de un video etiquetado colocado en `test_videos/` (ignorado por
Git), crea un manifiesto temporal aislado en `out/videos_externos/<video>/entrada/`,
ejecuta el pipeline MediaPipe Holistic y el muestreo de `config/dataset.json` para
producir `keypoints.json`, `metadata.json`, frames e `index.csv` en
`out/videos_externos/<video>/procesado/`, y luego invoca la misma inferencia local
sobre esa secuencia ya delimitada. No modifica `dataset/` ni `dataset_out/`, no
participa en entrenamiento ni evaluación y no versiona videos, frames ni resultados.
El núcleo del clasificador sigue consumiendo únicamente keyframes y keypoints.

## Project Structure

### Documentation

~~~text
specs/006-clasificador-glosas/
  spec.md
  plan.md
  research.md
  data-model.md
  contracts/entrada-salida.md
  contracts/evaluacion.md
  quickstart.md
~~~

### Source Code

Rutas implementadas en `vision_pipeline`:

~~~text
vision_pipeline/
  src/vision_pipeline/clasificacion/
    __init__.py
    datos.py
    importacion.py
    preparacion.py
    regiones.py
    auditoria.py
    particiones.py
    red.py
    entrenamiento.py
    exportacion.py
    evaluacion.py
    inferencia.py
    rendimiento.py
    video_externo.py
    cli.py
  config/clasificacion.json
  benchmarks/benchmark_pipeline.py
  tests/clasificacion_helpers.py
  tests/test_clasificacion_inferencia.py
  tests/test_clasificacion_contrato.py
  tests/test_clasificacion_interprete.py
  tests/test_clasificacion_regiones.py
  tests/test_clasificacion_auditoria.py
  tests/test_clasificacion_rendimiento.py
  tests/test_clasificacion_datos.py
  tests/test_clasificacion_preparacion.py
  tests/test_clasificacion_particiones.py
  tests/test_clasificacion_red.py
  tests/test_clasificacion_tflite.py
  tests/test_clasificacion_evaluacion.py
  tests/test_clasificacion_video_externo.py
  pyproject.toml
~~~

**Structure Decision**: El paquete implementado extiende `vision_pipeline` y comparte la preparación entre entrenamiento e inferencia (`datos.py`, `importacion.py`, `preparacion.py`). `rendimiento.py` y `benchmarks/benchmark_pipeline.py` miden el flujo local. `video_externo.py` es una utilidad opcional de prueba manual que reutiliza el pipeline MediaPipe para generar keyframes y no amplía el alcance del clasificador a videos completos. La conexión con la app, el backend, el despliegue en línea y la segmentación continua quedan fuera del alcance.

## Particiones del prototipo

Separar videos originales por hash con semilla fija. Para tres videos usar 2/3 para desarrollo y 1/3 para prueba. Para cuatro o más usar aproximadamente 3/4 para desarrollo y 1/4 para prueba. Desarrollo se divide en entrenamiento y validación. La regla de redondeo, los ejemplos y las restricciones se detallan en [evaluación](./contracts/evaluacion.md). No se exige signer_id y el informe declara la limitación por intérprete.

## Trazabilidad de validación

| Requisitos | Evidencia verificada en el prototipo |
|---|---|
| FR-001 a FR-005 | `test_clasificacion_datos.py`, `test_clasificacion_preparacion.py`, `test_clasificacion_regiones.py`, `test_clasificacion_contrato.py`: formatos 1.0/1.1, orden temporal, 450 valores, máscaras, ramas 7/3 y modo de regiones con entradas `[1,10,3,32,32,1]` |
| FR-006, FR-007, FR-011, FR-012 | `test_clasificacion_inferencia.py`, `test_clasificacion_interprete.py`, `test_clasificacion_tflite.py`: estados reconocido/indeterminado/inválido, paquete con hash y versión, reproducción de multiplicadores y paridad Keras/TFLite |
| FR-008, FR-009, FR-013, FR-014 | `test_clasificacion_auditoria.py`, `test_clasificacion_particiones.py`: raíces autorizadas, hashes, procedencia y unión del manifiesto por `sample_id`, revisión de equivalencias, separación global por video/hash, soporte mínimo de tres grupos y conflictos de etiqueta |
| FR-010, SC-002 | `test_clasificacion_evaluacion.py`: métricas por clase con indeterminadas como errores y evaluación bloqueada sin revisión humana o sin prueba elegible. El 80% de SC-002 queda pendiente de datos reales elegibles y revisión humana registrada; las pruebas sintéticas solo acreditan el flujo |
| SC-001, SC-003, SC-005 | `test_clasificacion_evaluacion.py` e `test_clasificacion_contrato.py`: estados válidos, separación entre particiones y resultados trazables con secuencia, versión y hash |
| SC-004 | `test_clasificacion_rendimiento.py` y `benchmarks/benchmark_pipeline.py --paquete ... --secuencia ...`: p50/p95, proporción menor de un segundo, reloj monotónico desde el último keyframe con keypoints, calentamiento y condiciones de ejecución |

**Límite de aceptación**: la implementación y las pruebas sintéticas están completas, pero
el 80% de SC-002 y la generalización entre intérpretes no pueden declararse cumplidos sin
datos reales autorizados, partición válida con al menos tres videos independientes por
glosa y revisión humana registrada de etiquetas. El informe devuelve `aceptable: false`
mientras falte esa evidencia. La medición definitiva de SC-004 con un paquete TFLite real
y una secuencia autorizada en el equipo de referencia también queda pendiente.

## Complexity Tracking

**Principio I — Arquitectura cliente-servidor y MVC.** El usuario aprobó en esta revisión la desviación para el prototipo local de señas aisladas. El clasificador final se orienta a señas continuas. El prototipo se conecta únicamente a MediaPipe, sin despliegue en línea ni conexión con la app.

**Principio III — Usabilidad.** El usuario aprobó que las pruebas de usabilidad se realicen exclusivamente en la app móvil, según su especificación. El prototipo conserva las pruebas funcionales y de rendimiento antes de implementar y la evidencia de ejecución antes de darlo por terminado.
