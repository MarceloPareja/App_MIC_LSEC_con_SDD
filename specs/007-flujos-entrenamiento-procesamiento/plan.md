# Implementation Plan: Flujos separados de entrenamiento y procesamiento

**Branch**: `007-flujos-entrenamiento-procesamiento` | **Date**: 2026-12-26 | **Spec**: [spec.md](./spec.md)

**Input**: [Especificación de flujos de entrenamiento y procesamiento](./spec.md) y requisitos adicionales de la persona usuaria para esta iteración: gráficos de métricas con scikit-learn, informes Markdown en `ejecuciones-modelo/` con espacio para capturas y guía `CONFIG_ENTRENAMIENTO.md`.

## Summary

Separar el prototipo de clasificación en dos flujos orquestados sobre un núcleo común versionado:

- **Flujo de entrenamiento**: recibe videos etiquetados del dataset, ejecuta la cadena de filtros y extracción MediaPipe existente con la estrategia de muestreo configurada, audita y particiona los grupos por video/hash con mínimo de dos videos independientes por glosa, genera copias aumentadas solo sobre keypoints de entrenamiento (técnicas individuales y combinaciones), entrena con epochs y splits configurables, exporta un paquete con la configuración efectiva y evalúa la partición de prueba.
- **Flujo de procesamiento**: recibe un video grabado o un stream en vivo, aplica la misma preparación registrada en el paquete del modelo, muestrea con la estrategia guardada en entrenamiento y devuelve la glosa, su confianza y la distribución completa de probabilidades por glosa. En stream en vivo delimita ventanas de 1 s.

Cada entrenamiento exitoso genera un informe Markdown en `ejecuciones-modelo/` con configuración efectiva, resultados, gráficos basados en scikit-learn/matplotlib y una carpeta `capturas/` con marcadores para insertar capturas de la ejecución. La configuración del flujo de entrenamiento y los comandos para operarlo se documentan en `CONFIG_ENTRENAMIENTO.md` en la raíz del repositorio.

**Criterio de calidad no bloqueante**: los valores de exactitud, precisión, exhaustividad y F1 obtenidos en cada entrenamiento se registran y visualizan como línea base para iterar; no son criterios bloqueantes para considerar cumplidos los requisitos del flujo. Parte del propósito del flujo de entrenamiento es refinar la clasificación y detección del modelo mediante prueba y error (ajustes sucesivos de filtros, muestreo, aumentación, epochs o splits). Solo los errores operativos o de contrato (configuración inválida, datos ilegibles, paquete incompleto, salida no escribible) bloquean una ejecución o invalidan su resultado.

## Technical Context

**Language/Version**: Python 3.11 para entrenamiento, exportación, evaluación y procesamiento local. El entorno principal del pipeline admite 3.11–3.13; el extra `clasificacion` fija TensorFlow 2.16.1, Keras 3.3.3 y NumPy `<2`.

**Primary Dependencies**: TensorFlow 2.16.1/Keras 3.3.3, TensorFlow Lite, MediaPipe Holistic, OpenCV, NumPy, Pydantic 2, pytest. Se agregan `scikit-learn>=1.4,<2` y `matplotlib>=3.8,<4` al extra `clasificacion` para generar gráficos y métricas visuales; el flujo de procesamiento no importa esas dependencias en su ruta de inferencia.

**Storage**: Archivos locales JSON/CSV de configuración, particiones, paquetes e informes. `dataset/`, `dataset_out*/`, `out/`, `ejecuciones-modelo/<ejecución>/` y pesos/paquetes `.tflite` quedan fuera de Git; solo se versionan plantillas y configuración no sensible.

**Testing**: `pytest` en `vision_pipeline/tests` con datos sintéticos o autorizados fuera de Git; pruebas nuevas de flujos, aumentación, particiones, informes, CLI y regresión de la suite 006. `python -m compileall -q src tests` como compuerta de compilación.

**Target Platform**: Backend Python local por línea de comandos, sin conexión con la app móvil en esta iteración. El flujo de procesamiento recibe video grabado (archivo) o stream en vivo (archivo, URL o índice de cámara/dispositivo).

**Project Type**: Biblioteca y CLI dentro de `vision_pipeline`, con orquestadores de flujo separados sobre los módulos existentes de dataset y clasificación.

**Performance Goals**: SC-003: la exactitud en muestras reservadas de clases elegibles (contando indeterminadas como errores) se reporta como métrica de referencia para refinamiento iterativo; el valor obtenido no es bloqueante para considerar cumplidos los requisitos, aunque se busca acercarse a ≥ 80 % como objetivo de mejora continua. SC-007: al menos 95 % de las secuencias válidas responde en menos de 1 s desde que MediaPipe entrega el último keyframe con keypoints hasta que el modelo emite el resultado, con entorno y condiciones de medición documentados en `vision_pipeline/benchmarks/README.md`; se registra también la tasa de procesamiento. La generación de gráficos/informes queda fuera de esa ruta y se mide aparte.

**Constraints**: 10–15 keyframes → 10 pasos × 450 valores; filtros `gaussian → saturation → grayscale → focus` antes de MediaPipe y misma imagen filtrada para keypoints/frames; aumentación solo sobre secuencias de keypoints; paquetes sin la estrategia de muestreo o preprocesamiento del flujo son rechazados por el flujo de procesamiento; particiones agrupadas por video original y hash, sin cruzar particiones; salidas de ejecución solo en raíces autorizadas e ignoradas por Git; los valores de exactitud/métricas de entrenamiento son informativos y no bloquean la aceptación ni generan `aceptable: false` por sí solos.

**Scale/Scope**: Dataset observado de 1.218 videos en `lexical_level` y `LSecFruits_subset` (valor de configuración `fruits_subset`); cada ejecución de entrenamiento selecciona una estrategia de muestreo y las técnicas de aumentación configuradas (hasta `2^k − 1` copias por muestra de entrenamiento). El vocabulario evaluable se determina tras auditoría y partición con mínimo de dos videos independientes por glosa.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principio | Antes de investigación | Después del diseño |
|---|---|---|
| I. Arquitectura cliente-servidor y MVC | El flujo de procesamiento se ejecuta como backend local Python; conexión con app móvil postergada por decisión de la persona usuaria y alcance de la especificación 007 | Cumple con desviación de alcance aprobada: separación de entrada, preparación, inferencia y respuesta en el backend local; no se introduce lógica de negocio en la app |
| II. Código y documentación en español | Nombres, comentarios, contratos y guía de configuración en español | Cumple. Se conservan términos de bibliotecas/formatos (`MediaPipe`, TFLite, JSON, Markdown) |
| III. Pruebas antes de implementación | Se definirán pruebas de flujo, aumentación, particiones, informes, CLI y regresión antes del código | Cumple. Pruebas funcionales, de rendimiento y regresión previstas; usabilidad móvil fuera de alcance conforme a 001/006 |
| IV. Calidad, regresión y rendimiento | `compileall`, suite completa y medición de latencia desde el último keyframe | Cumple. La suite 006 existente debe seguir pasando; se agregan pruebas de reporte y compatibilidad de paquetes |
| V. Diseño trazable con UML | Diagramas de componentes, despliegue y secuencia para ambos flujos | Cumple. Diagramas y matriz de trazabilidad incluidos en este plan |
| Privacidad | Sin videos, frames, keypoints reales, modelos ni capturas en Git | Cumple. `ejecuciones-modelo/` generado queda ignorado; solo se versiona plantilla; pruebas con datos sintéticos |

La desviación del principio I (backend local sin app móvil) ya fue aprobada para el prototipo en la especificación 006 y se mantiene en 007 según la decisión de la persona usuaria. No hay otras violaciones que justificar.

## Phase 0 — Research

[research.md](./research.md) documenta las decisiones sobre:

1. Orquestadores separados con núcleo de preprocesamiento compartido.
2. Configuración dedicada por flujo y compatibilidad con `dataset.json`/`clasificacion.json`.
3. Regla de particiones parametrizada (mínimo 2 videos, proporciones/regla heredada, validación opcional con declaración explícita).
4. Catálogo y semántica de aumentación sobre keypoints antes de normalizar.
5. Metadatos de flujo en el paquete del modelo para que procesamiento use la estrategia del entrenamiento.
6. Informes Markdown, gráficos con scikit-learn/matplotlib y almacenamiento ignorado por Git.
7. Delimitación de stream en ventanas de 1 s y manejo de ventanas incompletas.
8. Documentación operativa en `CONFIG_ENTRENAMIENTO.md`.

## Phase 1 — Design

- [data-model.md](./data-model.md): define configuración de flujos, muestra aumentada, partición parametrizada, bloque de flujo en el paquete, resultado de procesamiento, ejecución de modelo y ventana de stream.
- [contracts/configuracion-flujos.md](./contracts/configuracion-flujos.md): esquema de configuración, comandos CLI y precedencia de valores.
- [contracts/flujo-entrenamiento.md](./contracts/flujo-entrenamiento.md): etapas, particiones, aumentación, entrenamiento, exportación y criterios de evaluación.
- [contracts/flujo-procesamiento.md](./contracts/flujo-procesamiento.md): entradas video/stream, validación de paquete, salida JSON y errores.
- [contracts/informes-y-graficos.md](./contracts/informes-y-graficos.md): estructura de `ejecuciones-modelo/`, contenido del informe MD, gráficos y marcadores de capturas.
- [quickstart.md](./quickstart.md): escenarios ejecutables de validación y verificación.

### Componentes UML

~~~plantuml
@startuml
component "CLI vision_pipeline" as CLI
component "Flujo de entrenamiento" as FE
component "Flujo de procesamiento" as FP
component "Núcleo compartido de flujos" as NC
component "DatasetBuilder / filtros / MediaPipe" as DS
component "Aumentación de keypoints" as AU
component "Particiones y auditoría" as PA
component "Red LSTM / entrenamiento" as TR
component "Exportador de paquete" as EX
component "Evaluador" as EV
component "Gráficos e informes MD" as IF
component "Clasificador local TFLite" as CL
artifact "Config flujo entrenamiento" as CE
artifact "Config flujo procesamiento" as CP
artifact "Paquete de modelo" as PK
artifact "ejecuciones-modelo/" as EM

CLI --> FE
CLI --> FP
FE --> CE : lee
FE --> NC : configuración efectiva
FP --> CP : lee opciones de salida/ventana
FP --> NC : preparación registrada
FE --> DS : videos + filtros + muestreo
DS --> FE : keypoints/keyframes
FE --> PA : auditar y particionar
FE --> AU : copias solo entrenamiento
FE --> TR : entrenar con epochs/splits
TR --> EX : exportar
EX --> PK : genera con bloque de flujo
FE --> EV : evaluar prueba
EV --> IF : métricas y probabilidades
IF --> EM : informe.md + gráficos + capturas
PK --> CL : carga
FP --> DS : preparar video/ventana con config del paquete
FP --> CL : inferir
CL --> FP : glosa + probabilidades
@enduml
~~~

### Despliegue UML

~~~plantuml
@startuml
node "Equipo local (backend Python)" as PC {
  artifact "Dataset autorizado (fuera de Git)" as D
  artifact "CLI vision_pipeline" as CLI
  artifact "Flujo de entrenamiento" as FE
  artifact "Flujo de procesamiento" as FP
  artifact "Paquete TFLite (fuera de Git)" as PK
  artifact "ejecuciones-modelo/ (ignorado)" as EM
  artifact "Videos/streams de entrada" as V
  CLI --> FE
  CLI --> FP
  FE --> D : lee videos
  FE --> PK : genera
  FE --> EM : escribe informes
  FP --> PK : carga y valida
  FP --> V : lee video/stream
}
@enduml
~~~

### Secuencia de entrenamiento

~~~plantuml
@startuml
actor "Responsable del modelo" as U
participant "Flujo de entrenamiento" as FE
participant "DatasetBuilder + MediaPipe" as DS
participant "Auditoría/Particiones" as PA
participant "Aumentación" as AU
participant "Entrenamiento/Exportación" as TR
participant "Evaluador + Informes" as EV
U -> FE : config + videos del dataset
FE -> FE : validar config efectiva
FE -> DS : construir muestras con filtros y estrategia
DS --> FE : dataset_out temporal + variante estratégica
FE -> PA : auditar y particionar (mín. 2 videos)
PA --> FE : manifiesto congelado y exclusiones
FE -> FE : preparar entrenamiento/validación
FE -> AU : generar copias por técnica y combinación
AU --> FE : muestras aumentadas de entrenamiento
FE -> TR : entrenar (epochs/splits/semilla) y exportar paquete
TR --> FE : paquete + configuración efectiva
FE -> EV : evaluar prueba y generar métricas
EV --> U : informe.md + gráficos + ejecución en ejecuciones-modelo/
@enduml
~~~

### Secuencia de procesamiento

~~~plantuml
@startuml
participant "Cliente local (CLI)" as U
participant "Flujo de procesamiento" as FP
participant "Validador de paquete" as VP
participant "Pipeline MediaPipe + muestreo" as DS
participant "Clasificador TFLite" as CL
alt video grabado
  U -> FP : ruta de video (opcional inicio/fin)
  FP -> VP : validar paquete y bloque de flujo
  VP --> FP : estrategia/filtros/normalización registrados
  FP -> DS : preparar segmento completo
  DS --> FP : secuencia de keypoints
  FP -> CL : inferir secuencia preparada
  CL --> FP : glosa, confianza y probabilidades
  FP --> U : resultado JSON
else stream en vivo
  U -> FP : fuente de stream
  loop cada ventana de 1 s
    FP -> DS : preparar ventana con filtros y estrategia del paquete
    DS --> FP : secuencia o motivo de ventana no procesable
    FP -> CL : inferir si hay secuencia válida
    CL --> FP : resultado o indeterminado
    FP --> U : línea JSON por ventana
  end
end
@enduml
~~~

## Project Structure

### Documentation (this feature)

```text
specs/007-flujos-entrenamiento-procesamiento/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── checklists/
│   └── requirements.md
└── contracts/
    ├── configuracion-flujos.md
    ├── flujo-entrenamiento.md
    ├── flujo-procesamiento.md
    └── informes-y-graficos.md
```

### Source Code (repository root)

```text
CONFIG_ENTRENAMIENTO.md                    # guía operativa del flujo de entrenamiento
ejecuciones-modelo/
└── PLANTILLA_INFORME.md                   # plantilla versionada; ejecuciones generadas ignoradas

vision_pipeline/
├── config/
│   ├── dataset.json                       # configuración existente de filtros/muestreo MediaPipe
│   ├── clasificacion.json                 # configuración existente de red/umbrales
│   ├── flujo_entrenamiento.json           # NUEVO: configuración del flujo de entrenamiento
│   └── flujo_procesamiento.json           # NUEVO: salida y ventana de stream del procesamiento
├── pyproject.toml                         # scikit-learn y matplotlib en extra clasificacion
├── README.md                              # enlaces a CONFIG_ENTRENAMIENTO.md y nuevos comandos
├── src/vision_pipeline/
│   ├── cli.py                             # NUEVOS subcomandos flujo-entrenamiento / flujo-procesamiento
│   ├── dataset/                           # reutilizado sin duplicar filtros, MediaPipe ni muestreo
│   ├── filters/                           # cadena existente gaussian→saturation→grayscale→focus
│   └── clasificacion/
│       ├── cli.py                         # comandos 006 conservados por compatibilidad
│       ├── datos.py                       # modelos existentes; sin romper contratos 006
│       ├── entrenamiento.py               # soporte de validación vacía declarada y métricas de historial
│       ├── exportacion.py                 # guarda bloque flujo_entrenamiento en metadata.json
│       ├── evaluacion.py                  # conserva probabilidades para trazabilidad/gráficos
│       ├── inferencia.py                  # método de inferencia con probabilidades completas
│       ├── particiones.py                 # regla parametrizada, mínimo 2, validación opcional
│       ├── video_externo.py               # extracción de utilidades reutilizables sin romper probar-video
│       └── flujos/                        # NUEVO paquete de orquestación
│           ├── __init__.py
│           ├── configuracion.py           # carga/valida configs y configuración efectiva
│           ├── comun.py                   # preparación compartida, metadata de flujo y versionado
│           ├── aumentacion.py             # catálogo geométrico sobre secuencias de keypoints
│           ├── flujo_entrenamiento.py    # orquestador de entrenamiento
│           ├── flujo_procesamiento.py    # orquestador de video/stream con ventanas de 1 s
│           ├── graficos.py               # scikit-learn/matplotlib con backend Agg
│           └── informes.py               # informe MD, configuración, métricas y capturas
├── benchmarks/                            # mediciones de latencia existentes
└── tests/
    ├── clasificacion_helpers.py
    ├── test_clasificacion_*.py            # regresión 006 sin cambios de comportamiento
    ├── test_flujos_configuracion.py       # NUEVAS pruebas de validación de config
    ├── test_flujos_particiones.py
    ├── test_flujos_aumentacion.py
    ├── test_flujos_entrenamiento.py
    ├── test_flujos_procesamiento.py
    ├── test_flujos_informes.py
    └── test_flujos_cli.py
```

**Structure Decision**: Se crea el paquete `vision_pipeline.flujos` con dos orquestadores independientes (`flujo_entrenamiento.py` y `flujo_procesamiento.py`) y un núcleo común (`configuracion.py`, `comun.py`) que reutiliza `DatasetBuilder`, filtros, MediaPipe, preparación por hombros, red LSTM, exportación TFLite y evaluación existentes. Los comandos 006 permanecen disponibles como API interna y compatibilidad; los nuevos comandos de la CLI principal exponen los dos flujos.

## Alcance adicional de esta iteración

Los requisitos indicados al planificar se incorporan así:

| Requisito adicional | Diseño en el plan |
|---|---|
| Métricas acompañadas de representaciones visuales, de preferencia con scikit-learn | Módulo `flujos/graficos.py`: matriz de confusión con `ConfusionMatrixDisplay`, curvas precision-recall/ROC por clase con `PrecisionRecallDisplay`/`RocCurveDisplay` cuando haya probabilidades, y gráficos comparativos por clase e historial de entrenamiento con matplotlib usando datos de `sklearn.metrics`. Backend `Agg`, sin bloquear inferencia |
| Informes Markdown en `ejecuciones-modelo/` con configuración, resultados y espacio para capturas | `flujos/informes.py` crea `ejecuciones-modelo/<AAAAMMDD-HHMMSS>-<version>-<hash8>/informe.md`, `configuracion_efectiva.json`, `metricas_evaluacion.json`, `graficos/` y `capturas/` con marcadores Markdown para insertar capturas. Plantilla versionada en `ejecuciones-modelo/PLANTILLA_INFORME.md`; ejecuciones reales ignoradas por Git |
| Detalle claro de comandos y archivos configurables en `CONFIG_ENTRENAMIENTO.md` | Documento en raíz con instalación, archivos `config/flujo_entrenamiento.json`, `config/dataset.json` (filtros/muestreo) y `config/clasificacion.json` (red/entrenamiento), precedencia, ejemplos de muestreo/aumentación/splits/epochs, comando de ejecución, ubicación de informes y cómo insertar capturas. Enlaces desde `vision_pipeline/README.md` |

## Trazabilidad de validación

| Requisitos/escenario | Componente y evidencia prevista |
|---|---|
| FR-001, FR-003, FR-004, FR-013 | `flujos/comun.py` reutiliza `DatasetBuilder`/filtros/MediaPipe con la misma configuración efectiva; pruebas de que el paquete registra filtros y estrategia y que procesamiento usa la misma preparación |
| FR-002, FR-011, FR-019, FR-020 | `flujo_entrenamiento.py`, `informes.py`; evaluar con `evaluacion.py`; informe JSON/MD con métricas, exclusiones, bloqueos y configuración; pruebas de entradas inválidas sin salida parcial |
| FR-005, FR-014 | `configuracion.py` valida estrategia de muestreo; `exportacion.py` guarda estrategia; `flujo_procesamiento.py` la lee del paquete y rechaza paquetes sin ella o incompatibles |
| FR-006, FR-023 | `aumentacion.py` aplica catálogo geométrico solo a keypoints de entrenamiento; genera `2^k−1` copias por subconjuntos no vacíos con semilla; pruebas de rangos, determinismo, agrupación y no aplicación a validación/prueba |
| FR-007, FR-009, FR-022, SC-008 | `particiones.py` y `flujo_entrenamiento.py`: mínimo 2 videos, exclusiones con 1 video, regla/proporciones configurables, semilla reproducible, caso N=2 con 1 entrenamiento/0 validación/1 prueba |
| FR-008, SC-004 | `particiones.py` agrupa globalmente por video original/hash e incluye variantes y aumentaciones en el mismo grupo; pruebas de no fuga |
| FR-010, FR-015, FR-016, FR-017, FR-018 | `exportacion.py` incluye bloque de flujo; `inferencia.py` expone probabilidades; `flujo_procesamiento.py` usa normalización/orden del paquete y devuelve resultado completo o indeterminado con motivo |
| FR-012, SC-006 | `flujo_procesamiento.py`: video grabado y stream con ventanas de 1 s; ventana incompleta no confirma glosa; pruebas con video sintético y stream simulado |
| FR-021 | `.gitignore` para `ejecuciones-modelo/` generado, `out/`, `dataset_out*`; pruebas de rutas autorizadas y ausencia de datos reales en el repositorio |
| SC-001, SC-003, SC-007, SC-009, SC-010 | Suite nueva + regresión; ejecución del benchmark existente con latencia y tasa de procesamiento en el entorno de referencia documentado; informe trazable por solicitud/ventana/modelo/configuración; pruebas de errores accionables. SC-003 se verifica como métrica reportada (con indeterminadas como errores), no como umbral bloqueante |
| Requisitos adicionales de gráficos/informes/documentación (FR-024, FR-025, FR-026, SC-011) | `test_flujos_informes.py` verifica `informe.md`, gráficos PNG con scikit-learn/matplotlib, secciones y carpeta `capturas/` con marcadores; prueba de contenido y comandos de `CONFIG_ENTRENAMIENTO.md`; verificación de `.gitignore` |

**Límite de aceptación**: Las pruebas sintéticas acreditan el flujo, particiones, aumentación, informes y manejo de errores. Los valores de exactitud (referencia SC-003) son métricas de línea base para refinamiento iterativo y **no bloquean** la aceptación de requisitos: una exactitud baja se registra en el informe con sus gráficos y recomendaciones de mejora, sin marcar la ejecución como fallida ni impedir que el flujo se considere implementado. La latencia SC-007 en el entorno de referencia y la revisión de resultados reales SC-009 requieren datos autorizados fuera de Git y una ejecución de medición; el informe declara esas mediciones o su ausencia como limitación no bloqueante para la aceptación funcional.

## Dependencias y orden de implementación

1. Pruebas de configuración, particiones y aumentación (definir expectativas antes del código).
2. `configuracion.py`, `particiones.py` parametrizado, `aumentacion.py`.
3. Orquestador de entrenamiento, exportación con bloque de flujo, evaluación con probabilidades.
4. `graficos.py`, `informes.py`, plantilla y `.gitignore`.
5. Flujo de procesamiento (video y stream), inferencia con probabilidades completas.
6. Comandos CLI, `CONFIG_ENTRENAMIENTO.md`, actualización de README.
7. Pruebas de integración/regresión, `compileall`, ejecución completa con datos sintéticos y verificación de no contaminación de Git.

## Complexity Tracking

| Violación o complejidad | Motivo | Alternativa simple rechazada |
|---|---|---|
| Principio I: backend local sin app móvil | Prototipo local aprobado por la persona usuaria; conexión móvil postergada a iteraciones futuras | Implementar MediaPipe y flujo en Android queda fuera de alcance y no está previsto en la app actual |
| Doble orquestación de flujos | Requisito explícito de dos flujos separados con contrato distinto (entrenamiento vs. procesamiento) | Un único comando monolítico impediría mantener la separación y el uso de la estrategia registrada en el paquete |
| Copias de aumentación por subconjuntos | Decisión de la persona usuaria: técnicas individuales y combinaciones (hasta `2^k−1` copias) | Aplicar solo una técnica aleatoria por epoch reduciría la cobertura solicitada y la auditabilidad |
| Gráficos con scikit-learn/matplotlib | Requisito explícito de representaciones visuales de métricas | Depender solo de tablas JSON incumpliría el requisito de visualización |
