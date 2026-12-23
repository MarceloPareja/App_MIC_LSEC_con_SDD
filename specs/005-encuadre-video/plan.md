# Implementation Plan: Encuadre adaptable de video para LSEC

**Branch**: `005-encuadre-video` | **Date**: 2026-12-15 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/005-encuadre-video/spec.md`

## Summary

Extender el acondicionamiento de videos del paquete `vision_pipeline` para que acepte
proporciones 16:9 y 9:16, normalice la orientación antes de calcular la geometría y siga al
signante sin cortar manos ni torso. El primer análisis parte del cuadro completo; a partir de los
landmarks del cuadro analizado anterior, una geometría adaptativa y suavizada calcula el recorte
del cuadro siguiente. Si faltan landmarks fiables o el recorte amenaza el área de señas, el
encuadre se amplía o vuelve a conservar el cuadro completo. La misma geometría alimenta MediaPipe,
la selección de cuadros, el video `processed.mp4` y sus metadatos. Se conserva la salida estándar
640×640 y no se añade una segunda inferencia por cada cuadro.

## Technical Context

**Language/Version**: Python 3.10–3.13 (declarado en `vision_pipeline/pyproject.toml`)

**Primary Dependencies**: OpenCV 4.x (`opencv-contrib-python`), MediaPipe Tasks Holistic,
NumPy y Pydantic 2; se reutilizan las dependencias actuales, sin añadir paquetes.

**Storage**: Archivos locales. Entrada de video; salida en `dataset_out/` con `processed.mp4`,
cuadros, keypoints y `metadata.json`. No se añade base de datos ni almacenamiento remoto.

**Testing**: `pytest` en `vision_pipeline/tests/`. Primero se escriben pruebas unitarias de
geometría y encuadre, luego pruebas de integración del analizador/exportador, contrato de metadatos,
regresión y benchmark reproducible.

**Target Platform**: Herramienta Python de procesamiento por lotes en Windows de desarrollo y
Linux de ejecución; entrada pregrabada, sin captura en vivo en este alcance.

**Project Type**: Biblioteca y CLI de preparación de datos para el filtro MediaPipe existente.

**Performance Goals**: En siete ejecuciones pareadas por clip y orientación, la mediana de duración total no supera en más del 15% la línea base (SC-006). Cada benchmark registra latencia total y p50/p95 de procesamiento por cuadro y de inferencia, además de FPS efectivo del pipeline/análisis y de inferencia, con equipo, versiones, resolución y configuración. Se conserva el análisis a 15 FPS objetivo y el límite de 40 cuadros de análisis de `config/dataset.json`.
**Constraints**: Proporciones objetivo 16:9 y 9:16 con tolerancia de 2%; salida estándar
640×640 sin deformación; orientación por cuadro coherente con metadatos de rotación; recorte
suavizado basado en pose y manos; ampliar o conservar el cuadro completo si hay riesgo de perder
una seña; mantener compatibilidad del flujo anterior para otras proporciones; la geometría debe
ser idéntica para análisis y exportación; no modificar inferencia lingüística ni la aplicación
móvil; procesar solo videos autorizados; código y documentación nuevos en español.

**Scale/Scope**: Una muestra de video pregrabado por ejecución de análisis y construcción del
dataset existente (1.218 videos inventariados en la funcionalidad anterior). Se limita a
`VideoConditioner`, `VideoAnalyzer`, `DatasetBuilder` y los artefactos de salida del paquete
`vision_pipeline`; no incorpora nuevas rutas del backend ni cambia el contrato móvil.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Gate | Evidence required by the constitution | Result |
|---|---|---|
| G1. Código y documentación en español | Los nombres y comentarios nuevos, los contratos y las guías de validación se redactan en español; se conservan nombres impuestos por bibliotecas y formatos | PASS |
| G2. Pruebas definidas antes del código | Casos unitarios, integración, usabilidad y benchmark se especifican antes de implementación | PASS |
| G3. Regresión y compilación | Se repiten las suites afectadas después del cambio; no se integra si falla compilación o regresión | PASS |
| G4. Privacidad | La validación usa videos sintéticos o autorizados; los videos personales no se confirman en el repositorio | PASS |
| G5. Diseño UML | [uml/encuadre.puml](./uml/encuadre.puml) describe componentes e interacciones; T022 actualiza orientación, encuadre, fallbacks, errores y exportación | PASS con actualización obligatoria antes de cierre |
| G6. Revisión y trazabilidad | Los cambios referencian `005-encuadre-video`, se documentan en español y se confirman en unidades lógicas | PASS |

No se identifican violaciones de la constitución. No se requiere `Complexity Tracking`.

**Reevaluación postdiseño (Fase 1)**: PASS. El modelo y el contrato registran la orientación y
la geometría por cuadro; el quickstart define regresión, pruebas de usabilidad y medición de
rendimiento; UML cubre componentes e interacción. La implementación puede proceder sin cambiar
la arquitectura móvil/backend ni almacenar videos personales en el repositorio.

## Project Structure

### Documentation (this feature)

    specs/005-encuadre-video/
    ├── spec.md
    ├── plan.md
    ├── research.md
    ├── data-model.md
    ├── quickstart.md
    ├── acceptance-set.json  # manifiesto: 8 clips mínimos, sin videos ni datos personales
    ├── contracts/
    │   ├── metadata.schema.json
    │   └── framing.schema.json
    └── uml/
        └── encuadre.puml

### Source Code (existing project)

    vision_pipeline/
    ├── src/vision_pipeline/
    │   ├── geometry.py                    # reutilizar y extender Transform
    │   └── dataset/
    │       ├── conditioning.py             # orientación y encuadre por cuadro
    │       ├── analyzer.py                 # landmarks anteriores y traza geométrica
    │       ├── builder.py                  # repetición determinista al exportar
    │       ├── models.py                   # metadatos de encuadre
    │       └── export.py                   # serialización del nuevo contrato
    ├── config/dataset.json                # conservar 640×640; opciones de encuadre
    ├── tests/
    │   ├── test_geometry.py
    │   ├── test_dataset_conditioning.py
    │   ├── test_dataset_analyzer.py
    │   ├── test_dataset_builder.py
    │   ├── test_dataset_contracts.py
    │   └── test_dataset_errors.py
    └── benchmarks/benchmark_dataset.py

**Structure Decision**: Se reutiliza el único paquete Python existente. La decisión de encuadre
temporal reside en `dataset/conditioning.py`, junto a la normalización de orientación y la cadena
de filtros. `geometry.py` proporciona transformaciones puras. El analizador registra los
transformados por cuadro para que el builder los replique durante la exportación. No se añade un
servicio, paquete ni dependencia.

## Design and Implementation Order

1. **Pruebas primero**: agregar pruebas unitarias de orientación efectiva, detección de proporción,
   creación y límites del recorte, conversión de landmarks al video de origen, suavizado, ampliación
   al acercarse las manos al borde y fallback a cuadro completo.
2. **Geometría pura**: calcular dimensiones visibles después de rotación; reconocer 16:9 y 9:16
   dentro de la tolerancia; mantener la ruta geométrica anterior para otras proporciones.
3. **Encuadre temporal**: empezar con cuadro completo en lienzo 640×640. Usar los landmarks pose y
   manos del último cuadro analizado para definir la ventana del siguiente; suavizar posición y
   escala. Si falta pose o cualquiera de las manos, hay puntos fuera de cuadro o la ventana
   amenaza el área de señas, ampliar o volver al cuadro completo. Mantener el mismo encuadre entre
   cuadros analizados hasta actualizarlo.
4. **Integración**: hacer que el analizador y el builder usen la misma secuencia de transformaciones
   por índice de cuadro. MediaPipe y los filtros reciben la imagen que luego se almacena en cache,
   se muestrea y se escribe en `processed.mp4`.
5. **Contrato y documentación**: emitir metadatos de encuadre y traza de geometría, leer salidas
   previas de metadata 1.0 y escribir metadata 1.1 para nuevas muestras; actualizar el validador,
   los esquemas completos de metadata y encuadre, pruebas, guía de uso y UML.
6. **Validación final**: compilar y ejecutar regresión tras cada historia; ejecutar suite completa, validar metadata 1.0/1.1, evaluar el conjunto de aceptación, actualizar UML y completar benchmark y revisión de usabilidad.

## Test Design (before implementation)

| ID | Tipo | Caso y resultado esperado |
|---|---|---|
| T1 | Unitario | 16:9 y 9:16 dentro de ±2% se clasifican correctamente; relaciones fuera de tolerancia conservan la ruta anterior. |
| T2 | Unitario | Rotaciones 0°, 90°, 180° y 270° se normalizan antes de medir proporción; no se aplica rotación doble. |
| T3 | Unitario | Un recorte que contiene pose, brazos y ambas manos se ajusta al lienzo sin deformar; la conversión de landmarks vuelve a coordenadas correctas del origen. |
| T4 | Unitario | Manos cercanas al margen causan ampliación de la ventana o cuadro completo antes de un paneo repentino o recorte. |
| T5 | Unitario | Detección ausente, de baja confianza o con puntos fuera de cuadro conserva el contenido completo. |
| T6 | Integración | Cada cuadro se detecta con el mismo transformado que se guarda en cache y `processed.mp4`; al repetir el análisis se obtiene la misma traza. |
| T7 | Contrato | Metadata 1.1 valida orientación, relación de origen, dimensiones de salida, método, fallbacks y transformaciones; el lector sigue aceptando metadata 1.0. |
| T8 | Usabilidad | Personas evaluadoras revisan clips 16:9 y 9:16 y confirman visibilidad del signante y espacio de señas siguiendo SC-005. |
| T9 | Rendimiento | Siete ejecuciones pareadas por clip del manifiesto; reportar mediana de duración total, latencia total, p50/p95 por cuadro e inferencia y FPS efectivo de pipeline/análisis e inferencia; duración ≤15% sobre baseline. |
| T10 | Regresión | Después de cada historia, compilar y ejecutar sus pruebas focalizadas más la regresión afectada; la suite completa debe conservar resultados previos. |
| T11 | Aceptación | El manifiesto versionado contiene al menos cuatro clips autorizados por orientación y el 100% produce salida revisable. |
| T12 | Errores | Video dañado, orientación inválida o sin cuadros legibles produce mensaje comprensible y no genera salida válida. |

Las pruebas funcionales y de contrato se escriben antes del código y se comprueba su fallo inicial. Después de cada historia se compila y ejecuta regresión antes de avanzar. Usabilidad y rendimiento se evalúan con el conjunto versionado y el protocolo de `quickstart.md`. La app móvil gestiona la selección y advertencia por variación de brazos o rostro; su implementación queda fuera de alcance.

## UML y límites de alcance

`uml/encuadre.puml` debe mantenerse sincronizado con las etapas de normalización, encuadre, fallback, errores de entrada y exportación. La app móvil conserva la responsabilidad de detectar variaciones de brazos/rostro y presentar advertencias; esta característica no implementa ni valida esa conducta.

## Complexity Tracking

No aplica: no se añaden proyectos, dependencias externas ni servicios.