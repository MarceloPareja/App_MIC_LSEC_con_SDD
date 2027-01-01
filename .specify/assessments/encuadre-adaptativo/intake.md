# Captura de Idea: Encuadre anatómico adaptativo y análisis en 480×480

- **Slug**: encuadre-adaptativo
- **Created**: 2026-12-31
- **Source**: texto ingresado por el usuario (referencia a `vision_pipeline/config/dataset.json` y preprocesamiento de `vision_pipeline/`)
- **Type**: improvement

## Idea (as captured)

> Ajustar el preprocesamiento para que modificar las condiciones del encuadre, que se realice tomando como límite superior la cabeza y como límite inferior la cadera dejando un pequeño margen y estimando la posición de la cadera de ser necesario. Como límite horizontal, se deben estimar la distancia máxima (brazo extendido) de los hombros a la muñeca. En caso de que en ancho o alto no se pueda llegar al encuadre se debe aplicar letterboxing; el letterboxing debe ser exclusivo de una sola dimensión: horizontal o vertical. En caso del encuadre a videos verticales, se pueden obviar los puntos de la cadera y estimarlos si se necesita letterboxing muy grande en el eje vertical (Más de 30px) ya que se generarían franjas negras excesivas y se perdería información; lo mismo aplica para el margen de la cabeza, es innecesario aplicar letterboxing si excede ambas dimensiones. En ese caso se toma la dimensión de mayor lado para el encuadre. Tras aplicar el encuadre al video original RGB, se deben aplicar los filtros existentes (escala de grises, de saturación y blur gaussiano, etc) sobre el fondo para enfocar la detección en la persona. La extracción de keypoints debe normalizarse para trabajar con este nuevo encuadre. El tamaño de análisis debe cambiar de 256x256 a 480x480.

## Restated

Se propone modificar el preprocesamiento de `vision_pipeline` para reemplazar las condiciones actuales del encuadre por un encuadre anatómico basado en cabeza, cadera (detectada o estimada) y extensión máxima horizontal de hombros a muñeca, aplicando *letterboxing* en una sola dimensión (horizontal o vertical) y limitándolo en videos verticales o casos que excedan ambas dimensiones para evitar franjas negras excesivas. Los filtros visuales existentes se aplicarían tras encuadrar el video original RGB, los keypoints se normalizarían respecto al nuevo encuadre y la resolución de análisis pasaría de `256×256` a `480×480`.

## Origin & Context

- **Raised by**: Usuario del proyecto (rama `main`, con `vision_pipeline/config/dataset.json` abierto)
- **Trigger**: Revisión del preprocesamiento actual en `dataset_out`, donde el encuadre cae en `full_frame_fallback` generando franjas negras extensas y pruebas comparativas sobre videos `16:9` del dataset y videos móviles `9:16` (`test_videos/short1.mp4` y `short2.mp4`)

## Clarificaciones registradas

- **Política temporal del encuadre:** Se mantiene el enfoque actual, dinámico cuadro a cuadro con suavizado EMA a partir del segundo frame.
- **Referencia del límite de 30 px:** Los 30 píxeles corresponden a píxeles del video original (no de la salida `640×640`).
- **Orden respecto a filtros:** Igual al enfoque actual: la extracción de keypoints con MediaPipe se ejecuta después de aplicar los filtros visuales.
- **Regeneración y compatibilidad:** Sí se debe regenerar `dataset_out` y mantener compatibilidad con los modelos consumidores actuales (`002-modelo-lstm`, `013-bistream-mobilenet-lstm` y contratos vigentes).

## First-Glance Unknowns

- [NEEDS CLARIFICATION: ¿Cómo se distribuye el límite de 30 px del video original entre el borde superior (margen de cabeza) y el borde inferior (cadera) en videos verticales?]
- [NEEDS CLARIFICATION: ¿Cómo afecta el cambio de `analysis_size` de `256×256` a `480×480` al tiempo total de procesamiento de `build-dataset` y a la cobertura de detección de manos en el conjunto completo?]
