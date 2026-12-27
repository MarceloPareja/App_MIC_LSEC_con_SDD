# Investigación: Encuadre adaptable de video para LSEC

**Feature**: `005-encuadre-video`  
**Fecha**: 2026-12-15

## D1. Geometría de salida compartida

**Decisión**: Mantener el lienzo estándar del dataset en 640×640. El encuadre se calcula por
cuadro y conserva proporción. Cuando no se puede asegurar que el recorte incluya cabeza, torso y
manos, se usa toda la imagen con ajuste al lienzo (letterbox), aunque quede espacio libre.

**Razón**: `config/dataset.json` configura 640×640 y `geometry.py` ya ofrece `Transform` con
recorte, escala, padding y mapeo de landmarks. La ruta actual aplica un recorte central al aspecto
1:1; 16:9 pierde laterales y 9:16 puede perder área vertical. El lienzo fijo mantiene compatibles
MediaPipe, los frames, los keypoints y el video procesado.

**Alternativas consideradas**:
- Conservar dimensiones/aspecto por orientación: descartado porque produce geometrías distintas
  para detección y no reutiliza la salida estándar del filtro.
- Estirar todo al cuadrado: descartado porque deforma distancias y proporciones corporales.
- Recorte central fijo: descartado porque puede cortar manos, cabeza o torso.

## D2. Orientación antes de geometría

**Decisión**: Leer la rotación del contenedor, desactivar la rotación automática del backend cuando
este control exista y aplicar una única normalización explícita. Calcular proporción y recorte sobre
las dimensiones ya normalizadas; para 90°/270° se intercambian ancho y alto. Si el backend entrega
cuadros ya rotados o no expone los metadatos, la detección de dimensiones debe evitar una segunda
rotación y documentar la orientación efectivamente observada.

**Razón**: `dataset/conditioning.py` ya lee `CAP_PROP_ORIENTATION_META` y rota los cuadros, pero
`VideoConditioner` crea el transformado con ancho/alto sin intercambiarlos antes. OpenCV documenta
que la orientación automática depende de backend; no conviene depender de ella de forma implícita.

**Alternativas consideradas**:
- Confiar en auto-rotación sin verificar el backend: descartado por diferencias entre backends.
- Reinterpretar el ancho/alto codificados sin inspeccionar el cuadro normalizado: descartado porque
  la geometría puede calcularse sobre dimensiones incorrectas.

## D3. Encuadre temporal con landmarks reutilizados

**Decisión**: Hacer una detección inicial con la imagen completa ajustada al lienzo. Los landmarks
del sujeto presente en el video recibido en cada cuadro analizado se mapean de vuelta al video normalizado mediante
el `Transform` activo; sirven para fijar un recorte suavizado del siguiente cuadro. No se añade
una inferencia provisional adicional por cada cuadro. El margen se calcula sobre pose, brazos y
manos; puntos fuera del cuadro, grupo de mano faltante o confianza insuficiente disparan expansión
o fallback completo. Se permite una segunda detección solo para confirmar el encuadre inicial del
primer cuadro, y debe estar incluida en el benchmark.

**Razón**: El analizador existente ejecuta Holistic después del acondicionamiento y ya entrega los
grupos `pose`, `left_hand` y `right_hand`. Reusar los landmarks anteriores limita el coste a una
actualización geométrica por cuadro analizado y respeta la prioridad confirmada en la aclaración.
El builder puede reproducir la secuencia desde los índices y landmarks analizados, manteniendo el
mismo resultado para el video de exportación.

**Alternativas consideradas**:
- Inferir dos veces por cada cuadro (cuadro completo y recorte): descartado porque eleva de forma
  importante el coste del pipeline y arriesga SC-006.
- Seguir solo el centro de pose: descartado porque las manos pueden salir del encuadre mientras el
  torso permanece centrado.
- Usar una ventana fija por video: descartado porque no acompaña desplazamientos del signante.

## D4. Compatibilidad de metadatos y repetición

**Decisión**: Nuevas salidas usan metadata `1.1`, agregando `preprocess.framing` con orientación,
proporción de origen, dimensiones de salida, método de encuadre, cantidad de fallbacks y traza de
transformaciones por cuadro analizado. El lector continúa aceptando la versión `1.0` existente;
no se modifica el formato de keypoints ni el contrato de CLI.

**Razón**: El recorte dinámico cambia por cuadro y debe poder auditarse y repetirse. El esquema
actual prohíbe campos adicionales y fija `"schema_version": "1.0"`; la nueva versión evita que el
productor afirme un contrato que no cumple.

**Alternativas consideradas**:
- Guardar solo el método general: descartado porque no permite reconstruir o auditar la geometría
  temporal aplicada.
- Reemplazar metadata 1.0 sin soporte de lectura: descartado porque invalidaría muestras previas.
- Agregar el historial a keypoints: descartado porque la geometría pertenece al preprocesamiento
  de video y no al significado de cada landmark.

## D5. Presupuesto de rendimiento y validación

**Decisión**: Comparar siete ejecuciones pareadas del benchmark por cada clip del manifiesto de aceptación, en el mismo equipo, configuración y versiones antes/después. El conjunto contiene al menos ocho clips autorizados (cuatro por orientación: nominal, límites inferior/superior de tolerancia y rotación por metadatos). Aceptar SC-006 solo si la mediana de duración total no aumenta más del 15%; registrar también latencia total, p50/p95 por cuadro y de inferencia, FPS efectivo del pipeline/análisis e inferencia, equipo, resolución, versiones y configuración.

**Razón**: La comparación pareada reduce el efecto de diferencias de equipo y clip, y las métricas de latencia y tasa de procesamiento permiten verificar el requisito de rendimiento de la constitución. Las muestras autorizadas y sus anotaciones se mantienen fuera de Git.

**Límite de alcance**: La app móvil detecta variaciones de posición de brazos o rostro y presenta las advertencias correspondientes. Este filtro procesa el archivo que recibe y no implementa la detección, advertencia ni selección entre varias personas.
## Fuentes y contexto consultados

- Código local: `vision_pipeline/src/vision_pipeline/geometry.py`,
  `dataset/conditioning.py`, `dataset/analyzer.py`, `dataset/builder.py` y
  `dataset/models.py`.
- Configuración local: `vision_pipeline/config/dataset.json` (salida 640×640, análisis 15 FPS,
  máximo 40 cuadros).
- OpenCV, orientación de video y límites por backend: [Video I/O flags](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html).
- MediaPipe, modo VIDEO y marca temporal por cuadro: [Holistic Landmarker for Python](https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker/python).
- Estabilización temporal y tradeoff entre estabilidad y campo de visión: [Video stabilization and rolling shutter correction](https://people.csail.mit.edu/fredo/comp-photo-book/12-video-05-video-stabilization-and-rolling-shutter-correction.html).
