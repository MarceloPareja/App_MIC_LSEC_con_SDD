# Guía de validación del clasificador de glosas individuales

Esta guía describe los comandos implementados y verificados en el prototipo local.
El paquete consume secuencias delimitadas de una seña procedentes del pipeline
MediaPipe y no se conecta con la app móvil ni con un backend.

## Preparación

Usar Python 3.11 en un entorno aislado (el extra fijado usa TensorFlow 2.16.1, Keras
3.3.3 y NumPy 1.26) y una copia autorizada de `dataset_out` con `index.csv`, puntos
y metadatos. Preparar la revisión de etiquetas por una persona competente en LSEC.
Los videos, keyframes, resultados sensibles y modelos entrenados se guardan fuera
de Git.

~~~powershell
cd vision_pipeline
py -3.11 -m venv .venv-clasificacion
.\.venv-clasificacion\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[clasificacion,dev]"
python -m pytest tests
~~~

Si el entorno aislado ya existe con un intérprete compatible, activarlo y ejecutar
solo la instalación y las pruebas. Registrar versiones del entorno (`python --version`,
`pip show tensorflow keras numpy pydantic`) y comprobar primero la regresión del
pipeline antes de ejecutar el flujo del clasificador.

## Auditoría y partición

~~~powershell
python -m vision_pipeline.clasificacion.cli auditar `
  --dataset ..\dataset_out --salida ..\out\glosas `
  --raiz-originales ..\dataset `
  --raiz-manifiestos ..\dataset\lsec_lexical_level_1.0.0\lexical_level\manifests
python -m vision_pipeline.clasificacion.cli particionar `
  --inventario ..\out\glosas --semilla 42
~~~

La auditoría solo admite `lexical_level` y `fruits_subset`. Resuelve keypoints,
metadatos e imágenes dentro de `dataset_out`, y los videos originales únicamente
dentro de las raíces autorizadas indicadas explícitamente. Verifica el SHA-256 del
original, contrasta el manifiesto léxico por `sample_id`, conserva `label_raw`,
`label_clean`, `label_source` y procedencia de carpeta, exige `uniform` válido y
registra exclusiones con motivo. La salida es `inventario.json` dentro del directorio
`--salida`.

Revisar conflictos, cobertura y una muestra de etiquetas por clase. Resolver
desacuerdos y repetir la auditoría antes de congelar las particiones. Las
equivalencias entre subconjuntos requieren registro explícito en
`equivalencias_revisadas` de `config/clasificacion.json`. No se exige `signer_id`.
Comprobar los hashes y el mínimo de tres videos independientes por glosa. La regla
de partición es: prueba = 1 si N=3 y, para N≥4, el entero más cercano a N/4 con
mitades hacia arriba; desarrollo = N − prueba; validación = máx(1, ⌊desarrollo/5⌋);
entrenamiento = el resto. Ejemplos: 3→1/1/1, 4→2/1/1, 8→5/1/2, 12→8/1/3 (orden
entrenamiento/validación/prueba).

## Entrenamiento y exportación

~~~powershell
python -m vision_pipeline.clasificacion.cli entrenar `
  --datos ..\out\glosas --config config\clasificacion.json
python -m vision_pipeline.clasificacion.cli exportar `
  --modelo ..\out\glosas\modelo --salida ..\out\glosas\paquete
python -m vision_pipeline.clasificacion.cli evaluar `
  --paquete ..\out\glosas\paquete --particion prueba `
  --datos ..\out\glosas --revision ..\out\glosas\revision_humana.json `
  --salida ..\out\glosas\informe_evaluacion.json
~~~

`entrenar` fija semillas, usa `uniform` en validación y prueba y variantes de aumento
solo en entrenamiento, y calibra confianza y coberturas únicamente en validación. El
modelo tiene ramas LSTM de 7 y 3 unidades con activación ReLU, compuertas sigmoidales,
multiplicadores entrenables por unidad y salida softmax. `exportar` genera un paquete
TFLite `float32` con firmas, vocabulario, orden de puntos, umbrales, multiplicadores y
hash verificables, sin operadores Flex. El modo `regiones` produce un paquete distinto
con las entradas `puntos`, `regiones` y `mascara_regiones`.

El informe de evaluación incluye versión, hash del paquete, semilla, particiones,
revisión humana, condiciones de ejecución, métricas por clase, soporte, matriz de
confusión con columna de indeterminados y resultados trazables con el video de origen
(`video_path`, `video_sha256`, `subset`, `variante` u `origen_id`). Un indeterminado
cuenta como error. `revision_humana.json` debe contener `realizada: true` y
`muestra_por_clase` positivo (un entero aplicable a todas las clases o un objeto con
un entero positivo por cada clase del vocabulario); `desacuerdos` debe ser una lista
explícita y cada desacuerdo debe marcarse como `resuelto: true`, `excluido: true` o
`estado: "resuelto"`/`"excluido"` (o incluir una `resolucion` no vacía). El
manifiesto `particiones.json` debe estar congelado (`congelado: true`), coincidir con
la semilla solicitada, declarar `esquema` y un `hash_asignaciones` válido y superar
`verificar_particiones` (sin fugas y con grupos independientes en las tres
particiones). Sin esa evidencia y una prueba elegible, el informe marca bloqueos y
`aceptable: false`. No declarar la meta del 80% de SC-002 hasta disponer de evaluación
formal válida con datos reales; los datos sintéticos solo verifican el flujo. Compare
las salidas Keras y TFLite con los mismos tensores de referencia.

## Inferencia y latencia locales

~~~powershell
python -m vision_pipeline.clasificacion.cli inferir `
  --paquete ..\out\glosas\paquete --secuencia <ruta-a-keypoints.json>
python -m vision_pipeline.clasificacion.cli multiplicadores `
  --ruta ..\out\glosas\paquete

python -m compileall -q src tests
python -m pytest tests/test_clasificacion_datos.py tests/test_clasificacion_preparacion.py `
  tests/test_clasificacion_inferencia.py tests/test_clasificacion_regiones.py `
  tests/test_clasificacion_contrato.py tests/test_clasificacion_interprete.py `
  tests/test_clasificacion_auditoria.py tests/test_clasificacion_particiones.py `
  tests/test_clasificacion_red.py tests/test_clasificacion_tflite.py `
  tests/test_clasificacion_evaluacion.py tests/test_clasificacion_rendimiento.py `
  tests/test_clasificacion_video_externo.py
~~~

Sustituir la ruta de ejemplo por un `keypoints.json` real autorizado. Comprobar la
equivalencia entre `FrameRecord` y `keypoints.json` con muestras autorizadas locales.
Para regiones usar keyframes anteriores al renderizado del esqueleto y un paquete con
`modo: regiones`; si faltan imágenes alineadas o hay imágenes renderizadas se informa
un resultado inválido o error de modo.

Para medir SC-004 ejecutar el benchmark con un paquete y una secuencia autorizada:

~~~powershell
python benchmarks\benchmark_pipeline.py --config config\app.json `
  --paquete ..\out\glosas\paquete --secuencia <ruta-a-keypoints.json> `
  --repeticiones 20 --calentamiento 3
~~~

La medición de extremo a extremo inicia el reloj monotónico al estar disponible el
último keyframe con sus keypoints MediaPipe y lo detiene al emitir el resultado del
clasificador. Se registran p50/p95 y la proporción de respuestas en menos de un segundo
para el pipeline completo, la preparación y la inferencia por separado, junto con
equipo, configuración y calentamiento. La salida se guarda en
`benchmarks/out/benchmark_clasificacion.json`. No se requiere la app móvil ni un
despliegue en línea, y la medición local no demuestra generalización entre intérpretes
ni sustituye la validación en el entorno de referencia.

## Video externo hasta inferencia (`probar-video`)

`probar-video` es una herramienta opcional de prueba manual fuera del núcleo del
clasificador: reutiliza el pipeline MediaPipe y el muestreo del dataset para obtener
keyframes y luego aplica la misma inferencia sobre secuencias delimitadas. El
clasificador no procesa videos completos por sí mismo.

Para probar un video etiquetado fuera del dataset, colócalo en `test_videos/`
(solo se versiona `.gitkeep`) y ejecuta desde `vision_pipeline`:

~~~powershell
python -m vision_pipeline.clasificacion.cli probar-video `
  --video caro.mp4 --etiqueta caro
~~~

El comando prepara el manifiesto temporal, ejecuta el pipeline MediaPipe
Holistic y el muestreo de `config/dataset.json`, y clasifica si el paquete
`out/glosas/paquete` (o `--paquete`) tiene `modelo.tflite`. Si no existe el
modelo, devuelve `inferencia.estado: "omitida"` y deja los `keypoints.json` y
`metadata.json` en `out/videos_externos/<video>/procesado/`. Para lotes usa
`test_videos/etiquetas.csv` (`video,etiqueta`) o `--video`/`--etiqueta` por
video; `--inicio` y `--fin` recortan el segmento en segundos. El resumen JSON
indica `etiqueta_en_vocabulario` y `acierto` (`null` si la glosa está fuera del
vocabulario del paquete).

## Casos de regresión y privacidad

Comprobar entradas vacías, nombres ausentes, orden temporal incorrecto, mano ausente,
versiones antiguas 1.0/1.1, etiquetas conflictivas, duplicados, rutas que escapan de
las raíces y modelo o paquete incompatible. Probar ambos modos de entrada cuando exista
paquete de regiones. Verificar que la inferencia indeterminada cuente como error y que
ninguna variante cruce particiones ni comparta grupo global entre subconjuntos.

Configurar las raíces autorizadas de salidas, originales y manifiestos antes de
auditar. Verificar hashes de originales, la unión por `sample_id` y la ausencia de
grupos de origen compartidos entre particiones. Si falla la compilación o la regresión,
corregir y repetir ambas antes de integrar. No versionar videos, keyframes reales,
datos personales, manifiestos sensibles ni modelos entrenados; las pruebas usan datos
sintéticos o muestras autorizadas locales fuera de Git.
