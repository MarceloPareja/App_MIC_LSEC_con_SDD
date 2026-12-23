# Guía de validación prevista

Esta guía describe comandos objetivo para la implementación posterior. El paquete clasificacion y sus comandos aún no existen.

## Preparación

Usar Python 3.11 en un entorno aislado y una copia autorizada de dataset_out con index.csv, puntos y metadatos. Preparar la revisión de etiquetas por una persona competente en LSEC. Los videos y resultados sensibles se guardan fuera de Git.

~~~powershell
cd vision_pipeline
py -3.11 -m venv .venv-clasificacion
.\.venv-clasificacion\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest tests
~~~

La implementación añadirá las dependencias fijadas de entrenamiento al proyecto. Registrar versiones del entorno y comprobar primero las pruebas de regresión del pipeline.

## Auditoría y partición

~~~powershell
python -m vision_pipeline.clasificacion.cli auditar --dataset ../dataset_out --salida ../out/glosas
python -m vision_pipeline.clasificacion.cli particionar --inventario ../out/glosas --semilla 42
~~~

Revisar conflictos, cobertura y una muestra de etiquetas por clase. Resolver desacuerdos y repetir la auditoría antes de congelar las particiones. No se exige signer_id. Comprobar los hashes y el mínimo de tres videos por glosa. Usar la regla de redondeo y los ejemplos de [evaluación](./contracts/evaluacion.md).

## Entrenamiento y exportación

~~~powershell
python -m vision_pipeline.clasificacion.cli entrenar --datos ../out/glosas --config config/clasificacion.json
python -m vision_pipeline.clasificacion.cli exportar --modelo ../out/glosas/modelo --salida ../out/glosas/paquete
python -m vision_pipeline.clasificacion.cli evaluar --paquete ../out/glosas/paquete --particion prueba
~~~

Se espera un paquete TFLite con vocabulario, configuración y hash, además del informe con soporte, métricas y cobertura. No declarar la meta del 80% hasta disponer de evaluación formal válida. Comparar resultados Keras y TFLite con los mismos tensores de referencia.

## Inferencia local

~~~powershell
python -m vision_pipeline.clasificacion.cli inferir --paquete ../out/glosas/paquete --secuencia <ruta-a-keypoints.json>
python -m compileall -q src tests
python -m pytest tests/test_clasificacion_datos.py tests/test_clasificacion_preparacion.py tests/test_clasificacion_particiones.py tests/test_clasificacion_red.py tests/test_clasificacion_tflite.py tests/test_clasificacion_evaluacion.py
~~~

Sustituir la ruta de ejemplo por un archivo real. Comprobar la equivalencia entre FrameRecord y keypoints.json con muestras autorizadas locales. Para regiones usar keyframes anteriores al renderizado. Medir latencia y tasa del pipeline e inferencia con el entorno y calentamiento documentados. Para SC-004 iniciar el reloj monotónico al recibir el último keyframe con sus keypoints y detenerlo al emitir el resultado. Registrar p50/p95 y la proporción de respuestas en menos de un segundo. No se requiere la app móvil ni un despliegue en línea.

## Casos de regresión

Comprobar entradas vacías, nombres ausentes, orden temporal incorrecto, mano ausente, versiones antiguas, etiquetas conflictivas, duplicados y modelo incompatible. Probar ambos modos de entrada cuando exista paquete de regiones. Verificar que la inferencia indeterminada cuente como error y que ninguna variante cruce particiones.

Configurar las raíces autorizadas de salidas, originales y manifiestos antes de auditar. Verificar hashes de originales, la unión por sample_id y la ausencia de grupos de origen compartidos entre particiones. Si falla la compilación o la regresión, corregir y repetir ambas antes de integrar.
