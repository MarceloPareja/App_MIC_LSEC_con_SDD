# Benchmarks de latencia y tasa de procesamiento

Guía de medición para el flujo de procesamiento (SC-007) y para comparar configuraciones de pipeline. Las pruebas automáticas usan datos sintéticos y temporales; las mediciones de latencia requieren un entorno de referencia dedicado.

## Entorno de referencia

| Componente | Valor (entorno principal de desarrollo) |
|---|---|
| Hardware | Windows 11, CPU del equipo de desarrollo (sin GPU asignada para la medición) |
| Sistema operativo | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Python | 3.13.17 (entorno principal; el entorno aislado de entrenamiento usa Python 3.11 con `pip install -e ".[clasificacion,dev]"`) |
| TensorFlow | 2.21.0 en el entorno principal; el entorno aislado fija TensorFlow 2.16.1 / Keras 3.3.3 / NumPy `<2` |
| scikit-learn / matplotlib | Opcionales en el entorno principal (no instalados; las pruebas que requieren `sklearn` se omiten); instalados en el entorno aislado `.[clasificacion]` |

**Nota de trazabilidad**: las cifras reportadas en este documento describen el entorno en el que se ejecuta la medición, no valores garantizados. El entorno aislado recomendado para entrenamiento/evaluación es el de Python 3.11 con `.[clasificacion,dev]`; el entorno principal de desarrollo no debe mezclarse con ese extra.

## Condiciones de medición

- **Métrica SC-007**: al menos el 95 % de las secuencias válidas debe responder en menos de 1 s desde que MediaPipe entrega el último keyframe válido hasta que el modelo emite el resultado.
- **Tasa de procesamiento**: secuencias procesadas por segundo en el mismo entorno.
- Medir con secuencias sintéticas o autorizadas (fuera de Git); registrar número de secuencias, repeticiones, `version_modelo`, hash del paquete y estrategia de muestreo usada.
- Ejecutar el benchmark desde `vision_pipeline/`: `python benchmarks/benchmark_pipeline.py --config config/app.json --frames 300` (para FPS del pipeline) o el benchmark específico del paquete registrado en la documentación del flujo cuando aplique.

## Estado de medición

En esta iteración no se registró una medición de latencia SC-007 bloqueante (no hay entorno de referencia con datos autorizados a disposición del proceso de verificación). Por ello el informe de entrenamiento y el `README.md` de la raíz declaran esta evidencia como **limitación no bloqueante** para la aceptación funcional; SC-007 se verifica con una ejecución de benchmark en el entorno de referencia dedicado y se anota aquí con fecha, hardware, Python/TensorFlow y resultados.

## Resultado esperado (referencia)

- Latencia P95 < 1 s desde el último keyframe válido.
- Tasa de procesamiento en secuencias sintéticas registrada en este documento.
- Los valores se registran como evidencia para refinamiento iterativo, sin bloquear la aceptación.
