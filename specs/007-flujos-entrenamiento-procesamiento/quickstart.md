# Quickstart: Flujos de entrenamiento y procesamiento

**Feature**: `007-flujos-entrenamiento-procesamiento` | **Fecha**: 2026-12-26

Guía de validación ejecutable tras implementar el plan. Los comandos se ejecutan desde `vision_pipeline/` salvo indicación contraria. No usar videos reales en Git; las pruebas automáticas usan datos sintéticos y las carpetas de trabajo deben apuntar a rutas ignoradas (`out/`, `dataset_out*/`, `test_videos/`, `ejecuciones-modelo/`).

## 1. Preparar entorno

```powershell
cd vision_pipeline
py -3.11 -m venv .venv-clasificacion
.\.venv-clasificacion\Scripts\Activate.ps1
pip install -e ".[clasificacion,dev]"
python -c "import tensorflow, sklearn, matplotlib; print(tensorflow.__version__, sklearn.__version__, matplotlib.__version__)"
```

Verificar que el entorno aislado tiene TensorFlow 2.16.1/Keras 3.3.3/NumPy `<2` y que se instalaron scikit-learn y matplotlib. No mezclar con el entorno principal si este usa otra versión de Python o dependencias.

Compuertas básicas de compilación y pruebas:

```powershell
python -m compileall -q src tests
pytest
```

Las pruebas que requieren TensorFlow/OpenCV se omiten si faltan dependencias; comprobar los imports antes de interpretar una suite verde como cobertura del flujo completo.

## 2. Configurar el flujo de entrenamiento

Editar (o crear a partir de la plantilla) `config/flujo_entrenamiento.json`. Ejemplo mínimo con dos técnicas de aumentación:

```json
{
  "version": "1.0",
  "dataset": {
    "config": "config/dataset.json",
    "raiz": "../dataset",
    "salida": "../out/entrenamiento/007/dataset",
    "subconjuntos": ["lexical_level", "fruits_subset"]
  },
  "muestreo": {"estrategia": "uniform"},
  "aumentacion": {
    "tecnicas": ["espejado_horizontal", "rotacion_ligera"],
    "parametros": {"rotacion_ligera": {"angulo_max_grados": 14.0}}
  },
  "entrenamiento": {
    "config_clasificacion": "config/clasificacion.json",
    "epocas": 20,
    "lote": 8,
    "tasa_aprendizaje": 0.001,
    "modo": "puntos",
    "version_modelo": "glosas-1"
  },
  "particiones": {
    "minimo_videos": 2,
    "semilla": 42,
    "regla": "proporciones",
    "proporciones": {"entrenamiento": 0.7, "validacion": 0.15, "prueba": 0.15},
    "variante_base": "uniform"
  },
  "salida": {
    "directorio": "../out/entrenamiento/007",
    "paquete": "../out/entrenamiento/007/paquete"
  },
  "informes": {"directorio": "../ejecuciones-modelo", "graficos": true}
}
```

Para cambiar la extracción de frames basta cambiar `muestreo.estrategia` por `uniform`, `motion`, `quality` o `histogram`; para desactivar aumentación usar `"tecnicas": []`. Los límites y el resto de campos están en `contracts/configuracion-flujos.md`. `CONFIG_ENTRENAMIENTO.md` es la guía de usuario para editar estos archivos.

## 3. Ejecutar el flujo de entrenamiento

```powershell
python -m vision_pipeline flujo-entrenamiento --config config/flujo_entrenamiento.json
```

Resultado esperado:

- `out/entrenamiento/007/paquete/` con `modelo.tflite`, `metadata.json` y el bloque `flujo_entrenamiento` (estrategia, filtros, preprocesamiento, normalización, aumentación, epochs, splits, semilla y hashes).
- Un directorio nuevo bajo `ejecuciones-modelo/<AAAAMMDD-HHMMSS>-<version>-<hash8>/` con `informe.md`, `configuracion_efectiva.json`, `metricas_evaluacion.json`, `graficos/*.png` y `capturas/README.md`.
- En `informe.md`: configuración efectiva, conteos por clase y partición, técnicas y copias de aumentación, epochs, umbrales, métricas de prueba, gráficos enlazados con rutas relativas y secciones con marcadores `<!-- Insertar captura: ... -->`.

Verificar que:

1. Las glosas con 1 video aparecen en exclusiones (`soporte_insuficiente`).
2. Las glosas con 2 videos muestran `entrenamiento=1`, `validacion=0`, `prueba=1` y la limitación declarada.
3. Las copias aumentadas solo aparecen en el conteo de entrenamiento y conservan el grupo del video original.
4. La matriz de confusión incluye la columna `indeterminado` y las indeterminadas cuentan como error en exactitud.
5. Una exactitud baja (incluso menor al 80 %) no bloquea la ejecución: el informe la registra como línea base para refinamiento y sugiere ajustes para la siguiente iteración.
6. Si la revisión humana está pendiente o no hay prueba elegible, el informe declara el bloqueo operativo correspondiente sin confundirlo con un resultado de exactitud.

## 4. Procesar un video grabado

```powershell
python -m vision_pipeline flujo-procesamiento `
  --config config/flujo_procesamiento.json `
  --paquete ..\out\entrenamiento\007\paquete `
  --video ..\test_videos\ejemplo.mp4
```

Salida JSON en `stdout` (o en `--salida`):

```json
{
  "solicitud_id": "proc_...",
  "secuencia_id": "video:ejemplo",
  "origen": {"tipo": "video", "fuente": "test_videos/ejemplo.mp4", "inicio_s": null, "fin_s": null},
  "estado": "reconocido",
  "glosa": "BADEA",
  "confianza": 0.92,
  "probabilidades": {"BADEA": 0.92, "CASA": 0.03, "GRACIAS": 0.02},
  "cobertura": 0.86,
  "cobertura_por_grupo": {"pose": 0.9, "face": 0.8, "manos": 0.85, "hombros": 1.0},
  "motivo": null,
  "version_modelo": "glosas-1",
  "hash_paquete": "...",
  "configuracion_procesamiento": {
    "estrategia_muestreo": "uniform",
    "hash_preprocesamiento": "...",
    "version_normalizacion": "1.0",
    "ventana_stream_s": null
  }
}
```

Verificar que `estrategia_muestreo` coincide con la del paquete y que `probabilidades` contiene todas las glosas del vocabulario cuando el modelo se ejecutó.

## 5. Procesar un stream en vivo

```powershell
python -m vision_pipeline flujo-procesamiento `
  --config config/flujo_procesamiento.json `
  --paquete ..\out\entrenamiento\007\paquete `
  --stream rtsp://equipo/camara `
  --max-ventanas 3
```

Esperado: una línea JSON por ventana de 1 s con `indice_ventana`, `inicio_s`, `fin_s`, `completa` y el resultado; una ventana incompleta se emite como `indeterminado` con motivo y no confirma glosa. Para probar sin red usar un archivo de video como `--stream`.

## 6. Comprobar paquetes incompatibles y errores

- Entrenar/exportar un paquete con el comando heredado 006 (sin bloque `flujo_entrenamiento`) y pasarlo a `flujo-procesamiento`: debe rechazarse con error claro antes de predecir.
- Pasar un `--video` inexistente o corrupto: error comprensible, código distinto de 0, sin resultado parcial.
- Configurar `epocas: 0`, `minimo_videos: 1`, proporciones que no suman 1, técnica desconocida o ángulo `>= 15`: el flujo de entrenamiento debe fallar antes de crear modelo o informe.
- Apuntar `salida`/`informes` fuera de raíces permitidas: error antes de escribir.

## 7. Insertar capturas en el informe

1. Abrir el directorio de la ejecución en `ejecuciones-modelo/<id>/`.
2. Guardar las capturas en `capturas/` con los nombres sugeridos por `capturas/README.md` (por ejemplo `01-comando-entrenamiento.png`, `02-salida-entrenamiento.png`).
3. En `informe.md`, reemplazar cada bloque `<!-- Insertar captura: ... -->` o marcador equivalente por `![descripción](capturas/<archivo>.png)`.
4. No versionar `ejecuciones-modelo/<id>/` ni las capturas; solo `ejecuciones-modelo/PLANTILLA_INFORME.md` está en Git.

## 8. Escenario automatizado mínimo (pruebas previstas)

Las pruebas nuevas deben cubrir, con datos sintéticos y directores temporales:

- `test_flujos_configuracion.py`: validación de configs, estrategia permitida, límites de aumentación, proporciones, epochs y rutas.
- `test_flujos_particiones.py`: N=1 excluida, N=2 → 1/0/1 sin validación declarada, N≥3 con regla heredada y proporciones, no fuga por hash/origen y reproducibilidad con semilla.
- `test_flujos_aumentacion.py`: cada técnica dentro de límites, `2^k−1` copias por subconjuntos, determinismo, espejado con intercambio de lados y no aplicación a validación/prueba.
- `test_flujos_entrenamiento.py`: orquestación con dobles de MediaPipe/TensorFlow, bloque de flujo en el paquete, configuración efectiva, validación vacía declarada y errores sin salida parcial.
- `test_flujos_procesamiento.py`: lectura del bloque del paquete, rechazo de paquetes sin estrategia, video externo, stream con ventanas de 1 s, ventana incompleta indeterminada, distribución completa de probabilidades.
- `test_flujos_informes.py`: existencia de `informe.md`, JSON de configuración/métricas, gráficos PNG, secciones y marcadores de captura, `capturas/README.md`, `.gitignore` y contenido de `CONFIG_ENTRENAMIENTO.md`.
- `test_flujos_cli.py`: `--help`, comandos de ambos flujos, códigos de salida y compatibilidad de comandos 006.

## 9. Límites de aceptación

Las pruebas sintéticas validan contratos, errores y reproducibilidad del flujo. Los valores de exactitud (referencia SC-003) son métricas de línea base para refinamiento iterativo y no bloquean la aceptación: el informe los registra junto con observaciones de mejora. La latencia < 1 s y la tasa de procesamiento (SC-007) se miden ejecutando el benchmark con el entorno de referencia y las condiciones documentadas en `vision_pipeline/benchmarks/README.md`; la revisión de resultados reales (SC-009) requiere datos autorizados fuera de Git y una ejecución de medición. El informe declara esa evidencia o su ausencia como limitación.
