# Contrato de informes y gráficos

**Feature**: `007-flujos-entrenamiento-procesamiento`

## Estructura de una ejecución

Toda ejecución de entrenamiento que alcance la fase de modelo debe crear (por defecto en la raíz del repositorio, relativo a `vision_pipeline/`: `../ejecuciones-modelo/`):

```text
ejecuciones-modelo/
├── PLANTILLA_INFORME.md                     # versionado
└── <AAAAMMDD-HHMMSS>-<version_modelo>-<hash8>/
    ├── informe.md
    ├── configuracion_efectiva.json
    ├── metricas_evaluacion.json
    ├── graficos/
    │   ├── matriz_confusion.png
    │   ├── metricas_por_clase.png
    │   ├── curvas_precision_recall.png
    │   ├── curvas_roc.png                    # si hay probabilidades por clase
    │   ├── historial_entrenamiento.png
    │   └── distribucion_confianza.png
    └── capturas/
        └── README.md
```

- Los directorios de ejecución generados quedan ignorados por Git (`.gitignore`: `ejecuciones-modelo/*` salvo `PLANTILLA_INFORME.md` y `.gitkeep`). Las pruebas usan un directorio temporal configurado para no ensuciar el repositorio.
- Si el entrenamiento falla antes de producir un modelo, no se deja una ejecución a medias: se informa el error y no se crea carpeta o se marca explícitamente como fallida sin métricas falsas.

## Gráficos (preferencia scikit-learn)

El módulo `flujos/graficos.py` usa backend `matplotlib.use("Agg")` y, cuando aplique, utilidades de scikit-learn:

| Gráfico | Contenido | Origen de datos / API |
|---|---|---|
| `matriz_confusion.png` | Matriz de confusión con filas de verdad y columnas de predicción incluyendo `indeterminado` | `sklearn.metrics.ConfusionMatrixDisplay` sobre la matriz del informe; etiquetas por clase |
| `metricas_por_clase.png` | Barras de precisión, exhaustividad y F1 por clase; soporte indicado | `sklearn.metrics.precision_recall_fscore_support` / métricas del informe y matplotlib |
| `curvas_precision_recall.png` | Curva precisión-recall por clase (uno contra el resto) o macro | `sklearn.metrics.PrecisionRecallDisplay` usando probabilidades guardadas en la evaluación |
| `curvas_roc.png` | Curva ROC por clase (uno contra el resto) si todas las clases tienen ejemplos positivos/negativos; si no, omitir con nota en el informe | `sklearn.metrics.RocCurveDisplay` |
| `historial_entrenamiento.png` | Curvas de pérdida y exactitud de entrenamiento/validación por epoch | `historial` de `entrenar_clasificador` con matplotlib |
| `distribucion_confianza.png` | Histograma de confianza de muestras reconocidas vs indeterminadas de prueba | Resultados trazables del informe |

- Si `informes.graficos` es `false` o falta una librería opcional, el flujo puede generar el informe sin ese gráfico solo si la configuración lo permite; cuando los gráficos están activos, la ausencia de dependencias es un error accionable que indica instalar `.[clasificacion]`.
- Los gráficos nunca se generan dentro de la ruta de inferencia del flujo de procesamiento.
- Cada imagen se referencia desde `informe.md` con ruta relativa (`graficos/<archivo>.png`).

## Contenido mínimo de `informe.md`

1. **Encabezado**: título, identificador de ejecución, fecha/hora, versión del modelo, hash del paquete, resultado (`exitosa`, `bloqueada`, `fallida`) y enlace a `configuracion_efectiva.json`/`metricas_evaluacion.json`.
2. **Resumen de configuración**:
   - Estrategia de muestreo y parámetros efectivos (`target_frames`, cuadros mínimos/máximos).
   - Filtros aplicados (nombre y parámetros en orden).
   - Técnicas de aumentación, parámetros, orden y cantidad de copias generadas por muestra (`2^k−1`), indicando que solo aplican a entrenamiento.
   - `epochs`, lote, tasa de aprendizaje, modo (`puntos`/`regiones`), semilla y versión de normalización.
   - Regla de particiones, proporciones, mínimo de videos y hash de asignaciones.
3. **Dataset y particiones**: subconjuntos, conteos por clase y partición (entrenamiento/validación/prueba), glosas excluidas con motivo, ausencia de validación declarada para clases con N=2, cobertura del vocabulario.
4. **Resultados de entrenamiento**: epochs ejecutados, historial resumido, umbrales congelados y si la calibración fue con validación o por defecto sin validación.
5. **Evaluación de prueba**: exactitud, precisión/exhaustividad/F1 macro y ponderado, métricas por clase con soporte, matriz de confusión, cobertura de predicciones, indeterminados como errores, bloqueos operativos e indicadores de completitud (`aceptable`/`cumple_sc002`). Se indica explícitamente que los valores de exactitud son línea base para refinamiento iterativo y no bloquean la aceptación de requisitos; se incluyen observaciones para ajustar filtros, muestreo, aumentación, epochs o splits en la siguiente iteración.
6. **Gráficos**: imágenes embebidas o enlazadas capó la sección anterior con leyenda de cada gráfico; si un gráfico se omitió, motivo.
7. **Espacio para capturas de la ejecución**: secciones con marcadores Markdown para que la persona usuaria inserte capturas (por ejemplo, comando ejecutado, salida de consola/entrenamiento, gráficos o verificación en sistema), con nombre sugerido de archivo en `capturas/` y texto alternativo. Mientras no se inserten, mostrar un marcador explícito como `<!-- Insertar captura: ... -->` y un texto de ejemplo.
8. **Trazabilidad y limitaciones**: comandos/configuración usados, rutas de salida, advertencia de que la evaluación por video no garantiza generalización entre intérpretes, y que WER/oraciones quedan fuera.

## `capturas/README.md`

Debe indicar:

- Que las capturas deben guardarse en esa carpeta con los nombres sugeridos (por ejemplo `01-comando-entrenamiento.png`, `02-salida-entrenamiento.png`, `03-graficos.png`).
- Cómo enlazarlas en `informe.md` con `![descripción](capturas/<archivo>.png)`.
- Que las capturas son evidencia local y no deben contener datos personales ni versionarse en Git.

## Guía `CONFIG_ENTRENAMIENTO.md`

Archivo en la raíz del repositorio que debe documentar de forma clara:

- Requisitos e instalación (`pip install -e ".[clasificacion,dev]"` incluyendo scikit-learn/matplotlib).
- Archivos configurables y qué controla cada uno: `config/flujo_entrenamiento.json`, `config/dataset.json` (filtros/encuadre/MediaPipe), `config/clasificacion.json` (red/normalización/umbrales), `config/flujo_procesamiento.json`.
- Campos y valores permitidos de cada bloque: dataset, muestreo, aumentación (catálogo y límites), entrenamiento (epochs/lote/tasa/modo), particiones (regla, proporciones, mínimo), salidas e informes.
- Comandos completos para validar configuración y ejecutar el flujo de entrenamiento y, como referencia, el de procesamiento.
- Ubicación y estructura de `ejecuciones-modelo/<id>/` y cómo insertar capturas en `capturas/` y en `informe.md`.
- Notas de privacidad (no versionar videos, keypoints, modelos, ejecuciones ni capturas con datos personales).
