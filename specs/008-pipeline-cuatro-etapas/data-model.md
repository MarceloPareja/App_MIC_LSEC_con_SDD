# Modelo de datos: etapas del pipeline

## Ejecución

`manifest.json` identifica una ejecución y es la fuente de estado de sus artefactos.

| Campo | Regla |
|---|---|
| `schema_version` | Constante `1.0` |
| `run_id` | Identificador único |
| `stage` | `preprocesamiento`, `aumentacion`, `entrenamiento` o `inferencia` |
| `status` | `en_progreso`, `completado`, `fallido` o `incompleto` |
| `started_at`, `finished_at` | ISO-8601 con zona horaria; `en_progreso` exige `finished_at: null`; `completado`, `fallido` e `incompleto` exigen fecha de finalización |
| `inputs`, `outputs` | Array de `{path, kind, sha256, count?}`: `path` relativo normalizado sin unidad Windows, `:`, `\`, `//`, `.`, `..`, barra final ni ruta absoluta; `kind` en `archivo`, `directorio`, `video`, `dataset`, `paquete` o `manifest`; `sha256` de 64 hex minúsculas obligatorio (en directorios/datasets, hash determinista del árbol ordenado por ruta) y `count` opcional para conteos |
| `configuration` | Configuración efectiva sin secretos ni datos personales innecesarios; en entrenamiento incluye `entrenamiento.perfil` y `entrenamiento.perfil_efectivo` (`cpu` o `gpu`) |
| `dependencies` | Versiones de Python y paquetes instalados relevantes; en entrenamiento incluye `tensorflow` o `tensorflow-cuda13`, `keras`, `numpy` y `cuda` cuando aplique |
| `error` | `null` en `en_progreso`/`completado`; `{code, message}` obligatorio en `fallido` e `incompleto` |
| `rendimiento` | Obligatorio si `stage` es `preprocesamiento` o `inferencia` y `status` es `completado`; contiene `unidad` (`muestra`, `video` o `frame`), `latencia_ms_media`, `latencia_ms_p95`, `tasa_unidad_s` y `condiciones` (`equipo`, `sistema_operativo`, `descripcion_carga`) |

## Muestra y variante

La muestra conserva `sample_id`, `label`, `origin_id`, hash de video y referencias a frames/keypoints. Una variante añade `variant_id`, `variant_name`, parámetros, `source_sample_id` y rutas de visualización. La variante original usa `variant_name: original`.

## Perfil de entrenamiento

`config/etapas.json` selecciona `entrenamiento.perfil` con valor `cpu` o `gpu`. El perfil `cpu` usa `tensorflow>=2.22,<2.23`; el perfil `gpu` usa `tensorflow-cuda13[and-cuda]>=2.22.1,<2.23; sys_platform == 'linux'` y exige Linux con CUDA 13 y GPU visible. Los extras `entrenamiento-cpu` y `entrenamiento-gpu` son mutuamente excluyentes, cada perfil tiene su archivo `requirements/<perfil>.lock` versionado, y el manifest registra `configuration.entrenamiento.perfil`, `configuration.entrenamiento.perfil_efectivo` y las versiones efectivas en `dependencies`.

## Bloqueo de salida

Antes de escribir, cada etapa adquiere un bloqueo exclusivo mediante un archivo hermano `<salida>.lock` creado atómicamente. Si el bloqueo ya existe, la ejecución falla con error `salida_en_uso` sin modificar la salida ni su manifest. El bloqueo se libera al finalizar, con éxito o error; un lock huérfano requiere recuperación manual documentada antes de relanzar la etapa como ejecución completa (no se reanuda desde artefactos parciales).

## Rendimiento

Solo preprocesamiento e inferencia miden rendimiento. Sus manifests completados registran latencia media/p95, tasa por unidad (métrica informativa, sin umbral) y condiciones de evaluación; la línea base p95 se obtiene en las mismas condiciones con el flujo actual y la latencia p95 no puede superar en más del 20 % esa línea base. Aumentación y entrenamiento no incluyen mediciones de rendimiento obligatorias.

## Partición

Una muestra pertenece a exactamente uno de `entrenamiento`, `validacion` o `prueba`. Las variantes aumentadas se generan solo para las muestras del split de entrenamiento y permanecen en ese split; validación y prueba conservan únicamente la variante original. La asignación se calcula sobre grupos de origen, con semilla y proporciones declaradas en configuración.

## Paquete de modelo

Referencia al artefacto TFLite, firmas, vocabulario, modo, hash SHA-256, configuración de entrenamiento, métricas, perfil de entrenamiento (`cpu` o `gpu`) y versiones TensorFlow/Keras/NumPy/CUDA. Inferencia verifica contrato y hash antes de abrir videos y usa un runtime TFLite ligero sin dependencias de entrenamiento. La transferencia entre entornos copia el paquete y su manifest y verifica los hashes antes de consumirlos.
