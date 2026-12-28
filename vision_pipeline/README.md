# Vision Pipeline — blur gaussiano + MediaPipe + esqueleto JSON

Pipeline en Python para procesar video o cámara:

1. Recorta una zona central (o un rectángulo configurable) a una resolución fija.
2. Aplica un **filtro gaussiano separable en TensorFlow** sobre la persona o el fondo.
3. Detecta landmarks con **MediaPipe Tasks** (pose u holistic: pose + manos + rostro).
4. Dibuja solo los puntos y conexiones definidos en un **JSON de esqueleto**.
5. Genera un **video procesado**, un manifiesto **JSONL por frame** y keyframes de imagen.

Por defecto apunta a **≥15 FPS** (se recomienda ≥20 para tener margen).

## Requisitos

- **Python 3.11–3.13** (recomendado 3.11/3.12).
- Para entrenamiento y exportación del clasificador de glosas se recomienda **Python 3.11**
  con el extra fijado `clasificacion` (TensorFlow 2.16.1, Keras 3.3.3 y NumPy 1.26).
- GPU opcional. El pipeline incluye ruta CPU.
- En Windows se recomienda ejecutar desde PowerShell con el entorno virtual activado.

## Flujo manual en cuatro entornos aislados

La funcionalidad 008 permite ejecutar las etapas por separado. Cada entorno se crea desde
`vision_pipeline/` y se instala con un solo perfil. Los archivos `.lock` fijan las versiones y
hashes para instalaciones reproducibles:

| Etapa | Perfil | Salida |
|---|---|---|
| Preprocesar y extraer una sola estrategia | `preprocesamiento` | `../dataset_out/` |
| Aumentar, graficar y particionar | `aumentacion` | `../dataset_augmented/` |
| Entrenar y exportar | `entrenamiento-cpu` o `entrenamiento-gpu` | `../out/entrenamiento/` |
| Inferir videos externos | `inferencia` | `../out/inferencia/` |

Ejemplo para crear los cuatro entornos en Windows:

```powershell
py -3.11 -m venv .venv-preprocesamiento
py -3.11 -m venv .venv-aumentacion
py -3.11 -m venv .venv-entrenamiento
py -3.11 -m venv .venv-inferencia
```

Activar cada entorno por separado e instalar su lock (desde `vision_pipeline/`):

```powershell
.\.venv-preprocesamiento\Scripts\Activate.ps1
python -m pip install --require-hashes -r requirements/preprocesamiento.lock
python -m pip install --no-deps -e .
```

Repetir con `aumentacion.lock`, `entrenamiento-cpu.lock` y `inferencia.lock` en los otros
entornos. El perfil GPU está destinado a Linux con CUDA 13 y usa `entrenamiento-gpu.lock`.
No instalar dos perfiles de entrenamiento en un mismo entorno.

Para verificar los locks y el arranque del CLI en venv temporales limpios, desde esta carpeta:

```powershell
python scripts/verificar_entornos.py
python scripts/verificar_entornos.py --perfil inferencia
```

Cuando se seleccionan juntos `entrenamiento-cpu` e `inferencia`, el verificador también
convierte los modelos sintéticos `puntos` y `regiones` y los carga con `ai-edge-litert`.

```powershell
python -m vision_pipeline etapa extraer --config config/etapas.json
python -m vision_pipeline etapa aumentar --config config/etapas.json
python -m vision_pipeline etapa entrenar --config config/etapas.json
python -m vision_pipeline etapa inferir --config config/etapas.json --video ..\test_videos\ejemplo.mp4
```

Cada salida contiene `manifest.json` con estado, hashes, dependencias y configuración efectiva.
La etapa de extracción reemplaza `dataset_out` al iniciar una pasada. Aumentación conserva la
variante original, crea las variantes solicitadas, grafica landmarks y segmentos sobre ejes
cartesianos, y mantiene cada origen en un único split. Entrenamiento registra epochs y learning
rate en su informe. Inferencia valida el manifest y el paquete entrenado antes de procesar el
video. Las salidas incompletas dejan un manifest de fallo/incompleto fuera de la carpeta
publicada.

## Instalación

```powershell
cd vision_pipeline
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Los modelos de MediaPipe se descargan automáticamente la primera vez:

- `models/pose_landmarker_lite.task`
- `models/holistic_landmarker.task` (solo si usas `config/app_holistic.json`)
- `models/selfie_segmenter.tflite` (máscara de persona)

Si no hay red, coloca los archivos manualmente en `models/` o activa
`auto_download: false` y usa `mask.provider: "ellipse"`.

## Mediapipe tester (inspección visual de extracción Holistic)

El submódulo `vision_pipeline.mediapipe_tester` (CLI `mediapipe-tester`) permite inspeccionar la extracción de keypoints Holistic en **video grabado** o **cámara en vivo**, consumiendo directamente la configuración principal del dataset de entrenamiento (`config/dataset.json`: `landmarks`, `crop`, `mask`, `mirror` y `filters`) sin ejecutar muestreo de keyframes ni aumentación de datos.

### Entorno virtual recomendado (sin `.venv` propio)

`mediapipe-tester` **no requiere un `.venv` dedicado**: usa exactamente las dependencias del perfil `preprocesamiento` (`numpy`, `pydantic`, `opencv-contrib-python`, `mediapipe`).

- **Opción A (recomendada — paridad con entrenamiento)**: ejecutar desde `.venv-preprocesamiento` (instalado con `requirements/preprocesamiento.lock` + `pip install --no-deps -e .`).
- **Opción B (entorno general de desarrollo)**: instalar `pip install -e ".[preprocesamiento,dev]"` en `.venv`, sin mezclar `entrenamiento-cpu`, `entrenamiento-gpu` ni `clasificacion` en el mismo entorno.

### Uso rápido

```powershell
# Validar configuración principal del dataset y esqueleto Holistic
python -m vision_pipeline validate-config --config config/dataset.json

# Modo video grabado (aplica filtros habilitados de config/dataset.json + esqueleto Holistic)
# Guarda por defecto en out/mediapipe_tester/<nombre>_procesado.mp4 (ignorado por Git)
python -m vision_pipeline mediapipe-tester --video ../test_videos/muestra.mp4

# Modo cámara en vivo (aplica encuadre/espejado de config/dataset.json sin filtros ni archivo de salida)
python -m vision_pipeline mediapipe-tester --camara 0
```

*(Los comandos heredados `run` y `benchmark` y las configuraciones aisladas `config/app.json` y `config/app_holistic.json` fueron retirados para mantener `config/dataset.json` como única fuente de configuración de extracción.)*

## Construcción del dataset (10–15 frames clave)

`build-dataset` procesa solo videos etiquetados a nivel de glosa (`lexical_level` y
`LSecFruits_subset`), analiza landmarks 3D y genera cuatro variantes de muestreo por muestra.

## Flujos de entrenamiento y procesamiento

La guía de configuración, instalación y ejecución del clasificador está en
[CONFIG_ENTRENAMIENTO.md](../CONFIG_ENTRENAMIENTO.md). Los informes generados quedan bajo
`ejecuciones-modelo/` y usan [una plantilla versionada](../ejecuciones-modelo/PLANTILLA_INFORME.md).

Desde `vision_pipeline/`, valida y ejecuta el entrenamiento:

```powershell
python -m vision_pipeline flujo-entrenamiento --config config/flujo_entrenamiento.json
```

Para procesar un video con un paquete entrenado:

```powershell
python -m vision_pipeline flujo-procesamiento --config config/flujo_procesamiento.json `
  --paquete out/glosas/paquete --video test_videos/ejemplo.mp4
```

```powershell
# Validar la configuración del dataset
python -m vision_pipeline validate-config --config config/dataset.json

# Inventario sin generar salidas (~1218 videos)
python -m vision_pipeline build-dataset --config config/dataset.json --dry-run

# Piloto con un video léxico
python -m vision_pipeline build-dataset --config config/dataset.json `
  --sample-id vb_000001 --output-root ../dataset_out_pilot --ignore-audio

# Validar el paquete generado
python -m vision_pipeline inspect-dataset --root ../dataset_out_pilot --json

# Benchmark SC-005 con un clip de 10 s (1920x1080, 30 fps)
python benchmarks/benchmark_dataset.py --video ../out/benchmark_10s_30fps.mp4
```

Estructura de salida (una carpeta por variante, `processed.mp4` único por muestra):

```text
dataset_out/
  lexical_level/<clase>/<sample_id>/
    processed.mp4
    uniform/   frames/*.jpg  keypoints.json  metadata.json
    motion/    frames/*.jpg  keypoints.json  metadata.json
    quality/   frames/*.jpg  keypoints.json  metadata.json
    histogram/ frames/*.jpg  keypoints.json  metadata.json
  fruits_subset/<clase>/<sample_id>/...
  index.csv
  summary.json
```

- Cada variante `ok` contiene entre 10 y 15 frames; si el video no aporta 10 frames
  válidos se registra `failed` con `insufficient_frames`.
- La cadena `gaussian → saturation → grayscale → focus` se aplica antes de MediaPipe y
  la misma imagen filtrada se exporta y se usa en `processed.mp4`.
- `partial` indica detección incompleta de grupos; `failed` no produce `keypoints.json`.
- La máscara `pose_bbox` es adaptativa y usa la pose del frame analizado anterior; el mismo
  cálculo se reutiliza al exportar `processed.mp4`.
- `mirror` normaliza el espejado horizontal declarado, además de la rotación del contenedor.
- `summary.json` incluye `by_subset` con procesados, fallidos, faltantes, no etiquetados y
  `missing_reasons`, incluso cuando el lote queda vacío.
- Reejecutar sin `--force` omite las variantes ya completadas.

### Encuadre adaptable 16:9 / 9:16

- Los videos horizontales 16:9 y verticales 9:16 se aceptan dentro de una tolerancia relativa
  del 2 %. Las demás proporciones conservan el recorte central histórico.
- La rotación declarada por el video (0°, 90°, 180° o 270°) se normaliza una sola vez antes de
  calcular el encuadre y se usan las dimensiones visibles resultantes.
- La salida mantiene el tamaño configurado (640×640 por defecto) con escala uniforme y
  letterbox, sin estirar la imagen.
- En los formatos objetivo, `VideoConditioner` calcula una ventana cuadrada con pose, brazos y
  ambas manos usando los landmarks del último cuadro analizado (sin una segunda inferencia por
  cuadro), la suaviza con `crop.adaptive_smoothing` y aplica `crop.adaptive_margin`. El primer
  cuadro usa el cuadro completo. Si faltan landmarks fiables, las manos se acercan al margen de
  seguridad o la ventana no cabe en la fuente, se conserva el cuadro completo.
- `build-dataset` exporta `metadata.json` con `schema_version: "1.1"` y
  `preprocess.framing` (orientación visible, rotación, proporción, dimensiones, método,
  `fallback_frames` y la traza ordenada de transformaciones). `processed.mp4` y los keyframes
  reutilizan exactamente esas transformaciones.
- `inspect-dataset` sigue aceptando muestras anteriores con `schema_version: "1.0"` y valida las
  nuevas contra `specs/005-encuadre-video/contracts/`.
- La selección de videos y las advertencias de la app móvil sobre brazos o rostro quedan fuera
  del alcance de este filtro.

## Inspección con esqueleto (`run --debug-skeleton`)

```powershell
python -m vision_pipeline run --config config/app_holistic.json `
  --source ../dataset/lsec_lexical_level_1.0.0/lexical_level/videos/vb_000001.mp4 `
  --debug-skeleton --ignore-audio --output-dir ../out/debug/vb_000001
```

Este modo usa `config/skeleton/holistic_lsec.json`, escribe un video de inspección con
torso, brazos, manos y un subconjunto de rostro, y nunca escribe en `dataset_out/`.

## Arquitectura

```
Fuente (archivo/cámara)
  → hilo de captura (cola acotada, drop-oldest en vivo)
  → crop + resize + letterbox
  → copia de análisis (256×256) → MediaPipe Landmarker
  → filtros TensorFlow/OpenCV con máscara de persona
  → render del esqueleto configurado
  → video + JSONL + keyframes + métricas
```

Decisiones relevantes:

- MediaPipe consume la copia **sin difuminar** pero con la misma geometría que la
  salida, por lo que las coordenadas normalizadas coinciden 1:1 con el frame final.
- Los filtros se aplican antes de dibujar el esqueleto.
- Si no hay máscara, el gaussiano no difumina el frame completo (evita resultados
  accidentales); se emite un warning una sola vez.

## Configuración (`config/app.json`)

| Sección | Campos principales |
|---|---|
| `source` | `type` (`file`/`camera`), `path`, `index`, `target_fps`, `max_frames` |
| `crop` | `mode` (`center`/`rect`), `rect`, `aspect`, `output_size`, `letterbox` |
| `mask` | `provider` (`ellipse`/`pose_bbox`/`selfie_segmenter`), `every_n`, `smoothing`, `feather` |
| `landmarks` | `enabled`, `model` (`pose`/`holistic`), `analysis_size`, `smoothing`, `model_path` |
| `skeleton` | `enabled`, `path` |
| `filters` | lista ordenada de filtros |
| `output` | `video`, `jsonl`, `metrics`, `frames`, `every_n`, `description` |
| `runtime` | `queue_size`, `drop_policy`, `warmup_frames`, `min_fps`, `show` |

Los paths se resuelven relativos al directorio desde donde ejecutas el comando.

### Filtro gaussiano

```json
{
  "name": "gaussian",
  "enabled": true,
  "target": "background",
  "sigma": 10.0,
  "radius": null,
  "backend": "tensorflow"
}
```

- `target: "background"` resalta a la persona difuminando el fondo.
- `target: "person"` difumina a la persona (privacidad).
- `backend: "opencv"` permite una ruta de respaldo sin TensorFlow.
- `radius: null` calcula `ceil(3·sigma)`.

## JSON de esqueleto

`config/skeleton/pose_default.json` usa nombres legibles de los 33 landmarks de
pose. `config/skeleton/hands_lsec.json` usa pose + manos (`left_hand_0..20`,
`right_hand_0..20`) y requiere `landmarks.model: "holistic"`.

```json
{
  "version": 1,
  "source": "pose",
  "points": {
    "base": ["left_shoulder", "right_shoulder"],
    "highlight": ["left_wrist", "right_wrist"]
  },
  "connections": [["left_shoulder", "left_wrist"]],
  "styles": {
    "point": { "radius": 4, "color": [0, 255, 0] },
    "line": { "thickness": 2, "color": [255, 255, 255] },
    "highlight": { "radius": 7, "color": [0, 200, 255], "glow": true }
  },
  "min_visibility": 0.5
}
```

Los colores se escriben en **RGB** y se convierten internamente a BGR. Los nombres
se validan al cargar el JSON; un nombre desconocido produce un error explícito.

## Contrato de salida

Una línea de `frames.jsonl` por frame:

```json
{
  "schema_version": "1.0",
  "session_id": "ses_20261031T140322Z_a1b2c3d4",
  "frame_id": "frm_000012",
  "frame_index": 12,
  "timestamp_ms": 400.0,
  "timestamp_iso": "2026-10-31T14:03:22.400Z",
  "description": "",
  "source": {"type": "file", "path": "input.mp4", "width": 1920, "height": 1080, "fps": 30.0},
  "transform": {"crop": [420, 0, 1080, 1080], "output": [640, 640], "scale": 0.593, "pad": [0, 0]},
  "image": {"path": ".../out/frames/frm_000012.jpg", "width": 640, "height": 640},
  "landmarks": {
    "pose": [{"id": 0, "name": "nose", "x": 0.51, "y": 0.22, "z": -0.12, "visibility": 0.99}]
  },
  "skeleton": {"config": "config/skeleton/pose_default.json", "points_drawn": ["nose"], "connections_drawn": []},
  "filters": [{"name": "gaussian", "target": "background", "sigma": 10.0}],
  "metrics": {"process_ms": 41.2, "fps_rolling": 24.3}
}
```

Reglas:

- `frame_id` es único y coincide con el nombre de la imagen cuando se guarda.
- `frame_index` y `timestamp_ms` son monótonos.
- `description` siempre existe; por defecto `""`.
- `transform` permite reconstruir la posición en el video original.
- `metrics.json` resume la sesión: frames, FPS, p50/p95, descartes y cumplimiento
  de `runtime.min_fps`.

## Añadir filtros

1. Crea `src/vision_pipeline/filters/mi_filtro.py`.
2. Hereda de `VideoFilter`, declara `name` y decora con `@register_filter`.
3. Añade la entrada en `filters` de `app.json`.

```python
from .base import FilterContext, VideoFilter
from .registry import register_filter

@register_filter
class PersonGlow(VideoFilter):
    name = "person_glow"

    def apply(self, frame, context: FilterContext):
        # context.mask: float32 [0,1] a resolución de salida (1 = persona)
        return frame
```

El pipeline incorpora los filtros de forma dinámica (`filters/<name>.py`), sin
tocar `pipeline.py`. Filtros futuros previstos: `person_glow`, `edge_outline`,
`color_boost`, `zoom`, `mosaic_privacy`, `background_removal`.

## Clasificador local de glosas individuales (prototipo)

El paquete `vision_pipeline.clasificacion` consume secuencias ya delimitadas de una
sola seña procedentes del pipeline MediaPipe: 10–15 keyframes con sus keypoints
Holistic (`pose`, `face`, `left_hand`, `right_hand`) y metadatos 1.0/1.1. No procesa
videos completos, no conecta con la app móvil ni con un backend y no cubre oraciones
ni WER.

- Prepara un tensor `float32 [1, 10, 450]` (48 puntos de manos/brazos y 42 de
  cara/torso, cinco valores por punto) con normalización por hombros y máscaras.
- Red LSTM de 7 unidades para manos/brazos y 3 para cara/torso, activaciones ReLU,
  compuertas sigmoidales, multiplicadores entrenables por unidad, capa densa ReLU,
  dropout y softmax. El modo opcional de regiones añade recortes `32×32` en escala
  de gris de mano izquierda, derecha y cara.
- Exporta paquetes TFLite `float32` separados para `puntos` y `regiones`, con firmas,
  vocabulario, orden de puntos, umbrales, multiplicadores y hash verificables.
- Devuelve `reconocido`, `indeterminado` o `invalido`; una confianza baja o cobertura
  insuficiente produce glosa nula y motivo trazable.

### Instalación del clasificador

```powershell
cd vision_pipeline
py -3.11 -m venv .venv-clasificacion
.\.venv-clasificacion\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[clasificacion,dev]"
python -m pytest tests/test_clasificacion_datos.py tests/test_clasificacion_preparacion.py
```

El entorno puede usar otro intérprete compatible ya instalado; en ese caso basta con
`pip install -e ".[clasificacion,dev]"` en el entorno aislado. Los videos originales,
`dataset_out`, keyframes, pesos y paquetes entrenados deben permanecer fuera de Git.

### Flujo local

```powershell
# 1. Auditar dataset_out (etiquetas, hashes, originales y uniform válido)
python -m vision_pipeline.clasificacion.cli auditar `
  --dataset ..\dataset_out --salida ..\out\glosas `
  --raiz-originales ..\dataset --raiz-manifiestos ..\dataset\lsec_lexical_level_1.0.0\lexical_level\manifests

# 2. Congelar particiones globales por clase (semilla fija)
python -m vision_pipeline.clasificacion.cli particionar `
  --inventario ..\out\glosas --semilla 42

# 3. Entrenar, exportar y evaluar en la partición reservada
python -m vision_pipeline.clasificacion.cli entrenar `
  --datos ..\out\glosas --config config\clasificacion.json
python -m vision_pipeline.clasificacion.cli exportar `
  --modelo ..\out\glosas\modelo --salida ..\out\glosas\paquete
python -m vision_pipeline.clasificacion.cli evaluar `
  --paquete ..\out\glosas\paquete --particion prueba `
  --datos ..\out\glosas --revision ..\out\glosas\revision_humana.json

# 4. Inferir una secuencia delimitada y consultar multiplicadores
python -m vision_pipeline.clasificacion.cli inferir `
  --paquete ..\out\glosas\paquete --secuencia <ruta-a-keypoints.json>
python -m vision_pipeline.clasificacion.cli multiplicadores --ruta ..\out\glosas\paquete

# 5. Benchmark de latencia del clasificador (p50/p95 y tasa <1 s)
python benchmarks\benchmark_pipeline.py --config config\app.json `
  --paquete ..\out\glosas\paquete --secuencia <ruta-a-keypoints.json>
```

`auditar` solo acepta `lexical_level` y `fruits_subset`; resuelve las rutas dentro de
`dataset_out` y los videos originales únicamente dentro de las raíces autorizadas.
`particionar` exige al menos tres videos independientes por glosa, agrupa
globalmente por hash y `origin_id` verificable y aplica la regla
prueba = 1 si N=3, o el entero más cercano a N/4 con mitades hacia arriba;
validación = máx(1, ⌊desarrollo/5⌋); entrenamiento = el resto. La revisión humana
por una persona competente en LSEC debe registrarse aparte en `revision_humana.json`
(`realizada: true`, `muestra_por_clase` positivo por clase y `desacuerdos` con cada
caso resuelto o excluido) antes de considerar aceptable el informe. El manifiesto de
particiones debe estar congelado, coincidir con la semilla y el `hash_asignaciones`,
superar `verificar_particiones` y conservar el video de origen en cada resultado
trazable. Sin datos reales elegibles y esa evidencia, el informe marca bloqueos y
`aceptable: false`; la meta del 80% de SC-002 no puede darse por cumplida con datos
sintéticos.

El benchmark del clasificador registra p50/p95, la proporción de respuestas en menos
de un segundo (objetivo SC-004: ≥95%), calentamiento, equipo, configuración y
limitaciones. La medición corresponde al prototipo local y no sustituye la validación
en el entorno de referencia ni demuestra generalización entre intérpretes. La
separación por video no reemplaza una evaluación por intérprete. Las pruebas y esta
documentación no incluyen videos, keypoints reales ni pesos entrenados.

### Probar videos externos (`probar-video`)

`probar-video` es una herramienta opcional de prueba manual fuera del núcleo del
clasificador. Recorre el flujo desde un video externo hasta la inferencia: crea un
manifiesto temporal, ejecuta el pipeline MediaPipe Holistic con el preprocesamiento
de `config/dataset.json`, selecciona los 10–15 keyframes (uniform por defecto) y, si
existe el paquete TFLite, clasifica la secuencia delimitada resultante. El
clasificador en sí solo consume keyframes y keypoints. No modifica `dataset/` ni
`dataset_out/`; las salidas quedan en `out/videos_externos/`, ignorado por Git, y no
deben versionarse videos ni datos personales.

Coloca los videos `.mp4` en `test_videos/` en la raíz del repositorio (solo se
versiona `test_videos/.gitkeep`; el contenido está ignorado por Git):

~~~powershell
# Un video con etiqueta explícita (el nombre puede ser relativo a test_videos)
python -m vision_pipeline.clasificacion.cli probar-video `
  --video caro.mp4 --etiqueta caro

# Segmento concreto de la seña (segundos)
python -m vision_pipeline.clasificacion.cli probar-video `
  --video caro.mp4 --etiqueta caro --inicio 0.5 --fin 3.0

# Lote: todos los .mp4 de test_videos con etiquetas en test_videos/etiquetas.csv
# (columnas video,etiqueta)
python -m vision_pipeline.clasificacion.cli probar-video
~~~

- Si se omite `--paquete`, usa `out/glosas/paquete`. Cuando el paquete o
  `modelo.tflite` no existen, la preparación se considera exitosa y el JSON
  devuelve `inferencia.estado: "omitida"` con las rutas de `keypoints.json` y
  `metadata.json` listas para inferir más tarde.
- Cada video se escribe en `out/videos_externos/<video>/procesado/` e incluye
  `keypoints.json`, `metadata.json`, frames e `index.csv`; el manifiesto
  temporal queda en `out/videos_externos/<video>/entrada/`.
- El JSON resumen incluye `etiqueta_esperada`, `etiqueta_en_vocabulario`,
  `preparacion`, `inferencia` (estado, glosa, confianza, cobertura y motivo) y
  `acierto`. Si la etiqueta no está en el vocabulario del paquete (por ejemplo
  una glosa excluida por soporte insuficiente), `etiqueta_en_vocabulario` es
  `false` y `acierto` queda en `null`.
- El `sample_id` generado cumple el formato `vb_NNNNNN` del manifiesto léxico;
  puede fijarse con `--sample-id vb_900001`.

## Rendimiento

Estrategias ya implementadas:

- Gaussiano separable (dos pasadas) en TensorFlow.
- Análisis de landmarks a 256×256 independiente de la salida (640×640 por defecto).
- Máscara de segmentación cada `mask.every_n` frames con suavizado temporal.
- Dibujo solo de los puntos/conexiones configurados.
- Hilo de captura con cola acotada y descarte del frame más viejo en vivo.
- Video escrito con OpenCV; `frames: keyframes` evita guardar imágenes por frame.

Usa `benchmark` y revisa `out/metrics.json`. Si no alcanzas 15 FPS:

1. Baja `landmarks.analysis_size` a `[192, 192]`.
2. Sube `mask.every_n` a `3` o usa `mask.provider: "ellipse"`.
3. Reduce `crop.output_size` a `[480, 480]`.
4. Usa `skeleton` con menos puntos.
5. En archivos, `source.target_fps: 15` descarta frames de entrada.

## Pruebas

```powershell
pytest
```

Las pruebas cubren geometría/letterbox, configuración, máscara y composición,
kernel gaussiano, JSON de esqueleto y contrato del registro. Las que dependen de
TensorFlow se omiten si no está instalado.

## Estructura

```
src/vision_pipeline/
├─ cli.py              # run / benchmark / validate-config / build-dataset / inspect-dataset
├─ config.py           # esquema y validación
├─ geometry.py         # crop, letterbox y mapeo
├─ capture.py          # hilo lector
├─ pipeline.py         # orquestación
├─ records.py          # contrato JSON
├─ metrics.py          # FPS y latencias
├─ dataset/            # manifiestos, sampling, analyzer, export, builder
├─ filters/            # gaussiano, saturación, gris, enfoque, máscaras
├─ landmarks/          # MediaPipe, suavizado, esquema
├─ render/             # esqueleto configurable
└─ io/                 # JSONL, video, imágenes
```

## Limitaciones actuales

- La integración con la app Android (TFLite/streaming móvil) queda fuera de esta fase.
- El modo `LIVE_STREAM` de MediaPipe no está implementado; se usa `VIDEO` síncrono
  para garantizar la correspondencia frame ↔ JSON.
- El video se escribe con OpenCV (`mp4v` por defecto); para H.264 puede requerirse
  un build de OpenCV con soporte o cambiar el `fourcc`.
