# Data Model: Mediapipe tester (`009-mediapipe-tester`)

## Entidades principales

### 1. `ConfiguracionExtraccionTester`
Subconjunto validado de la configuración del dataset de entrenamiento (`config/dataset.json`) usado por Mediapipe tester.

| Campo | Tipo | Obligatorio | Reglas de validación |
|-------|------|-------------|----------------------|
| `ruta_origen` | `Path` | Sí | Archivo JSON existente y legible. |
| `landmarks` | `LandmarksConfig` | Sí | `enabled=True`, `model="holistic"`, `analysis_size` positivo, umbrales en `[0, 1]`, `smoothing` en `[0, 1)`. |
| `crop` | `CropConfig` | Sí | `output_size` positivo; si `mode="rect"`, `rect` con ancho/alto > 0; `adaptive_margin` en `[0, 1]`, `adaptive_smoothing` en `(0, 1]`. |
| `mask` | `MaskConfig` | Sí | `every_n >= 1`, `feather >= 0`, `expand` en `[0, 2]`. |
| `mirror` | `bool` | No (defecto `False`) | Espejado horizontal aplicado al encuadre. |
| `filters` | `list[FilterConfig]` | No (defecto `[]`) | Solo se instancia y ejecuta la cadena de filtros con `enabled=True` en modo video grabado. |

**Campos ignorados deliberadamente**: `dataset`, `sampling`, `face`, `debug` y cualquier clave de aumentación o particionado.

---

### 2. `SolicitudPruebaMediapipe`
Parámetros de ejecución validados de una sesión de Mediapipe tester.

| Campo | Tipo | Obligatorio | Reglas de validación |
|-------|------|-------------|----------------------|
| `modo` | `Literal["camara", "video"]` | Sí | Excluyente: o bien cámara o bien archivo de video. |
| `indice_camara` | `int \| None` | Si `modo == "camara"` | Entero `>= 0`. |
| `ruta_video` | `Path \| None` | Si `modo == "video"` | Archivo existente y legible. |
| `ruta_config` | `Path` | No (defecto `config/dataset.json`) | Archivo JSON válido para `ConfiguracionExtraccionTester`. |
| `ruta_esqueleto` | `Path` | No (defecto `config/skeleton/holistic_lsec.json`) | Archivo de definición de esqueleto válido y compatible con `holistic`. |
| `ruta_salida` | `Path \| None` | No | Solo en `modo == "video"`. Defecto: `out/mediapipe_tester/<stem>_procesado.mp4`. No puede coincidir con `ruta_video` ni residir dentro de directorios de dataset (`dataset`, `dataset_out`, `dataset_augmented`). |
| `max_fotogramas` | `int \| None` | No | Si se indica, debe ser `> 0` (útil para pruebas automatizadas). |
| `mostrar_ventana` | `bool` | No | `True` por defecto en `modo == "camara"`, `False` por defecto en `modo == "video"`. |

---

### 3. `ResultadoPruebaMediapipe`
Resumen estructurado emitido al finalizar una ejecución (especialmente `FR-010`).

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `modo` | `Literal["camara", "video"]` | Modo ejecutado. |
| `configuracion` | `str` | Ruta de la configuración del dataset consumida. |
| `esqueleto` | `str` | Ruta de la definición de esqueleto utilizada. |
| `entrada` | `str` | Ruta del video o identificador `camara:<indice>`. |
| `video_salida` | `str \| None` | Ruta absoluta del video generado (solo en modo `video`, `None` en `camara`). |
| `filtros_aplicados` | `list[str]` | Nombres de filtros activos aplicados (vacío en modo `camara`). |
| `fotogramas_procesados` | `int` | Total de fotogramas procesados exitosamente. |
| `fotogramas_con_deteccion` | `int` | Fotogramas con al menos un grupo de keypoints detectado. |
| `fotogramas_sin_deteccion` | `int` | Fotogramas donde no se detectaron keypoints. |
| `duracion_s` | `float` | Duración total de la ejecución en segundos. |
| `fps_medio` | `float` | Tasa media de procesamiento observada. |
| `latencia_p95_ms` | `float` | Percentil 95 de latencia por fotograma en milisegundos. |
| `interrumpido` | `bool` | `True` si finalizó por interrupción manual o desconexión de cámara. |

---

## Relaciones y ciclo de vida

1. `SolicitudPruebaMediapipe` valida la entrada y resuelve `ConfiguracionExtraccionTester` + `SkeletonConfig` antes de abrir la cámara, el video o el escritor de salida (`FR-007`).
2. Durante el ciclo de fotogramas:
   - `FrameSource` produce `CapturedFrame` (`drop_policy="oldest"` en cámara, `"block"` en video).
   - `AcondicionadorGeometria` produce `fotograma_base` (orientación + espejado + encuadre).
   - `MediaPipeLandmarker` + `LandmarkSmoother` extraen keypoints sobre `fotograma_base` redimensionado a `analysis_size`.
   - En `video`: `MaskProvider` + cadena de `VideoFilter` transforman `fotograma_base` → `SkeletonRenderer` proyecta el esqueleto → `VideoFrameWriter` escribe el fotograma.
   - En `camara`: `SkeletonRenderer` proyecta el esqueleto sobre `fotograma_base` → ventana en vivo.
3. Al finalizar (normalmente o por interrupción), se liberan todos los recursos (`finally`) y se devuelve `ResultadoPruebaMediapipe`.
