# Data Model: Filtro de video y keypoints 3D

**Feature**: `004-filtro-mediapipe` | **Fecha**: 2026-12-06

Los modelos se implementan con Pydantic 2 en `vision_pipeline/dataset/models.py` (nuevos) y
reutilizan `LandmarkRecord` de `vision_pipeline/records.py` para los puntos. Los JSON siguen
`schema_version = "1.0"`.

---

## Relaciones

```text
DatasetInventory
 ├── ManifestEntry (0..N)  ── 1 video léxico
 ├── FruitVideo (0..N)     ── 1 video de LSecFruits_subset
 │     └── SampleRef (1 por video)
 │           ├── ProcessedVideo (1: video con efectos)
 │           └── VariantOutput (4: uniform | motion | quality | histogram)
 │                 ├── FrameKeypoints (10–15)
 │                 │     └── Keypoint3D (33 pose + 468 face + 21+21 hands)
 │                 └── SampleMetadata
 └── MissingEntry (0..N)
```

---

## Entidades

### `ManifestEntry`

Fila normalizada del manifiesto léxico.

| Campo | Tipo | Obligatorio | Validación |
|---|---|---|---|
| `sample_id` | `str` | Sí | Patrón `vb_\d{6}` |
| `subset` | `Literal["lexical_level"]` | Sí | — |
| `package_root` | `Path` | Sí | Directorio que contiene `video_path` |
| `video_path` | `Path` | Sí | Debe existir para procesarse |
| `label` | `str` | Sí | `label_clean`; si está vacía, la muestra queda `unlabeled` (sin fallback) |
| `label_raw` | `str \| None` | No | Texto original; solo trazabilidad |
| `label_source` | `Literal["manifest"]` | Sí | — |
| `split` | `str \| None` | No | `train`/`val`/`test` si el manifiesto lo define |
| `status` | `str` | Sí | Solo `ok` se procesa como etiquetado |
| `video_sha256` | `str \| None` | No | 64 hex si está presente |
| `manifest_path` | `Path \| None` | No | Archivo de manifiesto que aportó la fila |

**Regla**: `label` vacía → estado `unlabeled`; no entra al conjunto etiquetado.

### `FruitVideo`

Video de `LSecFruits_subset` sin manifiesto; la carpeta aporta la glosa.

| Campo | Tipo | Obligatorio | Validación |
|---|---|---|---|
| `video_path` | `Path` | Sí | Debe existir bajo `LSecFruits_subset/raw/` |
| `folder_label` | `str` | Sí | Nombre de carpeta original, no vacío |
| `label` | `str` | Sí | `folder_label` normalizado |
| `label_source` | `Literal["folder"]` | Sí | — |
| `video_sha256` | `str \| None` | No | 64 hex si se calcula |

### `SampleRef`

Unidad de trabajo del builder.

| Campo | Tipo | Validación |
|---|---|---|
| `sample_id` | `str` | Único en el inventario; léxico `vb_XXXXXX`, fruits `fruit_<slug>_<stem>` |
| `subset` | `Literal["lexical_level","fruits_subset"]` | — |
| `class_label` | `str` | No vacío |
| `class_slug` | `str` | Minúsculas, `[a-z0-9_-]`, sin acentos |
| `video_path` | `Path` | Existe |
| `label_source` | `Literal["manifest","folder"]` | — |
| `manifest` | `ManifestEntry \| None` | `None` para fruits |
| `origin` | `Literal["full_video"]` | — |
| `duration_ms` | `float` | `> 0` |
| `split` | `str \| None` | — |

### `Keypoint3D`

| Campo | Tipo | Validación |
|---|---|---|
| `id` | `int` | `>= 0`, índice dentro del grupo |
| `name` | `str` | Nombre estable |
| `x` | `float` | `[0, 1]` normalizado al frame exportado |
| `y` | `float` | `[0, 1]` |
| `z` | `float` | Profundidad relativa; sin rango fijo |
| `visibility` | `float` | `[0, 1]`; `1.0` si no aplica |
| `presence` | `float \| None` | `[0, 1]`; solo pose si MediaPipe lo entrega |
| `out_of_frame` | `bool` | `true` si alguna coordenada original quedó fuera de `[0,1]`; el punto se conserva con `x`/`y` acotados pero no disponible (`presence`/`visibility` a 0) |
| `world` | `{x,y,z} \| None` | Metros, si el grupo lo expone (pose/manos) |

### `FrameKeypoints`

| Campo | Tipo | Validación |
|---|---|---|
| `frame_index` | `int` | `>= 0`, monótono creciente |
| `timestamp_ms` | `float` | `>= 0`, monótono |
| `image` | `str \| None` | Ruta relativa si se guardó imagen |
| `groups` | `dict[str, list[Keypoint3D]]` | Claves `pose`, `face`, `left_hand`, `right_hand` |
| `scores` | `{motion, quality, histogram}` | `[0, 1]` cuando aplique |
| `detection` | `{pose: bool, face: bool, left_hand: bool, right_hand: bool}` | — |

### `VariantOutput`

| Campo | Tipo | Validación |
|---|---|---|
| `variant` | `Literal["uniform","motion","quality","histogram"]` | — |
| `target_frames` | `int` | `10 <= target_frames <= 15` |
| `frames` | `list[FrameKeypoints]` | Ordenados, sin índices repetidos; 10–15 en `ok`; menos de 10 => `failed` |
| `status` | `Literal["ok","partial","failed"]` | `partial` solo por detección incompleta de grupos |
| `error` | `str \| None` | Obligatorio si `failed` |

### `SampleMetadata`

| Campo | Tipo | Validación |
|---|---|---|
| `schema_version` | `str` | `"1.0"` |
| `sample_id` | `str` | — |
| `subset` | `Literal["lexical_level","fruits_subset"]` | — |
| `class_label` | `str` | No vacío |
| `class_slug` | `str` | — |
| `label_source` | `Literal["manifest","folder"]` | — |
| `split` | `str \| None` | — |
| `variant` | `str` | — |
| `origin` | `Literal["full_video"]` | — |
| `video` | `{path, sha256?, duration_ms, width, height, fps}` | — |
| `source` | `{manifest_path?, folder_path?}` | — |
| `preprocess` | `{filters: list, output_size: [int,int], grayscale: bool}` | Orden `gaussian → saturation → grayscale → focus`; detección sobre ese frame |
| `sampling` | `{strategy, target_frames, params}` | `10 <= target_frames <= 15`; `params` incluye `min_gap_frames`, `histogram_bins`, `analysis_target_fps`, `analysis_max_frames`, `analysis_fps`, `frame_stride` y `criteria` (criterio aplicado por la estrategia) |
| `artifacts` | `{processed_video: str, frames_dir: str}` | `processed_video` una vez por muestra |
| `frames_written` | `int` | `>= 0` |
| `metrics` | `{frames_processed, keyframes_selected, elapsed_ms, group_coverage, group_coverage_by_group, coverage_threshold, person_presence, analysis_fps, frame_stride}` | `frames_processed >= 0`; `keyframes_selected >= 0`; `elapsed_ms >= 0`; coberturas y umbral en `[0,1]` o `null` |
| `created_at` | `str` | ISO 8601 UTC |
| `status` | `Literal["ok","partial","failed"]` | — |
| `error` | `str \| None` | Obligatorio si `status = failed` |
| `ambiguous_person` | `bool` | `true` si se detectaron varias personas |
| `dominant_person` | `Literal["mediapipe_primary"] \| None` | `null` si no se pudo verificar la persona dominante o hubo ambigüedad |

### `DatasetInventory`

| Campo | Tipo |
|---|---|
| `lexical_level` | `list[SampleRef]` |
| `fruits_subset` | `list[SampleRef]` |
| `missing` | `list[MissingEntry]` |
| `manifest_found` | `Path \| None` |

### `MissingEntry`

| Campo | Tipo | Descripción |
|---|---|---|
| `sample_id` | `str \| None` | Del manifiesto; `None` si es un video de fruits |
| `video_path` | `Path` | Ruta declarada |
| `subset` | `Literal["lexical_level","fruits_subset"]` | — |
| `reason` | `str` | `not_found`, `unreadable`, `status_not_ok`, `unlabeled`, `unsupported_format` |

---

## Reglas de validación transversales

1. **3D obligatorio**: todo `Keypoint3D` incluye `x`, `y` y `z`; `z` no se omite ni se fuerza a 0
   cuando MediaPipe lo entrega.
2. **Trazabilidad**: cada muestra-variante referencia el video y el manifiesto léxico o la carpeta
   de `LSecFruits_subset` que aportó la etiqueta.
3. **Sin duplicados**: dentro de una variante no se repite `frame_index`; entre variantes el
   solapamiento está permitido y no se aplica ningún umbral, porque las variantes se comparan por
   la calidad de su resultado, no por obligar a que seleccionen frames distintos.
4. **Etiqueta**: una muestra etiquetada siempre tiene `class_label` no vacía y `label_source`
   declarado; no hay muestras sin subconjunto.
5. **Estado**: `failed` no produce `keypoints.json` consumible; `partial` lo produce con
   `detection` indicando grupos ausentes.
6. **Rutas relativas**: en JSON se guardan rutas relativas a `dataset_out/`; en `index.csv` se
   guarda la ruta relativa a la raíz del repositorio.
7. **Video único por muestra**: cada muestra tiene un `processed.mp4` con efectos; las cuatro
   variantes lo referencian y no lo duplican.
8. **Rango de frames**: una variante `ok` contiene entre 10 y 15 frames; si el video no aporta al
   menos 10 frames válidos, se marca `failed` con `insufficient_frames` y no se empaqueta.
   `partial` solo indica detección incompleta de grupos, no falta de frames.
9. **Origen**: todas las muestras declaran `origin = "full_video"`; no existen segmentos EAF.
10. **Orden de acondicionamiento**: la cadena `gaussian → saturation → grayscale → focus` se aplica
    antes de MediaPipe; la misma imagen filtrada se exporta y se usa en `processed.mp4`.
11. **Cobertura agregada**: `summary.metrics.group_coverage` es el promedio ponderado por frames
    evaluables de las muestras; `metadata.metrics.group_coverage` es la cobertura de esa
    muestra-variante. El umbral `coverage_threshold` (0.90) se declara en ambos niveles.
12. **Criterios de muestreo**: `metadata.sampling.params.criteria` declara el criterio aplicado por
    la estrategia (`temporal_coverage`, `max_mean_absolute_difference`, `max_laplacian_variance` o
    `max_luminance_histogram_distance`); `inspect-dataset` lo valida contra la estrategia.
13. **Puntos fuera de encuadre**: si un punto original queda fuera de `[0,1]`, se marca
    `out_of_frame = true`, se acotan `x`/`y` al rango contractual y se anula su disponibilidad
    (`presence` o `visibility`) en lugar de omitirlo o recortarlo en silencio.

## Transiciones de estado

```text
discovered → lexical_level | fruits_subset | missing
lexical_level → analyzed → sampled ×4 → exported (ok | partial | failed)
fruits_subset → analyzed → sampled ×4 → exported (ok | partial | failed)
missing       → reported (sin más pasos)
```

Un `failed` se registra en `index.csv` con `error` y puede reprocesarse con `--force`.
