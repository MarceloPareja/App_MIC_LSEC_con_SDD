# Implementation Plan: Filtro de video y extracción de esqueleto 3D

**Branch**: `004-filtro-mediapipe` | **Date**: 2026-12-06 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/004-filtro-mediapipe/spec.md`

## Summary

Construir, sobre el paquete Python existente `vision_pipeline`, un pipeline de preparación de
dataset que procese únicamente los videos etiquetados a nivel de glosa: `lsec_lexical_level_1.0.0`
(1 142 videos) y `LSecFruits_subset` (76 videos), para un total de 1 218 videos. El pipeline extrae
entre 10 y 15 frames clave por video con cuatro estrategias de muestreo comparables (uniforme,
movimiento, calidad, histograma) y exporta, por muestra, imágenes de frames, un archivo de keypoints
3D, metadatos y un video procesado con efectos. La detección usa el `MediaPipeLandmarker` holistic ya
implementado, que entrega pose (torso y brazos), rostro y ambas manos con `(x, y, z)`, y se ejecuta
sobre el frame ya acondicionado con la cadena `gaussian → saturation → grayscale → focus`; la misma
imagen filtrada se exporta y alimenta `processed.mp4`. Las etiquetas se derivan de `label_clean` del
manifiesto léxico y del nombre de carpeta de `LSecFruits_subset`.
Cada video completo es una muestra; no se usan EAF/PFSX ni se procesan videos fuera de esos dos
subconjuntos. El filtro se usa solo para entrenamiento y no se acopla a la app móvil.

## Technical Context

**Language/Version**: Python 3.10–3.13 (rango ya declarado en `vision_pipeline/pyproject.toml`)

**Primary Dependencies**: MediaPipe Tasks (`holistic_landmarker`), OpenCV (`opencv-contrib-python`), NumPy, Pydantic 2, TensorFlow opcional para el filtro gaussiano; stdlib `csv` y `pathlib` para el manifiesto léxico y el recorrido de carpetas de `LSecFruits_subset`.

**Storage**: Sistema de archivos. Entrada `dataset/` (MP4 del manifiesto léxico y carpetas de `LSecFruits_subset`); salida `dataset_out/` con JPEG, JSON de keypoints 3D, JSON de metadatos, `processed.mp4` y CSV/JSON de índice.

**Testing**: `pytest` (suite existente en `vision_pipeline/tests/`, sin dependencia de MediaPipe/TensorFlow en pruebas unitarias mediante dobles).

**Target Platform**: CLI de escritorio/servidor (Windows de desarrollo, Linux de ejecución por lotes). Funciona offline; la descarga del modelo holistic solo ocurre la primera vez.

**Project Type**: Librería + CLI de procesamiento de datos (no servicio web, no app móvil).

**Performance Goals**: Procesar un video de hasta 10 s en < 30 s en CPU de referencia; analizar landmarks a 256×256 y extraer imágenes solo de los frames seleccionados; soportar 1 218 videos en ejecuciones reanudables.

**Constraints**: Muestreo determinista y comparable entre variantes, con 10–15 frames por variante y mínimo obligatorio de 10 (si no se alcanza, el video se marca `failed` con `insufficient_frames`); keypoints con `(x, y, z)`; detección sobre el frame filtrado; video procesado con efectos como artefacto; rostro de baja granularidad sin identificación biométrica; sin integración con la app móvil; procesamiento exclusivo de la pista de video, sin leer ni decodificar audio; ejecución por lote tolerante a fallos por video.

**Scale/Scope**: 1 218 videos (1 142 léxicos + 76 de `LSecFruits_subset`), 4 variantes por video, 10–15 frames por variante; 33 puntos de pose + 468 de rostro + 21 por mano; un video procesado con efectos por muestra.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

No existe `.specify/memory/constitution.md` en el repositorio. Los gates se derivan de los
requisitos del proyecto (`plan sistema/Requisitos.md`, RQF1) y de la especificación aprobada:

| Gate | Evidence | Result |
|---|---|---|
| G1. Alineación con RQF1: 10–15 frames, esqueleto, mapa de puntos, JSON, video con efectos y saturación | Spec FR-002/004/010/033/036/037/038; plan §Phase 1 | PASS |
| G2. Keypoints 3D reales `(x, y, z)` | `MediaPipeLandmarker._convert` ya persiste `z`; `LandmarkRecord` ya expone `z` | PASS |
| G3. Holistic: torso, brazos, manos y rostro | `app_holistic.json` usa `landmarks.model="holistic"` y produce grupos `pose`, `face`, `left_hand`, `right_hand` | PASS |
| G4. Reutilizar el código existente, no reescribirlo | Se extienden `landmarks/`, `filters/`, `records.py`, `cli.py`; se añade el subpaquete `dataset/` | PASS |
| G5. Independiente de la app móvil | Sin endpoints, sin Android; salida en disco | PASS |
| G6. Determinismo y comparabilidad del dataset | Muestreo puro y ordenado; una carpeta por variante; contratos versionados | PASS |
| G7. Privacidad: rostro no biométrico | Rostro de baja granularidad, sin embeddings ni identidad; configurable para omitirlo | PASS |

Sin violaciones; no se requiere `Complexity Tracking`.

## Project Structure

### Documentation (this feature)

```text
specs/004-filtro-mediapipe/
├── plan.md              # Este archivo
├── research.md          # Fase 0: decisiones técnicas
├── data-model.md        # Fase 1: entidades y contratos de datos
├── quickstart.md        # Fase 1: guía de validación ejecutable
├── contracts/
│   ├── cli.md
│   ├── keypoints.schema.json
│   ├── metadata.schema.json
│   └── dataset-index.schema.json
└── tasks.md             # Fase 2 (/speckit.tasks)
```

### Source Code (repository root)

```text
vision_pipeline/
├── config/
│   ├── dataset.json                  # NUEVO: configuración de construcción del dataset
│   ├── app_holistic.json             # existente (referencia de holistic)
│   └── skeleton/
│       ├── hands_lsec.json           # existente
│       └── holistic_lsec.json        # NUEVO: depuración con torso+brazos+manos+rostro
├── src/vision_pipeline/
│   ├── cli.py                        # EXTENDER: build-dataset, inspect-dataset, --debug-skeleton
│   ├── config.py                     # EXTENDER: presencia opcional en Landmark
│   ├── records.py                    # EXTENDER: LandmarkRecord.presence
│   ├── pipeline.py                   # REUTILIZAR: modo video único y render
│   ├── landmarks/
│   │   ├── mediapipe_source.py       # EXTENDER: rostro 468, presence, world landmarks de pose/manos
│   │   ├── schema.py                 # EXTENDER: Landmark.presence
│   │   └── smoothing.py              # REUTILIZAR
│   ├── filters/
│   │   ├── saturation.py             # NUEVO: realce cromático
│   │   ├── grayscale.py              # NUEVO: gris + CLAHE
│   │   ├── focus.py                  # NUEVO: unsharp mask
│   │   ├── gaussian.py               # REUTILIZAR
│   │   └── __init__.py               # EXTENDER: importar filtros nuevos
│   ├── render/                       # REUTILIZAR
│   └── dataset/                      # NUEVO subpaquete
│       ├── __init__.py
│       ├── config.py                 # DatasetConfig (Pydantic)
│       ├── models.py                 # ManifestEntry, FruitVideo, SampleRef, FrameKeypoints, SampleMetadata, DatasetInventory
│       ├── manifests.py              # manifiesto léxico y etiquetas por carpeta
│       ├── discovery.py              # inventario de lexical_level, fruits_subset y ausentes
│       ├── sampling.py               # 4 estrategias deterministas
│       ├── analyzer.py               # pasada única de análisis por video
│       ├── builder.py                # orquestación por lote y por video único
│       └── export.py                 # escritura de carpetas, keypoints, metadatos, video e índice
└── tests/
    ├── test_dataset_models.py        # NUEVO
    ├── test_dataset_manifests.py     # NUEVO
    ├── test_dataset_sampling.py      # NUEVO
    ├── test_dataset_discovery.py     # NUEVO
    ├── test_dataset_analyzer.py      # NUEVO
    ├── test_dataset_builder.py       # NUEVO
    ├── test_dataset_export.py        # NUEVO
    ├── test_dataset_contracts.py     # NUEVO
    ├── test_dataset_errors.py        # NUEVO
    ├── test_dataset_filters.py       # NUEVO
    └── test_landmarks_3d.py          # NUEVO
```

**Structure Decision**: Proyecto único Python. Se conserva el paquete `vision_pipeline` y se añade
un subpaquete `dataset/` especializado, evitando duplicar la captura, geometría, filtros, detección
y render existentes. La salida del dataset se escribe fuera del paquete, en `dataset_out/`.

## Implementation Phases

### Fase 0 — Investigación (`research.md`)

Resolver y documentar: conteo real de landmarks del modelo holistic, mapeo de etiquetas del
manifiesto léxico y de las carpetas de `LSecFruits_subset`, estrategia de dos pasadas para muestreo,
definición operativa del muestreo por histograma y validación del alcance sin EAF/PFSX.

### Fase 1 — Diseño y contratos

1. `data-model.md` con entidades, campos, validaciones y transiciones de estado.
2. `contracts/keypoints.schema.json`: keypoints 3D por frame.
3. `contracts/metadata.schema.json`: metadatos de muestra y variante.
4. `contracts/dataset-index.schema.json`: índice agregado del dataset.
5. `contracts/cli.md`: comandos y banderas.
6. `quickstart.md`: escenarios de validación ejecutables.

### Fase 2 — Implementación (la ejecuta `/speckit.implement`)

Orden previsto:

1. Extender `Landmark`/`LandmarkRecord` con `presence` y world landmarks; implementar en `mediapipe_source.py` la extracción de `pose_world_landmarks`, `left_hand_world_landmarks`, `right_hand_world_landmarks` y `presence`; ajustar nombres de rostro holistic.
2. Añadir filtros `saturation`, `grayscale` y `focus` con sus pruebas.
3. Crear `dataset/config.py`, `models.py`.
4. Implementar `manifests.py` con el manifiesto léxico y la etiqueta por carpeta de fruits.
5. Implementar `discovery.py` con las dos raíces y la detección de videos ausentes.
6. Implementar `sampling.py` (4 estrategias) con pruebas de determinismo y separación mínima.
7. Implementar `analyzer.py` (pasada de análisis con landmarker holistic).
8. Implementar `export.py` y `builder.py` (lote, reanudación, video procesado con efectos).
9. Integrar CLI `build-dataset`, `inspect-dataset` y `run --debug-skeleton`.
10. Configurar `config/dataset.json` y `config/skeleton/holistic_lsec.json`.
11. Prueba end-to-end sobre un subconjunto pequeño y documentación.

## Data Flow

```text
dataset/ (MP4 del manifiesto léxico + carpetas de LSecFruits_subset)
  │
  ├── discovery: lexical_level / fruits_subset / ausentes
  │
  ├── por muestra:
  │     manifiesto léxico → label_clean
  │     carpeta de fruits → class_slug
  │     analyzer (1 pasada) → filtros → MediaPipe → scores + landmarks 3D por frame
  │     sampling ×4 → índices de frames (10–15 por variante; < 10 válidos → failed)
  │     export ×4 → dataset_out/<subset>/<clase>/<sample>/<variante>/
  │                         frames/*.jpg + keypoints.json + metadata.json
  │     export video → dataset_out/<subset>/<clase>/<sample>/processed.mp4
  │
  └── videos fuera de los dos subconjuntos: se ignoran sin generar salidas
```

## Key Technical Decisions (resumen; detalle en `research.md`)

- Reutilizar `MediaPipeLandmarker` en `RunningMode.VIDEO` para correspondencia determinista frame↔timestamp.
- Aplicar `gaussian → saturation → grayscale → focus` antes de MediaPipe; detectar sobre el frame filtrado y exportar esa misma imagen, incluida en `processed.mp4` (FR-036/038).
- Mantener `x`, `y`, `z` normalizados de MediaPipe y añadir `presence`; extraer `pose_world_landmarks`, `left_hand_world_landmarks` y `right_hand_world_landmarks` cuando existan.
- Dos pasadas por video: análisis de scores y landmarks sobre frames filtrados, luego decodificación de solo los frames elegidos (evita retener todo el video en memoria).
- Cuatro muestreadores deterministas que devuelven entre 10 y 15 índices ordenados y sin duplicados; si el video no aporta 10 frames válidos, se marca `failed` con `insufficient_frames`.
- Etiqueta: `label_clean` en léxico; nombre de carpeta normalizado a `class_slug` en `LSecFruits_subset`.
- Sin EAF/PFSX: un video completo = una muestra, con `origin = full_video`.
- Alcance: solo `lexical_level` y `fruits_subset`; `sentence_level` y `FrasesFrutas` se ignoran.
- Video procesado con efectos: una vez por muestra, común a las cuatro variantes (FR-037).
- Video de inspección con esqueleto: solo `run --debug-skeleton`; nunca en el dataset.
- Audio: el pipeline abre solo el stream de video; `--ignore-audio` es declarativo y no se decodifica audio (FR-017).
- Métricas: `metadata.json` y `summary.json` registran frames procesados, frames clave, tiempo y cobertura de grupos (FR-015/SC-002).
