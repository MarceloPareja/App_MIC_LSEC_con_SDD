# Quickstart: Filtro de video y extracción de esqueleto 3D

**Feature**: `004-filtro-mediapipe` | **Fecha**: 2026-12-06

## Prerrequisitos

- Python 3.10–3.13.
- Entorno virtual de `vision_pipeline` activado.
- Modelo `vision_pipeline/models/holistic_landmarker.task` presente (si falta, `build-dataset` lo
  descarga la primera vez con `auto_download: true`).
- Dataset disponible en `dataset/` (raíz del repositorio).

```powershell
cd vision_pipeline
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -c "import mediapipe, cv2, numpy, pydantic; print('ok')"
```

## Escenario 1 — Validar configuración

```powershell
python -m vision_pipeline.cli validate-config --config config/dataset.json
```

**Esperado**: salida `ok` con `target_frames=15`, mínimo de 10 frames, estrategias
`uniform,motion,quality,histogram`, `landmarks.model=holistic` y filtros en orden
`gaussian,saturation,grayscale,focus` antes de la detección.

## Escenario 2 — Inventario en seco (solo alcance de glosas)

```powershell
python -m vision_pipeline.cli build-dataset --config config/dataset.json --dry-run
```

**Esperado**: reporte JSON en stdout con `counts.lexical_videos ≈ 1142`,
`counts.fruits_videos = 76`, `counts.missing_videos >= 0`; no debe crear `summary.json`,
`index.csv` ni `frames/`. No debe listar videos de `sentence_level` ni `FrasesFrutas`.

## Escenario 3 — Prueba piloto (un video léxico)

```powershell
python -m vision_pipeline.cli build-dataset `
  --config config/dataset.json `
  --sample-id vb_000001 `
  --ignore-audio `
  --output-root ../dataset_out_pilot
```

**Esperado** en `dataset_out_pilot/`:

```text
lexical_level/<clase>/vb_000001/
  processed.mp4
  uniform/   frames/*.jpg  keypoints.json  metadata.json
  motion/    frames/*.jpg  keypoints.json  metadata.json
  quality/   frames/*.jpg  keypoints.json  metadata.json
  histogram/ frames/*.jpg  keypoints.json  metadata.json
```

Verificaciones:
- Cada variante tiene entre 10 y 15 imágenes. Si el video no aporta 10 frames válidos, la ejecución
  debe registrar `failed` con `insufficient_frames` y no debe crear el paquete.
- `keypoints.json` tiene `schema_version: "1.0"` y cada punto con `x`, `y`, `z`.
- `metadata.json` declara `variant`, `origin: "full_video"`, `label_source: "manifest"`,
  `class_label`, `artifacts.processed_video` y `metrics` (`frames_processed`, `keyframes_selected`,
  `elapsed_ms`, `group_coverage`).
- `processed.mp4` existe una sola vez en la carpeta de la muestra.
- `frames_written` coincide con la cantidad real.
- `group_coverage` es ≥ 0.90 cuando la persona está completa en el encuadre (SC-002).
- Los frames, `keypoints.json` y `processed.mp4` provienen del mismo frame acondicionado que se usó
  para la detección (cadena `gaussian → saturation → grayscale → focus`).

## Escenario 4 — Prueba de LSecFruits_subset

```powershell
python -m vision_pipeline.cli build-dataset `
  --config config/dataset.json `
  --subsets fruits_subset `
  --max-videos 1 `
  --output-root ../dataset_out_fruits
```

**Esperado**:
- Una muestra bajo `fruits_subset/<class_slug>/<sample_id>/`.
- `metadata.json` con `label_source: "folder"`, `subset: "fruits_subset"` y `origin: "full_video"`.
- `class_label` derivada del nombre de carpeta (por ejemplo `BADEA`).

## Escenario 5 — Inspección con esqueleto (video único)

```powershell
python -m vision_pipeline.cli run `
  --config config/app_holistic.json `
  --source ../dataset/lsec_lexical_level_1.0.0/lexical_level/videos/vb_000001.mp4 `
  --debug-skeleton `
  --ignore-audio `
  --output-dir ../out/debug/vb_000001
```

**Esperado**:
- `out/debug/vb_000001/` contiene un video de inspección con esqueleto dibujado (por ejemplo
  `skeleton.mp4` o el nombre configurado), `frames/` y `landmarks.jsonl`.
- Nada se escribe en `dataset_out/`.

## Escenario 6 — Validación de contratos

```powershell
python -m vision_pipeline.cli inspect-dataset --root ../dataset_out_pilot
```

**Esperado**: `ok=true`, sin errores de esquema, `z` presente, `frame_index` monótono, 10–15
frames por variante completa y `metrics` presente en `metadata.json` y `summary.json`.

## Escenario 7 — Lote piloto (10 videos léxicos)

```powershell
python -m vision_pipeline.cli build-dataset `
  --config config/dataset.json `
  --subsets lexical_level `
  --max-videos 10 `
  --output-root ../dataset_out_batch
```

**Esperado**: `summary.json` con `lexical_videos <= 10`, `fruits_videos = 0`,
`variants_ok + variants_partial + variants_failed` coherente con las muestras procesadas y el bloque
`metrics` agregado.

## Escenario 8 — Reanudación

```powershell
# ejecutar dos veces el mismo comando
python -m vision_pipeline.cli build-dataset --config config/dataset.json --sample-id vb_000001 --output-root ../dataset_out_pilot
python -m vision_pipeline.cli build-dataset --config config/dataset.json --sample-id vb_000001 --output-root ../dataset_out_pilot
```

**Esperado**: la segunda ejecución reporta `skipped` y no sobrescribe archivos, salvo que se pase
`--force`.

## Estructura de salida esperada

```text
dataset_out/
  lexical_level/
    <clase>/
      <sample_id>/
        processed.mp4
        uniform/
          frames/
          keypoints.json
          metadata.json
        motion/...
        quality/...
        histogram/...
  fruits_subset/
    <clase>/
      <sample_id>/
        processed.mp4
        uniform/...
        motion/...
        quality/...
        histogram/...
  index.csv
  summary.json
```

## Errores esperados

| Caso | Comando | Resultado |
|---|---|---|
| Config ausente | `build-dataset --config noexiste.json` | código 2, mensaje claro |
| Video corrupto | lote con un MP4 dañado | `status=failed` en `index.csv`, el lote continúa |
| Sin persona | video sin detección | `partial` o `failed` según cobertura; nunca paquete silencioso |
| Sample inexistente | `--sample-id vb_999999` | `counts.samples == 0`, mensaje claro |

## Pruebas automatizadas (TDD)

```powershell
python -m pytest tests/test_dataset_models.py -q
python -m pytest tests/test_dataset_manifests.py -q
python -m pytest tests/test_dataset_sampling.py -q
python -m pytest tests/test_dataset_discovery.py -q
python -m pytest tests/test_dataset_analyzer.py -q
python -m pytest tests/test_dataset_builder.py -q
python -m pytest tests/test_dataset_filters.py -q
python -m pytest tests/test_dataset_contracts.py -q
python -m pytest tests/test_dataset_errors.py -q
python -m pytest -q
```

## Criterio de aceptación manual

La funcionalidad está lista cuando:
- `build-dataset --dry-run` reporta ~1.218 videos seleccionados (1.142 léxicos + 76 fruits).
- Un video léxico produce 4 variantes × 10–15 frames + `keypoints.json` + `metadata.json` + `processed.mp4`.
- Un video de `LSecFruits_subset` produce salida etiquetada por carpeta.
- `inspect-dataset` devuelve válido.
- Un video corrupto no detiene el lote.
- El modo `--debug-skeleton` genera video de inspección sin contaminar `dataset_out/`.
