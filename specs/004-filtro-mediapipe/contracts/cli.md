# CLI Contract: `vision-pipeline`

**Feature**: `004-filtro-mediapipe` | **Versión del contrato**: 1.1

Todos los comandos se ejecutan desde `vision_pipeline/` con el entorno virtual activado.
Las rutas de configuración y de dataset se resuelven relativas al directorio de ejecución.

---

## `vision-pipeline build-dataset`

Construye el dataset de entrenamiento a nivel de glosa: lee el manifiesto léxico, recorre
`LSecFruits_subset` por carpetas, analiza landmarks 3D, aplica las cuatro estrategias de muestreo y
exporta imágenes, keypoints, metadatos y un video procesado con efectos por muestra.

```text
vision-pipeline build-dataset \
  --config config/dataset.json \
  [--dataset-root ../dataset] \
  [--output-root ../dataset_out] \
  [--subsets lexical_level,fruits_subset] \
  [--sample-id <id>] \
  [--strategy uniform,motion,quality,histogram] \
  [--max-videos N] \
  [--limit-frames N] \
  [--force] \
  [--dry-run] \
  [--ignore-audio]
```

| Flag | Tipo | Default | Descripción |
|---|---|---|---|
| `--config` | path | `config/dataset.json` | Configuración del dataset |
| `--dataset-root` | path | `dataset.root` del config | Raíz del corpus |
| `--output-root` | path | `dataset.output_root` del config | Raíz de salida |
| `--subsets` | CSV | `lexical_level,fruits_subset` | Subconjuntos a procesar |
| `--sample-id` | repeatable | — | Procesa solo esos `sample_id` |
| `--strategy` | CSV | las cuatro | Variantes a generar |
| `--max-videos` | int | — | Límite para pruebas |
| `--limit-frames` | int | — | Analiza solo los primeros N frames de cada video |
| `--force` | flag | false | Reprocesa variantes ya completadas |
| `--dry-run` | flag | false | Reporta el inventario sin generar salidas |
| `--ignore-audio` | flag | false | Declara explícitamente que no se procesa audio; el pipeline solo abre el stream de video |

**Salida estándar**: JSON con `counts` y rutas (`summary.json`, `index.csv`).

**Códigos de salida**: `0` todo ok o parcial; `1` fallo global (config inválida, sin inventario);
`2` error de uso; `130` interrumpido.

**Garantías**:
- Una carpeta por `sample_id`/`variant`.
- `keypoints.json` y `metadata.json` siempre que el estado sea `ok` o `partial`.
- `processed.mp4` (video con efectos) una sola vez por muestra; las variantes lo comparten.
- Entre 10 y 15 frames por variante `ok`; si el video no aporta 10 frames válidos se registra
  `status = "failed"` con `insufficient_frames`. `partial` solo indica detección incompleta de grupos.
- La detección de MediaPipe se ejecuta sobre el frame acondicionado; los frames exportados y
  `processed.mp4` usan esa misma imagen filtrada.
- El pipeline abre únicamente el stream de video; `--ignore-audio` no cambia el resultado porque
  el audio nunca se lee ni se decodifica.
- `metadata.json` y `summary.json` incluyen métricas de frames procesados, frames clave, tiempo y
  cobertura de grupos.
- Un video fallido no detiene el lote; se registra con `status = "failed"`.
- Reejecutar sin `--force` omite lo ya completado.
- Solo se procesan `lexical_level` y `fruits_subset`; `sentence_level` y `FrasesFrutas` se ignoran.

---

## `vision-pipeline inspect-dataset`

Valida un dataset generado contra los contratos y muestra conteos.

```text
vision-pipeline inspect-dataset --root ../dataset_out [--json]
```

Comprueba: esquemas de `keypoints.json` y `metadata.json`, existencia de imágenes y del video
procesado referenciados, `frame_index` monótono, `z` presente en todos los keypoints, conteo de
10–15 frames por variante completa y coherencia del `index.csv`.

**Códigos**: `0` válido; `1` hallazgos; `2` error de uso.

---

## `vision-pipeline run --debug-skeleton`

Modo de video único para inspección. Escribe el video con el esqueleto dibujado, además de los
frames y keypoints solicitados. Es independiente del video procesado con efectos que genera
`build-dataset` y no forma parte del dataset.

```text
vision-pipeline run \
  --config config/app_holistic.json \
  --source ../dataset/lsec_lexical_level_1.0.0/lexical_level/videos/vb_000001.mp4 \
  --debug-skeleton \
  --output-dir ../out/debug/<slug> \
  [--frames keyframes] \
  [--no-jsonl] \
  [--ignore-audio]
```

| Flag | Efecto |
|---|---|
| `--debug-skeleton` | Fuerza `write_video=true`, `skeleton.enabled=true` y `config/skeleton/holistic_lsec.json` |
| `--no-video` | Incompatible con `--debug-skeleton` (error de uso) |
| `--ignore-audio` | Declara que no se procesa audio; el pipeline solo abre el stream de video |

**Garantía**: este comando no escribe en `dataset_out/`; el video con esqueleto es solo de
inspección.

---

## Configuración `config/dataset.json`

```json
{
  "dataset": {
    "root": "../dataset",
    "output_root": "../dataset_out",
    "manifest_glob": "lsec_lexical_level_1.0.0/lexical_level/manifests/lexical_level_manifest.csv",
    "fruits_root": "LSecFruits_subset/raw",
    "video_extensions": [".mp4", ".MP4"],
    "resume": true
  },
  "sampling": {
    "target_frames": 15,
    "strategies": ["uniform", "motion", "quality", "histogram"],
    "min_gap_frames": 2,
    "analysis_target_fps": 15,
    "histogram_bins": 32
  },
  "crop": {
    "mode": "center",
    "aspect": "1:1",
    "output_size": [640, 640],
    "letterbox": true
  },
  "landmarks": {
    "enabled": true,
    "model": "holistic",
    "analysis_size": [256, 256],
    "smoothing": 0.5,
    "model_path": "models/holistic_landmarker.task",
    "auto_download": true
  },
  "filters": [
    { "name": "gaussian", "enabled": true, "target": "background", "sigma": 10.0, "backend": "opencv" },
    { "name": "saturation", "enabled": true, "factor": 1.25 },
    { "name": "grayscale", "enabled": true, "clip_limit": 2.0 },
    { "name": "focus", "enabled": true, "amount": 0.6 }
  ],
  "face": { "enabled": true },
  "debug": { "save_skeleton_video": false }
}
```

**Validaciones**:
- `10 <= target_frames <= 15`; `min_gap_frames >= 0`.
- `strategies` no vacío y sin repetidos.
- `crop.output_size` positivos.
- `landmarks.model == "holistic"` (requisito de manos/rostro).
- `filters[].name` debe existir en el registro (`validate-config` lo verifica).
- El orden de `filters` debe ser `gaussian → saturation → grayscale → focus`; la detección se
  ejecuta después de esa cadena sobre el mismo frame que se exporta.

---

## Errores esperados

| Situación | Mensaje | Código |
|---|---|---|
| Falta `config/dataset.json` | `No existe el archivo de configuración` | 2 |
| Sin manifiesto léxico | `No se encontró el manifiesto léxico en <root>` | 1 |
| Video declarado ausente | Se registra en `missing`, el lote continúa | 0 |
| Video corrupto | `status=failed` con motivo; el lote continúa | 0 |
| MediaPipe no instalado | `MediaPipe no está instalado...` | 1 |
