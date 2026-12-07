# Research: Filtro de video y keypoints 3D para dataset de entrenamiento

**Feature**: `004-filtro-mediapipe` | **Fecha**: 2026-12-06

Este documento resuelve las incógnitas técnicas del plan. Cada decisión incluye su justificación
y las alternativas evaluadas.

---

## D1. Motor de detección: MediaPipe Tasks Holistic (VIDEO), no la API legacy

**Decision**: Reutilizar `vision_pipeline.landmarks.MediaPipeLandmarker` con
`landmarks.model = "holistic"` y `RunningMode.VIDEO`.

**Rationale**:
- Ya está implementado, probado y configurado en `config/app_holistic.json`.
- El modo `VIDEO` usa `detect_for_video(image, timestamp)` y garantiza que cada resultado
  corresponde exactamente al frame procesado; el modo `LIVE_STREAM` es asíncrono y rompería la
  correspondencia frame↔keypoints.
- Entrega en una sola pasada pose (torso/brazos), rostro y ambas manos, que es exactamente lo que
  pide la especificación.

**Alternativas consideradas**:
- API legacy `mp.solutions.holistic`: descartada por estar en desuso y por mezclar dos ciclos de
  vida distintos (detección y render).
- Modelos separados (pose + face + hands): descartada por triplicar el coste y desalinear
  timestamps.

---

## D2. Coordenadas 3D: `(x, y, z)` normalizados + world landmarks para pose/manos

**Decision**: Exportar por keypoint `x`, `y`, `z` normalizados de MediaPipe. Además, capturar
`pose_world_landmarks`, `left_hand_world_landmarks` y `right_hand_world_landmarks` (metros,
relativos al centro de la cadera) cuando el resultado los exponga, en un bloque `world` opcional.

**Rationale**:
- La especificación exige `(x, y, z)`. MediaPipe ya devuelve `z` en las landmarks normalizadas
  (profundidad relativa), y actualmente `_convert` la descarta parcialmente al fijar `0.0` como
  valor por defecto.
- La versión instalada (MediaPipe 1.2.2) expone world landmarks para pose y manos; son la
  representación 3D métrica más útil para entrenar y no requieren una segunda pasada.
- El rostro solo dispone de landmarks normalizadas con `z`; se documenta esa limitación.

**Alternativas consideradas**:
- Solo `(x, y)` + escala: descartada, incumple el requisito 3D.
- Reconstrucción 3D propia a partir de varias cámaras: fuera de alcance y sin datos multicámara.

---

## D3. Conteo y nombres del rostro: 468 en holistic, nombres dinámicos

**Decision**: Usar 468 puntos de rostro para holistic y generar nombres `face_<i>` de forma
dinámica según la cantidad realmente devuelta. Mantener la constante 478 solo si se usa el
`FaceLandmarker` dedicado.

**Rationale**:
- MediaPipe Holistic entrega la malla facial de 468 puntos, no los 478 del FaceLandmarker con
  iris. El código actual define `FACE_LANDMARK_COUNT = 478`; los índices 468–477 nunca llegan.
- `_convert` ya usa `names[index] if index < len(names) else f"{prefix}_{index}"`, así que el
  fallback es seguro, pero conviene alinear la constante y documentarlo.

**Alternativas consideradas**:
- Forzar 478 y rellenar con `None`: descartada, contamina el JSON con puntos inexistentes.
- Usar FaceLandmarker aparte para iris: coste extra no requerido por la especificación.

---

## D4. Muestreo en dos pasadas (análisis + extracción)

**Decision**: Dos pasadas por video completo:
1. **Análisis**: decodificar cada frame, aplicar el acondicionamiento visual completo a 256×256 y
   ejecutar MediaPipe sobre ese frame filtrado; calcular scores de movimiento, histograma y calidad
   de landmarks. Se conserva en memoria un registro ligero por frame (índice, timestamp, scores y
   landmarks 3D).
2. **Extracción**: volver a decodificar y conservar solo los frames elegidos por cada variante,
   aplicar la misma cadena de filtros y escribir imágenes + keypoints; el frame filtrado es el mismo
   que se usa para la detección y para `processed.mp4`.

**Rationale**:
- Mantener todos los frames decodificados en memoria es inviable (un video 1080p de 10 s supera
  1 GB).
- Los cuatro muestreadores necesitan scores de todos los frames para rankear; la segunda pasada
  solo re-decodifica el video, no re-ejecuta MediaPipe.
- Para videos del corpus (3–6 s) el análisis cabe holgadamente en memoria.

**Alternativas consideradas**:
- Una sola pasada guardando frames comprimidos en disco temporal: más I/O y limpieza.
- Re-ejecutar MediaPipe en la segunda pasada: duplica el coste, el más caro del pipeline.

**Decisión de compromiso**: permitir `dataset.analysis_target_fps` (por defecto 15) para
submuestrear el análisis en videos largos sin cambiar la calidad de los frames elegidos.

---

## D5. Definición operativa de las cuatro estrategias

**Decision**:

| Estrategia | Score / criterio | Selección |
|---|---|---|
| `uniform` | Ninguno; se reparte la ventana temporal | `N` índices equiespaciados dentro del video (`N` = objetivo, 10–15) |
| `motion` | `mean(absdiff(gray_t, gray_{t-1}))` normalizado | Top-N por score con separación mínima (`min_gap_frames`); variable, 10–15 |
| `quality` | Cobertura de grupos + visibilidad media + presencia de manos/rostro | Top-N por score, ordenados luego por tiempo; variable, 10–15 |
| `histogram` | Histograma de luminancia (32 bins) + HSV reducido | Selección greedy max-min: se maximiza la distancia al conjunto ya elegido (`N` fijo, 10–15) |

**Rationale**:
- Las cuatro variantes deben ser deterministas y comparables; por eso los empates se resuelven por
  índice ascendente.
- `motion` captura instantes de cambio de seña; `quality` evita frames con detección pobre;
  `histogram` maximiza diversidad visual y evita redundancia.
- La separación mínima evita que `motion` devuelva 15 frames consecutivos del mismo pico.
- Las estrategias de conteo fijo (`uniform`, `histogram`) producen exactamente el objetivo
  configurado (10–15); `motion` y `quality` devuelven entre 10 y 15 si hay suficientes frames
  válidos. Si el video no permite alcanzar 10 frames válidos, el video se marca `failed` con
  `insufficient_frames` y no se genera paquete. `partial` queda reservado para detección incompleta
  de grupos, no para falta de frames.

**Alternativas consideradas**:
- Clustering k-means sobre embeddings: requiere modelo extra y no es determinista sin fijar
  semilla; se puede añadir en el futuro.
- Muestreo aleatorio: descartado por no ser reproducible.

---

## D6. Etiquetas de glosa desde manifiesto léxico y carpetas de fruits

**Decision**:
- **Léxico** (`lexical_level_manifest.csv`): clase = `label_clean`; si está vacía, la muestra queda
  `unlabeled` y `label_raw` solo se conserva para trazabilidad; `sample_id` = `vb_XXXXXX`; un video
  = una muestra; origen `full_video`.
- **Fruits** (`LSecFruits_subset/raw/<GLOSA>/*.mp4`): clase = nombre de carpeta normalizado a
  `class_slug`; `sample_id` derivado de la ruta del video; un video = una muestra; origen
  `full_video`.
- **Fuera de alcance**: `lsec_sentence_level_1.0.0` y `FrasesFrutas` no se procesan.
- **EAF/PFSX**: no se usan en este alcance; no hay segmentación ni recortes temporales.

**Rationale**:
- Los dos subconjuntos seleccionados tienen etiqueta de glosa: el léxico en el manifiesto y
  `LSecFruits_subset` en el nombre de la carpeta.
- Eliminar EAF/PFSX reduce dependencias, evita la fragilidad del parseo de anotaciones y alinea el
  alcance con videos de una sola seña.
- La etiqueta por carpeta es estable porque `LSecFruits_subset` está organizado por glosa.

**Alternativas consideradas**:
- `pympi-ling` para EAF: ya no aplica al alcance de glosa.
- Incluir el nivel de oración: se descarta porque requiere segmentos y etiquetas de frase que no
  forman parte de este dataset de glosas.

---

## D7. Inventario: dos subconjuntos de glosa y videos ausentes

**Decision**:
- Inventariar solo dos raíces: el manifiesto de `lsec_lexical_level_1.0.0` y las carpetas de
  `LSecFruits_subset`.
- Comparar rutas normalizadas entre el manifiesto léxico y disco; reportar `missing` cuando la ruta
  del manifiesto no exista.
- Recorrer `LSecFruits_subset/raw/<GLOSA>/*.mp4` y derivar la etiqueta de `<GLOSA>`.
- Reportar dos estados por video procesable: `lexical_level` y `fruits_subset`; los videos fuera de
  esas raíces se ignoran.
- Los ausentes se reportan y no detienen el lote.

**Rationale**:
- El alcance ya está limitado a videos con etiqueta de glosa; no hay que adivinar etiquetas ni
  procesar material no etiquetado.
- `LSecFruits_subset` no tiene manifiesto, pero su estructura de carpetas es una fuente de etiqueta
  estable y verificable.
- Evita duplicar un video que exista en el manifiesto léxico y en una carpeta de fruits.

**Alternativas consideradas**:
- Escanear todo `dataset/`: incluiría oración y frases, fuera de alcance.
- Mantener el modo `_unlisted`: añade complejidad y ya no aporta al dataset de glosas.

---

## D8. Acondicionamiento visual: filtros existentes + tres nuevos

**Decision**: Cadena de filtros configurable y ordenada en `config/dataset.json`:
1. `gaussian` (existente) con `target: "background"` para resaltar a la persona.
2. `saturation` (nuevo): realce cromático (`cv2.convertScaleAbs` sobre el canal S o escala de
   saturación configurable), aplicado antes de la escala de grises.
3. `grayscale` (nuevo): `cv2.cvtColor` + CLAHE para contraste.
4. `focus` (nuevo): unsharp mask suave (`frame + amount * (frame - blur)`).

La detección de landmarks se ejecuta **después** de esta cadena, sobre el frame filtrado. La misma
imagen filtrada se exporta como frame clave y se usa para construir `processed.mp4`, de modo que
detección, imágenes y video comparten el mismo acondicionamiento.

**Rationale**:
- Los filtros buscan aclarar y realzar la imagen para facilitar la detección de torso, manos y
  rostro; por eso MediaPipe debe recibir el frame ya acondicionado.
- Reutiliza la arquitectura de filtros registrados (`@register_filter`).
- Saturación, CLAHE y unsharp son deterministas y baratos en CPU.
- El video procesado con efectos reutiliza la misma cadena, de modo que imágenes y video son
  consistentes con lo que vio el detector.

**Alternativas consideradas**:
- Detectar sobre el frame sin filtros: descartado; la detección no se beneficiaría del realce y
  dejaría de ser consistente con los frames y el video exportados.
- Aplicar los filtros solo a la exportación: descartado por la misma razón.
- Un solo filtro monolítico `preprocess`: menos reutilizable y más difícil de testear.
- Omitir saturación: descartado por RQF1.

---

## D9. Formato de salida y empaquetado

**Decision**:

```
dataset_out/
├── <subset>/<clase_slug>/<sample_id>/
│   ├── processed.mp4                 # video con efectos, una vez por muestra
│   ├── uniform/
│   │   ├── frames/frm_000007.jpg
│   │   ├── keypoints.json
│   │   └── metadata.json
│   ├── motion/    ...                # mismas tres salidas
│   ├── quality/   ...
│   └── histogram/ ...
├── index.csv
└── summary.json
```

- `keypoints.json`: `schema_version`, `sample_id`, `frames[]` con `frame_index`, `timestamp_ms`,
  `image`, `groups{pose,face,left_hand,right_hand}[{id,name,x,y,z,visibility,presence,world?}]`.
- `metadata.json`: etiqueta, subset, origen `full_video`, duración, variante, parámetros de
  muestreo, transformación geométrica, hashes, ruta del video procesado y estado.
- `processed.mp4`: video con efectos aplicados (gaussiano, saturación, gris/contraste y enfoque),
  independiente de la variante; las cuatro variantes comparten el mismo archivo.
- `index.csv`: una fila por muestra-variante con rutas, clase, conteo de frames, ruta del video y
  estado.

**Rationale**:
- Carpetas separadas por variante cumplen FR-023 y permiten comparar.
- El video con efectos cumple RQF1 y se guarda una sola vez por muestra para no cuadruplicar el
  almacenamiento (FR-037).
- JSON autocontenido y versionado cumple FR-010/011 y es consumible por el entrenamiento.
- `index.csv` permite auditar el corpus sin recorrer carpetas.

**Alternativas consideradas**:
- Un único JSONL gigante: difícil de consumir por muestra y de reanudar.
- Base de datos: sobredimensionado para esta fase.

---

## D10. Reanudación y tolerancia a fallos

**Decision**: Cada muestra-variante se escribe de forma atómica (directorio temporal + rename) y
se registra en `index.csv`. El video procesado con efectos se escribe una vez por muestra antes de
las variantes, también de forma atómica. Al reiniciar, se omiten las combinaciones ya completadas
salvo `--force`. Un video fallido se registra con `status = "failed"` y motivo, y el lote continúa.

**Rationale**:
- 1 218 videos × 4 variantes es una ejecución larga; perder todo por un archivo corrupto es
  inaceptable.
- Cumple FR-013/FR-032 (no entregar paquetes parciales y reportar fallos).

**Alternativas consideradas**:
- Sin reanudación: repetir horas de cómputo.
- Fallar todo el lote: contradice el requisito de reporte por video.

---

## D11. Video procesado y modo de inspección con esqueleto

**Decision**:
- El **video procesado con efectos** es un artefacto del dataset: se guarda una vez por muestra
  (`processed.mp4`) y lo comparten las cuatro variantes.
- El **video de inspección con esqueleto** se genera solo con
  `vision-pipeline run --debug-skeleton --source <video> --output-dir <dir>`, que fuerza
  `write_video = true` y un esqueleto holistic (`config/skeleton/holistic_lsec.json`) con torso,
  brazos, manos y un subconjunto de rostro. Este modo no escribe en `dataset_out/`.

**Rationale**:
- El `VideoPipeline` existente ya renderiza el esqueleto y escribe video; solo falta exponer una
  bandera explícita y un esqueleto completo.
- RQF1 exige el video con efectos como postcondición, pero no exige el esqueleto dibujado en el
  dataset; separar ambos artefactos cumple FR-033/037 y FR-034/035 sin mezclar depuración con
  entrenamiento.
- Guardar el video una sola vez evita cuadruplicarlo entre variantes.

**Alternativas consideradas**:
- Generar el video con esqueleto en cada variante: multiplica almacenamiento y no aporta valor de
  entrenamiento.
- Omitir el video procesado: incumple RQF1.

---

## D12. Audio fuera del pipeline

**Decision**: El pipeline abre y procesa únicamente la pista de video. `--ignore-audio` se expone
como declaración explícita en CLI, pero no se lee ni se decodifica audio en ninguna etapa.

**Rationale**:
- La funcionalidad depende solo de imágenes; el audio no aporta información al muestreo ni a los
  landmarks.
- No abrir la pista de audio evita dependencias de códecs, reduce I/O y elimina una fuente de
  fallos innecesaria.
- El flag deja explícito el contrato para operadores y scripts, sin alterar el resultado.

**Alternativas consideradas**:
- Procesar audio para metadatos: descartado por no aportar al dataset.
- Requerir un flag obligatorio: descartado; el comportamiento seguro es el predeterminado.

---

## Incógnitas residuales

Ninguna bloqueante. Quedan como configurables, no como ambigüedades:
- `dataset.face.enabled` para omitir el rostro si se decide reducir sensibilidad.
- `dataset.analysis_target_fps` para videos largos.
