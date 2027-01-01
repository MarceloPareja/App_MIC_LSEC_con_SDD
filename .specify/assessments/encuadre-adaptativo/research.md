# Investigación de Idea: Encuadre anatómico adaptativo y análisis en 480×480

- **Slug**: encuadre-adaptativo
- **Created**: 2026-12-31
- **Evidence confidence (overall)**: high

## Users & Demand

- El 100 % de las muestras procesadas en `dataset_out` (**910 de 910 videos únicos**) terminó usando `full_frame_fallback` en lugar de `adaptive_signer`, dejando **43.8 % de área en franjas negras** en todos los videos `16:9` (`1920×1080` → `640×640` con `pad = [0, 140]`) — [source: auditoría de los 910 `metadata.json` en `dataset_out/`] (confidence: high, cited).
- Los modelos consumidores de imágenes (`002-modelo-lstm` a `128×128` en `002-modelo-lstm/src/modelo_lstm/preprocessing.py` y `013-bistream-mobilenet-lstm`) redimensionan directamente el frame `640×640` completo sin recortar las franjas negras, por lo que casi la mitad de la resolución espacial útil de entrada a la CNN se desperdicia en relleno negro — [source: `002-modelo-lstm/src/modelo_lstm/preprocessing.py`, `vision_pipeline/config/dataset.json`] (confidence: high, cited).
- Se asume que incrementar la resolución efectiva de manos y rostro en la entrada visual mejorará la precisión de clasificación de los modelos bi-stream y CNN-LSTM — [source: ASSUMPTION] (confidence: medium, assumption).

## Prior Art

- **`specs/005-encuadre-video` (`adaptive_signer`)**: Ya existe una implementación previa de encuadre adaptable para `16:9` y `9:16` en `vision_pipeline/src/vision_pipeline/dataset/conditioning.py` y `vision_pipeline/src/vision_pipeline/geometry.py`. Sin embargo, `_puntos_fiables` (`geometry.py:254-287`) exige que **todos** los 33 puntos de `pose` (incluyendo piernas/pies) y **ambas manos** estén simultáneamente dentro de `[0, 1]` con `visibility >= 0.5` y `presence >= 0.5`, además de prohibir cualquier ventana que toque o exceda los bordes (`geometry.py:361-377`). En planos de medio cuerpo y señas unimanuales, esta condición falla sistemáticamente (`0/910` activaciones reales) — [source: `specs/005-encuadre-video/spec.md`, `vision_pipeline/src/vision_pipeline/geometry.py`, auditoría de `dataset_out/`] (confidence: high, cited).
- **Contratos de `005-encuadre-video`**: `specs/005-encuadre-video/contracts/framing.schema.json` define `additionalProperties: false`, `crop_rect` con 4 enteros `>= 0`, `pad` con **exactamente 2 enteros `>= 0`** (`[pad_x, pad_y]`, simétrico) y `mode` en `["adaptive_signer", "full_frame_fallback", "legacy_center"]`. Los tests de contratos del repositorio validan contra estos archivos — [source: `specs/005-encuadre-video/contracts/framing.schema.json`, `AGENTS.md`] (confidence: high, cited).
- **Prueba exploratoria de encuadre anatómico (cabeza–cadera + hombros–muñecas)**: En pruebas locales previas sobre 2 videos `16:9` (`vamos/vb_001128.mp4`, `BADEA/Badea1.mp4`) y 2 videos móviles `9:16` (`test_videos/short1.mp4`, `short2.mp4`), el encuadre basado en `pose` redujo el relleno negro en `16:9` de **43.8 % a 24.2 %** (`vamos`) y **11.3 %** (`BADEA`), y en `short2.mp4` (`9:16`) de **43.8 % a 42.1 %** recortando el exceso superior. En `short1.mp4` (`9:16`, plano muy cerrado) sin tope de lado máximo, la caja excedió `1280 px` y empeoró el padding a **56.3 %** en los 4 lados — [source: pruebas empíricas sobre `dataset/` y `test_videos/`] (confidence: high, cited).

## Market & Context

- **Alternativa actual (no hacer nada):** Mantener `full_frame_fallback` en `640×640` con 43.8 % de bandas negras. Esto preserva estabilidad temporal perfecta y compatibilidad inmediata con `dataset_out`, pero obliga a los modelos visuales (`002-modelo-lstm`, `013-bistream-mobilenet-lstm`) a entrenar con manos de ~15–25 px y con bordes negros de alto contraste ligados al formato de grabación (`16:9` vs `9:16`) — [source: `dataset_out/`, `vision_pipeline/config/dataset.json`] (confidence: high, cited).
- **Contexto móvil (`9:16`):** El 100 % de los 910 videos actuales en `dataset/` son `1920×1080` (`16:9`), mientras que las grabaciones reales de teléfono en `test_videos/` (`short1.mp4`, `short2.mp4`) son `720×1280` (`9:16`). Sin un encuadre consistente entre `16:9` y `9:16`, existe brecha de dominio visual entre entrenamiento (bandas horizontales) e inferencia móvil (bandas verticales) — [source: inspección de `dataset/` y `test_videos/`] (confidence: high, cited).

## Data & Constraints

- **Volumen y tiempos actuales de `dataset_out` (`256×256`):**
  - 910 videos únicos (`1920×1080`), 805 con `status: "partial"` (88.5 %) y 105 con `status: "ok"` (11.5 %).
  - Cobertura media de detección por grupo: `pose: 100.0 %`, `face: 99.0 %`, `left_hand: 70.2 %` (224 videos < 50 %), `right_hand: 81.7 %` (75 videos < 50 %).
  - Tiempo por video: mediana **3.85 s**, media **3.99 s**; tiempo acumulado para los 910 videos: **60.55 minutos** — [source: auditoría de los 910 `metadata.json` en `dataset_out/`] (confidence: high, cited).
- **Benchmark empírico `256×256` vs `480×480` (6 videos: 4 `lexical_level`, 1 `LSecFruits_subset`, 1 móvil `short1`, manteniendo filtros antes de MediaPipe):**
  - Tiempo medio: **2559.8 ms** (`256×256`) vs **2509.7 ms** (`480×480`), diferencia de **-2.0 %** (sin penalización práctica; cumple el umbral `SC-006 <= +15 %` de `specs/005-encuadre-video/spec.md`).
  - Cobertura media de manos: `left_hand` **20.8 % → 18.6 %** (`mobile_short1` bajó de 75 % a 65 %); `right_hand` **31.2 % → 31.5 %** (cambio neutro).
  - En `vamos/vb_001128.mp4` (seña unimanual con mano de perfil y *motion blur*), ni `480×480`, ni `640×640`, ni `1920×1080` RGB nativo ni `HandLandmarker` dedicado superaron **3.3 %–6.7 %** de detección de mano — [source: benchmarks locales sobre `dataset/` y `test_videos/short1.mp4`] (confidence: high, cited).
- **Flujo actual de filtros vs MediaPipe:** `vision_pipeline/src/vision_pipeline/dataset/analyzer.py:221-246` ejecuta `conditioner.apply(...)` (encuadre + blur gaussiano + saturación + escala de grises CLAHE + enfoque) antes de pasar el frame a MediaPipe — [source: `vision_pipeline/src/vision_pipeline/dataset/analyzer.py`] (confidence: high, cited).

## Evidence Against the Idea

- **Subir `analysis_size` a `480×480` no mostró ganancia en detección de manos en la muestra medida:** Con el flujo post-filtros actual, `left_hand` pasó de `20.8 %` a `18.6 %` y `right_hand` de `31.2 %` a `31.5 %` en 6 videos representativos. El cambio no empeora el tiempo, pero tampoco demuestra por sí solo resolver la baja cobertura de manos (`88.5 %` de muestras en estado `partial`) — [source: benchmark local `256×256` vs `480×480`] (confidence: high, cited).
- **Riesgo de inestabilidad temporal (*zoom* progresivo) con encuadre dinámico EMA desde el frame 2:** En el esquema dinámico actual, el frame 0 siempre usa `full_frame_fallback` (43.8 % padding) y los frames siguientes convergen gradualmente con `EMA (alpha = 0.25)`. En clips cortos de 10–15 keyframes, esto hace que los primeros keyframes tengan una escala diferente a los intermedios, introduciendo movimiento aparente de cámara para las capas LSTM — [source: `vision_pipeline/src/vision_pipeline/dataset/conditioning.py:142-194`] (confidence: high, cited).
- **Tensión con el contrato `framing.schema.json`:** `framing.schema.json` exige `pad` de 2 enteros simétricos (`[pad_x, pad_y]`) y `additionalProperties: false`. Si el *letterboxing* adaptativo en una sola dimensión requiere padding asimétrico (p. ej., más relleno abajo que arriba en `16:9`), rompería el esquema o exigiría versionarlo y actualizar pruebas de contrato — [source: `specs/005-encuadre-video/contracts/framing.schema.json`] (confidence: high, cited).
- **Costo operativo de regeneración y reentrenamiento:** Regenerar los 910 videos de `dataset_out` toma ~1 hora de CPU y obliga a reentrenar `002-modelo-lstm` y cualquier experimento de `013-bistream-mobilenet-lstm` para mantener comparabilidad, sin contar todavía con una medición directa de cuánto mejora el F1/accuracy del clasificador — [source: auditoría de `dataset_out/`, ASSUMPTION sobre impacto en F1] (confidence: high en costo, medium en impacto de modelo).

## Clarificaciones

- **Distribución del límite de 30 px y compatibilidad contractual:** El límite de 30 px del video original se distribuye de forma simétrica (**15 px arriba y 15 px abajo**) para mantener centrado al signante, lo cual preserva compatibilidad directa con el campo `pad: [pad_x, pad_y]` simétrico de `specs/005-encuadre-video/contracts/framing.schema.json`.
- **Mitigación del cambio de escala inicial:** El salto de escala entre el frame 0 y los frames siguientes se mitigará inicializando y aplicando el encuadre con EMA desde el primer frame (frame 0).

## Gaps & Open Questions

- [NEEDS CLARIFICATION: ¿Cuál es la mejora real en métricas de clasificación (macro-F1 / accuracy) al entrenar un modelo sobre una muestra recortada vs `full_frame_fallback`?]

## Sources

- Repositorio local: `vision_pipeline/src/vision_pipeline/dataset/conditioning.py`, `vision_pipeline/src/vision_pipeline/dataset/analyzer.py`, `vision_pipeline/src/vision_pipeline/geometry.py`, `vision_pipeline/config/dataset.json`
- Repositorio local: `specs/005-encuadre-video/spec.md`, `specs/005-encuadre-video/contracts/framing.schema.json`
- Repositorio local: `002-modelo-lstm/src/modelo_lstm/preprocessing.py`
- Datos locales: auditoría de 910 archivos `metadata.json` en `dataset_out/` y benchmarks empíricos sobre videos de `dataset/` y `test_videos/` (`short1.mp4`, `short2.mp4`)
