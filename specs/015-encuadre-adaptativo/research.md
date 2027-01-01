# Investigación Técnica: Encuadre Anatómico Adaptativo y Análisis en 480×480

**Feature**: `015-encuadre-adaptativo`  
**Fecha**: 2026-12-31  
**Spec**: [spec.md](file:///c:/Users/marpa/Documents/App_MIC_LSEC_con_SDD/specs/015-encuadre-adaptativo/spec.md)

## Decisiones de Diseño (Fase 0)

### 1. Criterio anatómico de activación y estimación del tren superior (`geometry.py`)

- **Decision**: Reemplazar la validación rígida de `_puntos_fiables` (que exigía los 33 puntos de `pose` incluyendo piernas/pies y ambas manos simultáneamente) por un extractor de referencias anatómicas del tren superior basado en los nombres de MediaPipe Pose (`left_shoulder`, `right_shoulder`, `nose`/ojos/orejas, `left_hip`, `right_hip`, `left_elbow`, `right_elbow`, `left_wrist`, `right_wrist`) más puntos opcionales de `left_hand` y `right_hand`. El requisito mínimo de activación es que **ambos hombros** sean visibles con confianza suficiente (`visibility >= confianza_minima`, dentro de `[0, 1]`, `not out_of_frame`).
- **Rationale**: En la auditoría de los 910 videos de `dataset_out/`, la exigencia previa produjo `0/910` activaciones de `adaptive_signer` porque todos los videos son de medio cuerpo y muchos son señas unimanuales. El ancho de hombros (`ancho_hombros = hypot(sx_r - sx_l, sy_r - sy_l)`) provee una escala antropométrica robusta disponible en ~100 % de los cuadros con persona (`pose: 100.0 %` en auditoría):
  - **Límite superior (`y_top`)**: posición vertical mínima de los puntos visibles de cabeza (`nose`, ojos, orejas) menos un margen craneal proporcional (`~0.65 * ancho_hombros`), o `y_hombros - 1.15 * ancho_hombros` si faltan puntos de cabeza.
  - **Límite inferior (`y_bottom`)**: posición vertical máxima de `left_hip` / `right_hip` visibles más un margen inferior suave (`~0.15 * ancho_hombros`), o estimación proporcional desde la línea media de hombros (`y_hombros + 1.55 * ancho_hombros`) cuando las caderas están fuera de cuadro o con baja confianza.
  - **Amplitud horizontal (`half_width`)**: máximo entre el alcance horizontal real de las muñecas/manos visibles respecto al centro de hombros (con margen de seguridad `adaptive_margin`) y un piso antropométrico de brazo extendido (`~1.45 * ancho_hombros`) para no recortar señas unimanuales o movimientos rápidos cuando una muñeca esté ocluida.
  - **Lado cuadrado (`lado`)**: `max(y_bottom - y_top, 2.0 * half_width)`.
- **Alternatives considered**:
  - *Exigir cabeza + ambos hombros obligatoriamente*: descartada porque bloquea activación ante inclinaciones u oclusiones parciales de rostro.
  - *Recorte central fijo `1:1`*: descartada en la evaluación previa (`concept.md`, Opción B) por riesgo de recortar manos en signantes descentrados o señas amplias.

---

### 2. Geometría de desplazamiento, relleno simétrico en un solo eje y tope de 30 px en verticales (`geometry.py`)

- **Decision**: Expresar toda transformación válida como un rectángulo de recorte `crop = (x, y, w, h)` contenido en `[0, W] × [0, H]` pasado a `transform_from_crop(..., letterbox=True)`, con las siguientes reglas previas según orientación:
  1. **Desplazamiento primero (ambas orientaciones)**: Si la ventana cuadrada `[x0, x0 + lado] × [y0, y0 + lado]` sobresale de `[0, W]` o `[0, H]` pero `lado <= W` (o `lado <= H`), desplazarla dentro de los límites del eje correspondiente antes de recurrir a relleno negro.
  2. **Videos horizontales (`W >= H`, p. ej. `16:9`)**:
     - Si `lado <= H`: `crop = (x, y, lado, lado)` → `pad = (0, 0)`.
     - Si `H < lado <= W`: desplazar verticalmente para abarcar todo el alto (`y = 0, h = H`) y centrar horizontalmente (`w = lado`, desplazado dentro de `[0, W]`). `transform_from_crop` aplica relleno vertical simétrico (`pad_x = 0, pad_y > 0`) sin tope de 30 px, preservando cabeza y manos extendidas.
     - Si `lado > W` (y por tanto `lado > H`, excede ambos ejes): por FR-006, omitir márgenes que provocan el exceso y tomar el mayor lado disponible (`crop = (0, 0, W, H)`), generando relleno simétrico únicamente vertical (`pad_x = 0, pad_y > 0`).
  3. **Videos verticales (`H > W`, p. ej. `9:16`)**:
     - Si `lado <= W`: `crop = (x, y, lado, lado)` → `pad = (0, 0)`.
     - Si `W < lado <= H`: desplazar verticalmente dentro de `[0, H - lado]`, fijando `crop = (0, y, W, lado)`. `transform_from_crop` aplica relleno horizontal simétrico exclusivamente (`pad_y = 0, pad_x > 0`), recortando espacio vertical sobrante y garantizando relleno ≤ 43.8 %.
     - Si `lado > H` (requiere ampliación vertical y horizontal simultánea porque `lado > H > W`): descartar la ampliación vertical y trabajar únicamente en horizontal ocupando toda la altura disponible `H` como lado del cuadrado (`crop = (0, 0, W, H)`), produciendo relleno horizontal simétrico en una sola dimensión (`pad = [pad_x, 0]`, igual al estándar `43.8 %`, nunca relleno en 4 lados).
- **Rationale**: Al mapear siempre mediante `transform_from_crop` con `crop_rect` acotado a `[0, W] × [0, H]` y `letterbox=True`, el invariante matemático `pad_x == 0 or pad_y == 0` se garantiza en el 100 % de los casos, se preserva compatibilidad total con `framing.schema.json` (`pad: [pad_x, pad_y]`, `crop_rect` dentro de la imagen) y nunca se degrada un plano cerrado `9:16` por encima del 43.8 %.
- **Alternatives considered**:
  - *Agregar relleno negro asimétrico antes de redimensionar*: descartada porque rompe `framing.schema.json` (`pad` de 2 enteros simétricos) y produjo 56.3 % de relleno en los 4 lados durante la prueba exploratoria sobre `short1.mp4`.

---

### 3. Inicialización y suavizado temporal (EMA) desde el cuadro 0 (`conditioning.py`, `analyzer.py`)

- **Decision**:
  1. En `AcondicionadorGeometria` (`conditioning.py`), introducir un estado explícito `_ema_inicializado: bool = False`.
     - Cuando `_ema_inicializado` es `False` y llegan referencias válidas del tren superior (en el cuadro 0 o en el primer cuadro `k > 0` con detección): inicializar `_crop_center` y `_crop_side` **directamente** con la ventana anatómica calculada (sin mezclar con el cuadro completo ni con `min(visible_size)`), marcar `_ema_inicializado = True` y aplicar `adaptive_signer`.
     - En cuadros posteriores con referencias válidas: aplicar suavizado exponencial progresivo (`alpha = crop_config.adaptive_smoothing`, por defecto `0.25`) sobre `(cx, cy, lado)` y verificar que la ventana suavizada siga conteniendo cabeza y manos visibles; si un movimiento rápido excede la ventana suavizada, expandir/ajustar a la ventana objetivo del cuadro para no recortar manos.
     - Si un cuadro intermedio carece de referencias confiables del tren superior (`ambos hombros` no detectados) y `_ema_inicializado` es `True`: **mantener el último encuadre suavizado válido** (`mode = "adaptive_signer"`, `source_landmarks_frame = último frame válido`), sin reiniciar a `full_frame_fallback` (FR-008).
     - Si `_ema_inicializado` es `False` y no hay referencias confiables: permanecer en `full_frame_fallback` (FR-008).
  2. En `VideoAnalyzer._analyze_once` (`analyzer.py`), para habilitar la detección desde el **cuadro 0** (o mientras `not conditioner.ema_inicializado`):
     - Antes de llamar a `conditioner.apply(frame, index, timestamp_ms)`, si `conditioner.adaptativo` y `not conditioner.ema_inicializado` y `landmarker is not None`: generar una vista semilla orientada en cuadro completo (`conditioner.encuadrar_semilla(frame)` redimensionada a `analysis_size`), ejecutar `_detect_with_retry(landmarker, seed_frame, timestamp_ms)` (sin pasar por `LandmarkSmoother`) y registrar esos landmarks semilla con `conditioner.set_landmarks(seed_landmarks, frame_index=index, referencia_transform=full_frame_transform)`.
     - Luego ejecutar normalmente `conditioned = conditioner.apply(frame, index, timestamp_ms)` (que ahora aplica el encuadre anatómico en el cuadro 0 y después los filtros visuales sobre el RGB encuadrado), redimensionar `conditioned` a `480×480` y ejecutar `_detect_with_retry(landmarker, analysis_frame, timestamp_ms)` + `LandmarkSmoother` para obtener los puntos clave finales ya normalizados al nuevo encuadre `640×640` (FR-009, FR-010, FR-011).
- **Rationale**:
  - Elimina por completo el salto de escala del cuadro 0 → cuadro 1 (`SC-004`).
  - `MediaPipeLandmarker.detect` ya garantiza marcas de tiempo estrictamente crecientes (`timestamp = max(round(timestamp_ms), self._last_timestamp_ms + 1)` en `mediapipe_source.py:97`), por lo que la detección semilla del cuadro 0 no produce colisión de timestamps en `RunningMode.VIDEO`.
  - La inicialización requiere una detección adicional por video. El movimiento externo al recorte puede activar otras detecciones semilla, por lo que el coste total es variable y se mide frente al objetivo de `SC-005` (`≤ 4.43 s/video`).
- **Alternatives considered**:
  - *Doble pasada completa del video (primero estimar encuadre de todo el video y luego re-procesar)*: descartada porque duplicaría el tiempo de ejecución (~2×), violando `SC-005`.
  - *Interpolar desde `full_frame_fallback` al aparecer el signante en `k > 0`*: descartada por decisión de aclaración (Session 2026-12-31 Q4), para evitar zoom artificial en clips cortos.

---

### 4. Resolución de salida (`640×640`) vs. resolución de análisis (`480×480`) y configuración (`dataset.json`, `config.py`)

- **Decision**:
  - Mantener `crop.output_size = [640, 640]` en `vision_pipeline/config/dataset.json` (y en `CropConfig`).
  - Actualizar `landmarks.analysis_size` de `[256, 256]` a `[480, 480]` en `vision_pipeline/config/dataset.json`.
  - Añadir a `CropConfig` un campo opcional con valor por defecto retrocompatible `vertical_pad_max_px: int = 30` (para hacer explícito y testeable el tope de 30 px de FR-005 sin romper configuraciones JSON existentes gracias a valor por defecto).
- **Rationale**: Preserva 100 % la compatibilidad con los modelos consumidores (`002-modelo-lstm`, `013-bistream-mobilenet-lstm`) y con `config/dataset.json` / `test_config.py`, mientras actualiza la resolución de análisis solicitada (`480×480`) cuyo benchmark previo mostró `-2.0 %` de diferencia en tiempo.
- **Alternatives considered**:
  - *Cambiar también `output_size` a `480×480`*: descartada por decisión de aclaración (Session 2026-12-31 Q5) para no alterar el contrato visual ni la línea base de comparación con el dataset previo.

---

### 5. Compatibilidad con pruebas existentes y contratos (`005-encuadre-video`, `004-filtro-mediapipe`)

- **Decision**:
  - Mantener intactos los esquemas JSON en `specs/005-encuadre-video/contracts/framing.schema.json` y `specs/004-filtro-mediapipe/contracts/metadata.schema.json`.
  - Actualizar las pruebas unitarias previas que explícitamente probaban la restricción obsoleta de exigir ambas manos (`test_geometry.py::test_ventana_adaptable_fallback_sin_manos_o_fuera_de_cuadro`, `test_dataset_conditioning.py::test_conditioner_manos_cerca_del_borde_activa_cuadro_completo_o_amplia`) para reflejar el nuevo contrato anatómico de `015-encuadre-adaptativo`, manteniendo la cobertura de regresión de rotación, proporciones, espejado, `legacy_center` y esquemas JSON.
  - Agregar pruebas específicas de `015-encuadre-adaptativo` cubriendo: `16:9` medio cuerpo y unimanual, `16:9` desplazamiento + relleno vertical en un eje, `9:16` recorte de exceso vertical, `9:16` tope de 30 px y mayor lado sin relleno en 4 lados, inicialización EMA en cuadro 0, transición en cuadro `k > 0`, retención de último encuadre válido ante fallo intermedio, normalización de keypoints a `480×480` y validación de contratos.
- **Rationale**: Cumple los principios III y IV de la constitución (pruebas antes de implementación y no regresión) y garantiza trazabilidad entre `005-encuadre-video` y `015-encuadre-adaptativo`.

### 6. Recuperación ante movimiento fuera del recorte

La vista reducida de 160×90 compara cuadros consecutivos fuera del recorte,
con dos píxeles de holgura. Si al menos 22 píxeles cambian más de 25 niveles
de gris, se repite la detección semilla sobre el cuadro completo. Esto permite
observar manos que hayan salido de la ventana. Los cambios de fondo también
pueden activar la detección y el umbral requiere validación con escenas reales.
El historial del suavizador y las referencias de máscara se reproyectan al
recorte actual para mantener coherencia espacial.
