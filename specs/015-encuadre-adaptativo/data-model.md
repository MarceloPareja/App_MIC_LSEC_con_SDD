# Modelo de Datos y Estados: Encuadre Anatómico Adaptativo

**Feature**: `015-encuadre-adaptativo`  
**Fecha**: 2026-12-31  
**Spec**: [spec.md](file:///c:/Users/marpa/Documents/App_MIC_LSEC_con_SDD/specs/015-encuadre-adaptativo/spec.md)

## Entidades Principales

### 1. `ReferenciaAnatomicaTrenSuperior` (valor interno en `geometry.py`)

Representa las coordenadas en píxeles del cuadro visible original (`visible_size = (W, H)`) extraídas de los landmarks de un cuadro para calcular el espacio sígnico.

| Campo | Tipo | Obligatorio | Regla de validación |
|-------|------|-------------|---------------------|
| `hombro_izquierdo` | `(float, float)` | Sí | Detectado en `pose` (`left_shoulder`), `0 <= x, y <= 1`, `visibility >= confianza_minima`, `not out_of_frame`. |
| `hombro_derecho` | `(float, float)` | Sí | Detectado en `pose` (`right_shoulder`), `0 <= x, y <= 1`, `visibility >= confianza_minima`, `not out_of_frame`. |
| `ancho_hombros` | `float` | Sí | `hypot(dx, dy) > 0`; define la escala antropométrica de respaldo. |
| `centro_hombros` | `(float, float)` | Sí | Punto medio entre `hombro_izquierdo` y `hombro_derecho`. |
| `y_cabeza_superior` | `float` | Sí | Derivado de puntos visibles de cabeza (`nose`, ojos, orejas) menos margen craneal; si faltan, estimado proporcionalmente desde `centro_hombros` y `ancho_hombros`. |
| `y_cadera_inferior` | `float` | Sí | Derivado de `left_hip` / `right_hip` visibles; si faltan o tienen baja confianza, estimado proporcionalmente por debajo de `centro_hombros`. |
| `alcance_horizontal` | `float` | Sí | Máximo entre la distancia horizontal observada a muñecas/manos visibles (con margen) y la extensión antropométrica base basada en `ancho_hombros`. |
| `puntos_criticos` | `list[(float, float)]` | Sí | Subconjunto visible de cabeza, hombros y manos/muñecas que no deben recortarse al aplicar suavizado EMA. |

**Regla de validez mínima (FR-002)**: Si falta `hombro_izquierdo` o `hombro_derecho`, o `ancho_hombros <= 1.0 px`, el cuadro se considera sin referencias confiables del tren superior (`None`).

---

### 2. `VentanaEncuadreAdaptativo` (estado y resultado en `geometry.py` / `conditioning.py`)

Describe la región calculada sobre el cuadro visible y la transformación resultante hacia el lienzo `640×640`.

| Campo | Tipo | Regla / Invariante |
|-------|------|--------------------|
| `crop_rect` | `(int, int, int, int)` | `(x, y, w, h)` con `0 <= x`, `0 <= y`, `w >= 1`, `h >= 1`, `x + w <= W`, `y + h <= H`. |
| `output_size` | `(int, int)` | Fijo en `(640, 640)` según configuración vigente (`FR-010`). |
| `scale` | `float` | `min(out_w / w, out_h / h) > 0`; preserva relación de aspecto sin distorsión (`FR-003`). |
| `pad` | `(int, int)` | `[pad_x, pad_y]` enteros `>= 0` con **invariante estricto `pad_x == 0 or pad_y == 0`** (`FR-004`, `FR-006`). |
| `mode` | `Literal["adaptive_signer", "full_frame_fallback", "legacy_center"]` | Conforme a `framing.schema.json`. |
| `source_landmarks_frame` | `int \| None` | Índice del cuadro de origen de las referencias usadas (puede ser `0` en la inicialización del cuadro 0, o `None` en `full_frame_fallback`). |
| `ema_inicializado` | `bool` | `False` al inicio del video; pasa a `True` en el primer cuadro (`0` o `k > 0`) con referencias confiables. |

---

### 3. `MuestraPreprocesada` (artefactos en `dataset_out/`)

Mantiene exactamente la estructura contractual vigente de `004-filtro-mediapipe` y `005-encuadre-video`:

- **Frames / video procesado (`processed.mp4` y `frames/*.png`)**: lienzo cuadrado `640×640` encuadrado (RGB original) y luego filtrado (`gaussian`, `saturation`, `grayscale`, `focus`).
- **Puntos clave (`keypoints.json`)**: coordenadas normalizadas `[0, 1]` extraídas a resolución de análisis `480×480` sobre el cuadro ya encuadrado y filtrado, alineadas 1:1 con el lienzo `640×640`.
- **Metadatos (`metadata.json`)**: incluye `preprocess.framing` validado contra `framing.schema.json` (`output_size: [640, 640]`, `method`, `fallback_frames`, `transforms[]` con `pad: [pad_x, pad_y]`).

---

## Diagrama de Estados del Encuadre Adaptativo (UML / Mermaid)

```mermaid
stateDiagram-v2
    [*] --> LegacyCenter: proporcion == "otra" o mode == "rect"
    [*] --> FullFrameFallback: proporcion in {"16:9", "9:16"} y sin refs en cuadro 0

    state "Inicialización en cuadro 0 o k > 0" as InitCheck
    [*] --> InitCheck: proporcion in {"16:9", "9:16"}
    InitCheck --> AdaptiveSigner: ambos hombros visibles (init directo EMA)
    InitCheck --> FullFrameFallback: sin referencias confiables

    FullFrameFallback --> FullFrameFallback: cuadro sin referencias confiables
    FullFrameFallback --> AdaptiveSigner: primer cuadro k > 0 con ambos hombros (init directo EMA)

    AdaptiveSigner --> AdaptiveSigner: cuadro con ambos hombros (actualizar EMA + verificar contención)
    AdaptiveSigner --> AdaptiveHold: cuadro intermedio sin referencias confiables

    AdaptiveHold --> AdaptiveHold: persiste ausencia de referencias (mantener última ventana válida)
    AdaptiveHold --> AdaptiveSigner: reaparecen ambos hombros (reanudar EMA)

    LegacyCenter --> LegacyCenter: recorte central o rect fijo
```

## Diagrama de Secuencia del Flujo por Cuadro (UML / Mermaid)

```mermaid
sequenceDiagram
    participant VA as VideoAnalyzer
    participant VC as VideoConditioner
    participant GEO as geometry.py
    participant MP as MediaPipeLandmarker (480x480)

    Note over VA,MP: Cuadro 0 (o cuadro k mientras ema_inicializado == False)
    VA->>VC: encuadrar_semilla(frame_rgb)
    VC-->>VA: frame_full_letterbox (640x640)
    VA->>MP: detect(resize 480x480, t) [semilla]
    MP-->>VA: seed_landmarks
    VA->>VC: set_landmarks(seed_landmarks, frame_index=k, ref_transform=full_frame)

    Note over VA,MP: Procesamiento principal del cuadro (todos los frames analizados)
    opt Movimiento significativo fuera del recorte anterior
        VA->>VC: encuadrar_semilla(frame)
        VA->>MP: detectar semilla de cuadro completo
        MP-->>VA: referencias actuales
        VA->>VC: set_landmarks con transformación de cuadro completo
    end
    VA->>VC: apply(frame_rgb, index, t)
    VC->>GEO: calcular_ventana_adaptable(visible_size, landmarks, ref_transform)
    GEO-->>VC: ventana anatómica (desplazada, single-axis, tope 30px en 9:16)
    VC->>VC: inicializar o suavizar EMA + aplicar crop/letterbox (640x640)
    VC->>VC: aplicar filtros visuales sobre RGB encuadrado
    VC-->>VA: conditioned_frame (640x640)

    VA->>MP: detect(resize(conditioned_frame, 480x480), t)
    MP-->>VA: landmarks_finales (normalizados al nuevo encuadre)
    VA->>VC: set_landmarks(landmarks_finales, frame_index=index)
```
