# Contrato de Compatibilidad: Encuadre Anatómico Adaptativo y Análisis en 480×480

**Feature**: `015-encuadre-adaptativo`  
**Fecha**: 2026-12-31  
**Spec**: [spec.md](file:///c:/Users/marpa/Documents/App_MIC_LSEC_con_SDD/specs/015-encuadre-adaptativo/spec.md)

## 1. Contratos Externos Preservados (Sin Cambios de Esquema)

Esta funcionalidad **no crea ni modifica versiones** de los esquemas JSON existentes; su cumplimiento estricto es requisito contractual (`FR-012`, `SC-006`):

1. **Esquema de encuadre**: `specs/005-encuadre-video/contracts/framing.schema.json`
   - `additionalProperties: false` en el objeto raíz y en cada elemento de `transforms[]`.
   - `output_size`: `[640, 640]`.
   - `method`: enum `["adaptive_signer", "full_frame_fallback", "legacy_center"]`.
   - `transforms[].crop_rect`: `[x, y, w, h]` con `x >= 0`, `y >= 0`, `w >= 1`, `h >= 1`, `x + w <= source_w`, `y + h <= source_h`.
   - `transforms[].pad`: `[pad_x, pad_y]` (exactamente 2 enteros `>= 0`).
   - **Invariante adicional de `015-encuadre-adaptativo` (FR-004, FR-006)**: en cada transformación, `pad_x == 0` o `pad_y == 0` (nunca relleno negro simultáneo en ambos ejes).
2. **Esquema de metadatos de muestra**: `specs/004-filtro-mediapipe/contracts/metadata.schema.json`
   - Validación íntegra de cada `metadata.json` generado en `dataset_out/`.
3. **Consumidores de muestras (`002-modelo-lstm`, `013-bistream-mobilenet-lstm`, `vision_pipeline.clasificacion`)**:
   - Consumen imágenes `640×640` y `keypoints.json` con coordenadas normalizadas en `[0, 1]` respecto al lienzo final sin requerir modificaciones de código.

## 2. Contrato de Configuración (`vision_pipeline/config/dataset.json` y `CropConfig`)

Cambios compatibles hacia atrás en la configuración de `vision_pipeline`:

| Parámetro | Valor anterior | Valor nuevo | Compatibilidad |
|-----------|----------------|-------------|----------------|
| `crop.output_size` | `[640, 640]` | `[640, 640]` | Sin cambio (FR-010). |
| `crop.adaptive_margin` | `0.15` | `0.15` | Sin cambio. |
| `crop.adaptive_smoothing` | `0.25` | `0.25` | Sin cambio. |
| `crop.vertical_pad_max_px` | *(nuevo, opcional)* | `30` | Opcional con valor por defecto `30` en `CropConfig` (`>= 0`); no rompe JSONs previos. |
| `landmarks.analysis_size` | `[256, 256]` | `[480, 480]` | Actualizado en `config/dataset.json` (FR-010). |

## 3. Contrato de Interfaz Interna (`geometry.py` y `conditioning.py`)

- `calcular_ventana_adaptable(source_size, landmarks, transform, *, tamano_salida=(640, 640), margen=0.15, confianza_minima=0.5, max_relleno_vertical_px=30) -> tuple[int, int, int, int] | None`
  - Devuelve `crop_rect` válido dentro de `[0, W] × [0, H]` o `None` si no hay ambos hombros visibles con confianza suficiente.
  - Cuando el lado cuadrado excede un eje, el rectángulo devuelto refleja el eje completo acotado (`w == W` o `h == H`) de modo que `transform_from_crop` aplique relleno simétrico en un solo eje.
- `AcondicionadorGeometria.set_landmarks(landmarks, *, frame_index=None, referencia_transform=None)`
  - Permite inyectar landmarks semilla del cuadro 0 (o cuadro `k > 0`) asociados explícitamente a `full_frame_transform` antes del primer encuadre adaptativo.
- `AcondicionadorGeometria.ema_inicializado -> bool`
  - Expone si el encuadre adaptativo ya fue inicializado con al menos una detección válida.
