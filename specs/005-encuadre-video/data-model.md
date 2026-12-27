# Modelo de datos: Encuadre adaptable de video para LSEC

## Entidades

### Video de origen

Representa el archivo de una muestra que se analizará.

| Campo | Tipo | Regla |
|---|---|---|
| `path` | ruta | Archivo de video legible admitido por el inventario existente. |
| `width`, `height` | entero positivo | Dimensiones codificadas del video. |
| `fps` | número positivo | Frecuencia declarada; se usa el fallback actual si no es válida. |
| `rotation_degrees` | entero | 0, 90, 180 o 270 leído de los metadatos cuando estén disponibles. |
| `visible_width`, `visible_height` | enteros positivos | Dimensiones después de normalizar orientación; se intercambian para 90°/270°. |
| `aspect_ratio` | número positivo | `visible_width / visible_height`, calculado después de la normalización. |
| `orientation` | enum | `landscape`, `portrait` u `other`; la clasificación 16:9/9:16 acepta ±2%. |

### Transformación de encuadre por cuadro

Describe la transformación aplicada a un cuadro fuente ya orientado.

| Campo | Tipo | Regla |
|---|---|---|
| `frame_index` | entero no negativo | Índice del cuadro de origen al que se aplica la transformación. |
| `timestamp_ms` | número no negativo | Marca temporal monotónica correspondiente al índice. |
| `crop_rect` | `[x, y, width, height]` | Rectángulo dentro de las dimensiones visibles de origen; tamaño positivo y dentro del cuadro. |
| `output_size` | `[width, height]` | Dimensiones configuradas; 640×640 por defecto. |
| `scale` | número positivo | Factor uniforme; no deforma la imagen. |
| `pad` | `[x, y]` | Padding aplicado para completar el lienzo sin recortar el contenido preservado. |
| `source_landmarks_frame` | entero o nulo | Cuadro analizado cuyos landmarks determinaron el recorte; nulo para cuadro inicial/full-frame. |
| `mode` | enum | `adaptive_signer`, `full_frame_fallback` o `legacy_center`. |

Las transformaciones se ordenan por índice y son deterministas para una misma fuente, configuración
y secuencia de landmarks. Los cuadros entre actualizaciones de análisis conservan el último
transformado válido.

### Registro de encuadre de muestra

Se serializa bajo `metadata.json` en `preprocess.framing`.

| Campo | Tipo | Regla |
|---|---|---|
| `source_orientation` | enum | Orientación visible después de rotar el video. |
| `rotation_degrees` | entero | Rotación aplicada al video codificado: 0, 90, 180 o 270. |
| `source_aspect` | número | Proporción calculada después de normalizar orientación. |
| `source_size` | `[width, height]` | Dimensiones visibles normalizadas. |
| `output_size` | `[width, height]` | Tamaño común que consume MediaPipe y se exporta. |
| `method` | enum | `adaptive_signer`, `full_frame_fallback` o `legacy_center`; resume el método predominante. |
| `fallback_frames` | entero no negativo | Cuadros que usaron el cuadro completo por seguridad o falta de confianza. |
| `transforms` | lista | Trazas ordenadas de las transformaciones usadas durante el análisis. |

## Relaciones y ciclo de vida

    Video de origen
      → orientación normalizada
      → detección inicial con cuadro completo
      → landmarks del cuadro analizado
      → transformación suavizada del siguiente cuadro
      → imagen acondicionada compartida por detector y exportador
      → registro de encuadre + video/cuadros/keypoints

1. Validar archivo, dimensiones, FPS y proporción después de normalizar orientación.
2. Empezar con el cuadro completo ajustado al lienzo; si es necesario confirmar el encuadre
   inicial, ejecutar una única inferencia adicional sobre el primer cuadro ya recortado.
3. Usar pose, brazos y manos del último cuadro analizado para computar el próximo rectángulo.
4. Suavizar posición y escala. Si las manos se aproximan al margen, falta confianza o algún grupo
   requerido se pierde, ampliar el recorte o conservar el cuadro completo.
5. Aplicar la misma transformación antes de filtros y MediaPipe, y conservarla para cache,
   keyframes, `processed.mp4` y metadata.
6. Marcar la muestra `failed` si el video no puede decodificarse o no hay contenido legible; no
   exportar artefactos que parezcan una muestra válida.

## Compatibilidad

- Metadata de entrada 1.0 sigue siendo legible; nuevas muestras se escriben con metadata 1.1 y
  deben incluir `preprocess.framing`.
- `keypoints.json`, variantes de muestreo, etiquetas y estado de muestra no cambian.
- Para proporciones distintas a los objetivos se mantiene el transformado central anterior y se
  etiqueta el método `legacy_center`.
