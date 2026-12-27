# Línea base de rendimiento (005)

Capturada antes de implementar la funcionalidad con el código de `HEAD` (commit `75e55ad`) y el
script `benchmarks/benchmark_dataset.py` instrumentado para medir latencias por cuadro e
inferencia. Siete ejecuciones por clip sintético del conjunto de aceptación.

## Entorno

- Python: 3.13.17
- OpenCV: 4.14.0
- MediaPipe: 1.2.2
- Plataforma: Windows-11-10.0.26300-SP0
- CPU: Intel64 Family 6 Model 198 Stepping 2, GenuineIntel
- Configuración: `vision_pipeline/config/dataset.json` (salida 640×640, análisis 15 FPS,
  máximo 40 cuadros, filtros gaussian/saturation/grayscale/focus).
- Clips: `specs/005-encuadre-video/acceptance-set.json` (sintéticos, 15 FPS, 30 cuadros
  procesados; sin persona detectable, por lo que las 4 variantes quedan `failed` y la
  cobertura es 0. Es una medición del costo del pipeline y de la inferencia MediaPipe por
  cuadro, no de la calidad de landmarks).

## Medianas por clip (7 ejecuciones)

| Clip | Orientación | Categoría | Resolución | Duración total (s) | Análisis (ms) | Cuadro p50/p95 (ms) | Inferencia p50/p95 (ms) | FPS pipeline | FPS análisis | FPS inferencia |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| clip_16x9_nominal | landscape | nominal | 1280×720 | 3.82 | 3588.947 | 45.948/51.73 | 13.597/15.013 | 7.854 | 8.359 | 72.833 |
| clip_16x9_lower | landscape | lower | 1254×720 | 3.82 | 3579.385 | 45.613/50.639 | 13.887/15.117 | 7.854 | 8.381 | 71.721 |
| clip_16x9_upper | landscape | upper | 1304×720 | 3.831 | 3586.301 | 45.237/50.193 | 13.901/15.651 | 7.831 | 8.365 | 71.322 |
| clip_16x9_rotation | landscape | rotation | 720×1280 | 3.878 | 3611.407 | 45.769/50.691 | 13.928/15.261 | 7.737 | 8.307 | 70.932 |
| clip_9x16_nominal | portrait | nominal | 720×1280 | 3.824 | 3583.358 | 45.677/52.341 | 13.857/14.94 | 7.846 | 8.372 | 71.901 |
| clip_9x16_lower | portrait | lower | 720×1306 | 3.789 | 3546.448 | 45.607/52.07 | 13.544/15.154 | 7.917 | 8.459 | 72.26 |
| clip_9x16_upper | portrait | upper | 720×1254 | 3.804 | 3562.111 | 45.303/48.497 | 13.506/14.593 | 7.887 | 8.422 | 73.535 |
| clip_9x16_rotation | portrait | rotation | 1280×720 | 3.801 | 3560.874 | 50.59/53.009 | 10.005/12.132 | 7.894 | 8.425 | 98.454 |

## Observaciones

- `elapsed_seconds` mide la construcción completa de una muestra (análisis + 4 variantes +
  exportación de `processed.mp4`).
- La latencia por cuadro incluye acondicionamiento, filtros, scores y la llamada de
  inferencia; la latencia de inferencia mide solo `MediaPipeLandmarker.detect`.
- Los valores son medianas de 7 ejecuciones; los datos crudos están en
  `specs/005-encuadre-video/benchmark-baseline.json`.
