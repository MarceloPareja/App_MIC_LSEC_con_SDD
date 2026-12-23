# Resultados de rendimiento (005)

Comparación pareada de 7 ejecuciones por clip del conjunto de aceptación entre la línea base
(`benchmark-baseline.json`, código `HEAD` 75e55ad) y la implementación nueva, en el mismo
equipo y configuración. Datos crudos en `benchmark-results.json`.

## Entorno

- Python: 3.13.17
- OpenCV: 4.14.0
- MediaPipe: 1.2.2
- Plataforma: Windows-11-10.0.26300-SP0
- CPU: Intel64 Family 6 Model 198 Stepping 2, GenuineIntel
- Configuración: `vision_pipeline/config/dataset.json` (salida 640×640, análisis 15 FPS,
  `adaptive_margin = 0.15`, `adaptive_smoothing = 0.25`, máximo 40 cuadros).
- Clips sintéticos de `acceptance-set.json` (15 FPS, 30 cuadros procesados, sin persona
  detectable: 4 variantes `failed` por clip en ambos flujos).

## Duración total y criterio SC-006

| Clip | Orientación | Base mediana (s) | Nueva mediana (s) | Δ (%) | ¿≤ +15 %? |
|---|---|---:|---:|---:|---|
| clip_16x9_nominal | landscape | 3.82 | 3.738 | -2.15 % | sí |
| clip_16x9_lower | landscape | 3.82 | 3.774 | -1.20 % | sí |
| clip_16x9_upper | landscape | 3.831 | 3.766 | -1.70 % | sí |
| clip_16x9_rotation | landscape | 3.878 | 3.696 | -4.69 % | sí |
| clip_9x16_nominal | portrait | 3.824 | 3.688 | -3.56 % | sí |
| clip_9x16_lower | portrait | 3.789 | 3.757 | -0.84 % | sí |
| clip_9x16_upper | portrait | 3.804 | 3.731 | -1.92 % | sí |
| clip_9x16_rotation | portrait | 3.801 | 3.694 | -2.82 % | sí |

### Mediana agregada por orientación

| Orientación | Base mediana (s) | Nueva mediana (s) | Δ (%) | ¿≤ +15 %? |
|---|---:|---:|---:|---|
| landscape | 3.825 | 3.752 | -1.92 % | sí |
| portrait | 3.803 | 3.712 | -2.37 % | sí |
| **Agregado** | **3.82** | **3.734** | **-2.24 %** | **sí** |

## Latencia, inferencia y FPS (medianas de 7 ejecuciones)

| Clip | Flujo | Análisis (ms) | Cuadro p50/p95 (ms) | Inferencia p50/p95 (ms) | FPS pipeline | FPS análisis | FPS inferencia |
|---|---|---:|---:|---:|---:|---:|---:|
| clip_16x9_nominal | Base | 3588.947 | 45.948/51.73 | 13.597/15.013 | 7.854 | 8.359 | 72.833 |
| clip_16x9_nominal | Nueva | 3505.517 | 50.051/55.675 | 9.482/14.877 | 8.026 | 8.558 | 93.729 |
| clip_16x9_lower | Base | 3579.385 | 45.613/50.639 | 13.887/15.117 | 7.854 | 8.381 | 71.721 |
| clip_16x9_lower | Nueva | 3543.981 | 45.423/50.388 | 13.629/14.986 | 7.95 | 8.465 | 72.469 |
| clip_16x9_upper | Base | 3586.301 | 45.237/50.193 | 13.901/15.651 | 7.831 | 8.365 | 71.322 |
| clip_16x9_upper | Nueva | 3527.127 | 46.155/52.668 | 13.315/14.802 | 7.966 | 8.506 | 80.283 |
| clip_16x9_rotation | Base | 3611.407 | 45.769/50.691 | 13.928/15.261 | 7.737 | 8.307 | 70.932 |
| clip_16x9_rotation | Nueva | 3437.259 | 44.659/48.002 | 13.406/14.106 | 8.117 | 8.728 | 74.946 |
| clip_9x16_nominal | Base | 3583.358 | 45.677/52.341 | 13.857/14.94 | 7.846 | 8.372 | 71.901 |
| clip_9x16_nominal | Nueva | 3440.503 | 47.248/52.016 | 9.136/13.127 | 8.135 | 8.72 | 104.319 |
| clip_9x16_lower | Base | 3546.448 | 45.607/52.07 | 13.544/15.154 | 7.917 | 8.459 | 72.26 |
| clip_9x16_lower | Nueva | 3516.459 | 46.326/50.346 | 13.536/14.551 | 7.985 | 8.531 | 73.839 |
| clip_9x16_upper | Base | 3562.111 | 45.303/48.497 | 13.506/14.593 | 7.887 | 8.422 | 73.535 |
| clip_9x16_upper | Nueva | 3506.991 | 50.131/54.323 | 9.481/10.703 | 8.042 | 8.554 | 103.488 |
| clip_9x16_rotation | Base | 3560.874 | 50.59/53.009 | 10.005/12.132 | 7.894 | 8.425 | 98.454 |
| clip_9x16_rotation | Nueva | 3440.06 | 44.4/52.728 | 13.568/14.835 | 8.121 | 8.721 | 73.812 |

## Notas

- SC-006 se evalúa con la mediana de duración total por clip y por orientación; el resultado
  se indica en las tablas superiores.
- Los clips sintéticos no contienen persona, por lo que el encuadre adaptable cae en
  `full_frame_fallback` y la inferencia MediaPipe se ejecuta sobre cuadros sin landmarks.
  La comparación de latencia de inferencia mide el mismo costo de detección en ambos flujos.
- Las cifras de p50/p95 por cuadro e inferencia son medianas de las medianas por ejecución;
  cada ejecución calcula sus percentiles sobre los 30 cuadros analizados.
