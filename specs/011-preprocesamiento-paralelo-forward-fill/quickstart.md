# Guía rápida de validación: Preprocesamiento paralelo y `forward_fill`

**Funcionalidad**: `011-preprocesamiento-paralelo-forward-fill`  
**Contrato de configuración**: [preprocesamiento-config.schema.json](./contracts/preprocesamiento-config.schema.json)  
**Modelo de datos**: [data-model.md](./data-model.md)

## Prerrequisitos

- Ejecutar desde `vision_pipeline/` usando el entorno de desarrollo o el entorno de la etapa `preprocesamiento` (`python >= 3.11`, `numpy`, `pydantic`, `opencv`, `mediapipe`, `pytest`).
- Los videos y salidas de prueba no deben versionarse en Git (`dataset_limpio/`, `dataset_out/`, `test_videos/`).

## 1. Validación unitaria y de regresión (rápida, sin videos externos)

```powershell
cd vision_pipeline
pytest tests/test_forward_fill.py tests/test_preprocesamiento_recursos.py tests/test_preprocesamiento_paralelo.py
python -m compileall -q src tests
```

Resultados esperados:
- `forward_fill` desactivado produce salida idéntica al comportamiento previo (`SC-003`).
- `forward_fill` activado rellena puntos/grupos con baja confianza o ausentes desde el keyframe anterior más reciente y nunca desde keyframes futuros (`SC-004`).
- El calculador de recursos respeta `max_uso_cpu`, `max_workers_auto`, `ram_por_worker_mb` y `ram_libre_reserva_mb`, evitando exceder CPU o RAM disponible.
- Modo serie (`workers = 1`) y modo paralelo (`workers > 1`) producen exactamente el mismo índice, orden, keypoints y conteos (`SC-002`).
- Ante un video fallido en modo paralelo, se recopilan todos los fallos del lote, la etapa aborta y la salida previa en `dataset_out` queda intacta (`SC-006`).

## 2. Validación de rendimiento en lote real o sintético (`dataset_limpio`)

Configurar en `vision_pipeline/config/etapas.json`:
- `rutas.preprocesamiento.entrada`: `"../dataset_limpio"` (o fixture sintético de 8+ videos).
- `preprocesamiento.workers`: `null` (automático con umbral de recursos seguro) o `1` para medir línea base.
- `preprocesamiento.recursos`: `{ "max_uso_cpu": 0.75, "max_workers_auto": 4, "ram_por_worker_mb": 768, "ram_libre_reserva_mb": 2048 }`.
- `preprocesamiento.forward_fill`: `{ "habilitado": true, "umbral_confianza": 0.5 }`.

Ejecutar una prueba acotada (por ejemplo `max_videos: 12`) comparando `workers: 1` vs `workers: null`:

```powershell
cd vision_pipeline
python -m vision_pipeline etapa preprocesamiento --config config/etapas.json
```

Verificar en `../dataset_out/manifest.json` (`SC-001`, `SC-005`):
- `status == "completado"`.
- `configuration.preprocesamiento.workers_efectivos` y bloque `recursos` presentes.
- `configuration.preprocesamiento.forward_fill` registra `habilitado`, `umbral_confianza` y `resumen` (`frames_completados`, `puntos_completados`, `grupos_completados`).
- `rendimiento` incluye `latencia_ms_media`, `latencia_ms_p95`, `tasa_unidad_s` y `condiciones` con los parámetros de carga y paralelismo.

## 3. Validación de transición hacia Etapa 2 (Aumentación)

```powershell
cd vision_pipeline
python -m vision_pipeline etapa aumentacion --config config/etapas.json
```

Resultado esperado:
- La etapa de aumentación valida el `manifest.json` de `dataset_out`, consume los keypoints (incluidos los completados por `forward_fill`) sin errores de esquema y genera `../dataset_augmented` con particiones, variantes y gráficos.
