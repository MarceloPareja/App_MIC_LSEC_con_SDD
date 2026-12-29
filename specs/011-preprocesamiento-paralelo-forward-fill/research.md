# Investigación técnica: Optimización paralela y relleno temporal (`forward_fill`) en preprocesamiento

**Funcionalidad**: `011-preprocesamiento-paralelo-forward-fill`  
**Fecha**: 2026-12-28  
**Referencia**: [spec.md](./spec.md)

## Decisiones de diseño

### 1. Modelo de paralelización de CPU en preprocesamiento

- **Decision**: Usar `concurrent.futures.ProcessPoolExecutor` a nivel de muestra (un video = una tarea independiente), replicando el patrón de la etapa de aumentación (`etapas/aumentacion.py`), pero añadiendo un **calculador de límite seguro de recursos (CPU y RAM)** y control de hilos internos por trabajador.
- **Rationale**:
  - MediaPipe y OpenCV ejecutan trabajo intensivo de CPU nativo; el multiproceso en Python evita el GIL y aísla por completo el estado de `VideoAnalyzer`, `LandmarkSmoother` y los buffers de video por muestra (`FR-003`).
  - Cada muestra escribe en su propio subdirectorio exclusivo (`<temporal>/<subset>/<class_slug>/<sample_id>/`), eliminando condiciones de carrera en disco; solo el proceso coordinador consolida `index.csv`, `summary.json` y `manifest.json` en orden determinista.
  - En Windows (`spawn`), cada proceso trabajador importa el módulo limpio; pasar tareas serializables livianas (rutas + metadatos de `SampleRef` + config serializada) y devolver resúmenes livianos (sin matrices `np.ndarray` de frames) evita sobrecarga de IPC y fugas de memoria.
- **Alternatives considered**:
  - `ThreadPoolExecutor`: descartado porque el código Python de muestreo/serialización queda limitado por el GIL y MediaPipe/OpenCV comparten estado nativo de hilos menos predecible.
  - Paralelizar frames dentro de un mismo video: descartado porque rompe la secuencia temporal que requiere `LandmarkSmoother` y el modo video de MediaPipe, además de complicar la coherencia de encuadre adaptativo.

### 2. Límites seguros de CPU y RAM (umbral de recursos)

- **Decision**: Introducir una subconfiguración opcional `preprocesamiento.recursos` con valores por defecto seguros y cálculo dinámico del tope de trabajadores:
  - `max_uso_cpu`: `0.75` (máximo 75% de núcleos lógicos, dejando al menos 1 núcleo libre cuando `cpus >= 2`).
  - `max_workers_auto`: `4` (tope superior por defecto en modo automático para evitar picos simultáneos de MediaPipe en máquinas con muchos hilos lógicos).
  - `ram_por_worker_mb`: `768` MB estimados por proceso trabajador (MediaPipe Holistic + OpenCV + frames acondicionados en memoria).
  - `ram_libre_reserva_mb`: `2048` MB (2 GB) siempre reservados para el sistema operativo.
  - Cálculo portable de RAM disponible sin nuevas dependencias externas:
    - En Windows: `ctypes.windll.kernel32.GlobalMemoryStatusEx` (`ullAvailPhys`).
    - En Linux: lectura de `MemAvailable` en `/proc/meminfo`.
    - Fallback: si no se puede leer la memoria disponible, se aplica el límite de CPU y `max_workers_auto`.
  - Prevención de sobre-suscripción de hilos: dentro del `initializer` de cada worker (cuando `workers_efectivos > 1`), fijar `cv2.setNumThreads(1)` y variables `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.
  - Cuando el usuario solicita `workers = N` explícitamente:
    - `workers = 1` siempre fuerza ejecución en serie sin crear pool.
    - Si `N > 1`, se acota a `min(N, total_tareas, limite_cpu, limite_ram)` para proteger la máquina contra consumo excesivo de RAM/CPU; si el valor fue acotado, se emite un warning y se registra `workers_solicitados`, `workers_efectivos` y `motivo_limite` en el manifest.
- **Rationale**:
  - Un lote grande como `dataset_limpio` (~910 videos `.mp4`) con MediaPipe Holistic puede consumir 400–650 MB por proceso. Sin umbral de RAM y CPU, un equipo de 16 núcleos y 16 GB de RAM colapsaría por paginación (*swapping*) o congelaría el sistema operativo.
  - Usar biblioteca estándar evita añadir `psutil` al entorno aislado `preprocesamiento`, preservando el contrato de entornos de `008-pipeline-cuatro-etapas`.
- **Alternatives considered**:
  - Reutilizar la fórmula fija `min(cpus, 8, total_tareas)` de aumentación: descartada porque aumentación solo procesa JSON/matplotlib (~80 MB/worker), mientras que preprocesamiento carga MediaPipe + video decodificado (~500–750 MB/worker).
  - Añadir dependencia externa `psutil`: descartada para no alterar los archivos de lock ni el entorno aislado de la etapa 1.

### 3. Política de fallos en ejecución paralela y transaccionalidad

- **Decision**: Recopilar el resultado de **todas** las tareas del lote paralelo antes de decidir el estado final de la pasada; cada worker captura excepciones de muestra individual y devuelve un `IndexEntry` con `status="failed"` y su mensaje de error. Al finalizar el lote, `DatasetBuilder` consolida el índice/resumen completo y `ejecutar_preprocesamiento` lanza `ErrorEtapa(..., codigo="muestra_fallida")` si existe al menos una muestra fallida, haciendo que `transaccion_etapa` descarte el directorio temporal y conserve intacta la salida anterior (`FR-004`).
- **Rationale**: Aprobado en Clarificación Q3 (Option A); mantiene paridad exacta con el flujo en serie y permite detectar todos los videos defectuosos en una sola corrida.
- **Alternatives considered**: *Fail-fast* cancelando futuros pendientes; descartado por ocultar errores de videos posteriores en lotes grandes.

### 4. Algoritmo determinista de `forward_fill` sobre keyframes seleccionados

- **Decision**: Implementar un módulo puro `vision_pipeline/src/vision_pipeline/dataset/forward_fill.py` invocado en `DatasetBuilder._sample_variants` inmediatamente después de seleccionar los 10–15 keyframes (`FrameKeypoints`) de cada variante y antes de exportar `keypoints.json`.
  - Granularidad (`FR-008`, Q1:A): por keypoint individual y/o grupo anatómico ausente (`pose`, `face`, `left_hand`, `right_hand`).
  - Criterio de elegibilidad:
    - Grupo ausente/vacío (`not frame.groups[grupo]` o `not getattr(frame.detection, grupo)`): se rellena con la última instantánea válida conocida de ese grupo (ordenada por `id`), activando `detection.<grupo> = True`.
    - Keypoint individual con `out_of_frame == True` o confianza efectiva `< umbral_confianza` (donde confianza efectiva es `min(visibility, presence)` si `presence is not None`, si no `visibility`): se sustituye por una copia del último `Keypoint3D` válido de ese mismo `(grupo, name)` en keyframes anteriores de la misma muestra.
  - Atributos del punto rellenado (Clarificación Q1:A): copia `x`, `y`, `z`, `world`, `visibility`, `presence` del keyframe fuente y fija `out_of_frame = False`, sin agregar campos nuevos al esquema `Keypoint3D` (`schema_version = 1.1`, `extra="forbid"`).
  - Sin historial previo (`FR-010`): nunca se rellena desde frames futuros ni se inventan coordenadas.
  - Trazabilidad (`FR-013`): devuelve un resumen estructurado (`frames_evaluados`, `frames_completados`, `puntos_completados`, `grupos_completados`, `por_grupo`) que se agrega a nivel de lote y se publica en `manifest.json`.
- **Rationale**: Al ser una transformación pura sobre `list[FrameKeypoints]`, es 100% determinista, idéntica entre modo serie y paralelo, independiente de MediaPipe/OpenCV para pruebas unitarias y totalmente compatible con la etapa de aumentación (`FR-012`).
- **Alternatives considered**: Aplicar `forward_fill` durante la lectura frame a frame en `VideoAnalyzer`; descartado por decisión explícita del usuario (Q2:B: operar solo sobre los 10–15 keyframes seleccionados).

### 5. Métricas de rendimiento en modo paralelo

- **Decision**: Extender `resumir_rendimiento` en `etapas/comun.py` con un parámetro opcional `duracion_total_ms: float | None = None` (retrocompatible) y metadatos adicionales opcionales en `condiciones`.
  - `latencia_ms_media` y `latencia_ms_p95` siguen midiendo la latencia individual por muestra.
  - `tasa_unidad_s` refleja la tasa efectiva real del lote (`len(latencias) / (duracion_total_ms / 1000.0)`) cuando se proporciona `duracion_total_ms > 0`.
  - Para cumplir estrictamente `_validar_rendimiento` en `etapas/manifests.py`, el bloque `rendimiento` conserva exactamente las 5 claves permitidas (`unidad`, `latencia_ms_media`, `latencia_ms_p95`, `tasa_unidad_s`, `condiciones`), y todo metadato adicional en `rendimiento.condiciones` (`workers_efectivos`, `duracion_total_ms`, `max_uso_cpu`, `ram_libre_reserva_mb`) se serializa como `str`; los valores numéricos estructurados se registran en `configuration.preprocesamiento`.
- **Rationale**: En ejecución paralela con 4 trabajadores, `1000 / media_por_muestra` subestimaría la tasa real del lote por ~4×; medir el tiempo real de pared (`wall-clock`) captura fielmente la aceleración exigida en `FR-014` y `SC-001`.
- **Alternatives considered**: Dejar solo `1000 / media`; descartado porque ocultaría la ganancia de throughput del paralelismo.
