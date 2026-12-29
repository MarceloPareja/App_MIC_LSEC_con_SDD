# Modelo de datos: Optimización paralela y relleno temporal (`forward_fill`) en preprocesamiento

**Funcionalidad**: `011-preprocesamiento-paralelo-forward-fill`  
**Fecha**: 2026-12-28  
**Referencia**: [spec.md](./spec.md)

## Entidades y modelos de configuración

### 1. `RecursosPreprocesamientoConfig` (en `etapas/configuracion.py`)

Define los umbrales de seguridad de CPU y RAM para la paralelización de la etapa de preprocesamiento.

| Campo | Tipo | Por defecto | Restricciones | Descripción |
| ----- | ---- | ----------- | ------------- | ----------- |
| `max_uso_cpu` | `float` | `0.75` | `0.0 < v <= 1.0`, finito | Fracción máxima de núcleos lógicos utilizables por el pool. |
| `max_workers_auto` | `int` | `4` | `>= 1` | Tope superior de trabajadores en selección automática (`workers = null`). |
| `ram_por_worker_mb` | `int` | `768` | `>= 128` | Memoria RAM estimada por proceso trabajador (MediaPipe + OpenCV + buffers). |
| `ram_libre_reserva_mb` | `int` | `2048` | `>= 0` | Memoria RAM libre mínima reservada para el sistema operativo. |

### 2. `ForwardFillConfig` (en `etapas/configuracion.py`)

Define la configuración opcional de relleno temporal de keypoints.

| Campo | Tipo | Por defecto | Restricciones | Descripción |
| ----- | ---- | ----------- | ------------- | ----------- |
| `habilitado` | `bool` | `false` | booleano estricto | Activa o desactiva `forward_fill` sobre los keyframes seleccionados. |
| `umbral_confianza` | `float` | `0.5` | `0.0 <= v <= 1.0`, finito | Umbral mínimo de confianza efectiva (`visibility`/`presence`) para considerar un keypoint válido. |

> **Atajo ergonómico**: En `config/etapas.json`, el campo `preprocesamiento.forward_fill` acepta tanto un booleano (`true`/`false`, que se normaliza a `ForwardFillConfig(habilitado=valor)`) como un objeto `{ "habilitado": bool, "umbral_confianza": float }`.

### 3. `PreprocesamientoConfig` (extensión retrocompatible en `etapas/configuracion.py`)

Campos existentes preservados: `dataset_config`, `estrategia`, `subconjuntos`, `max_videos`.

Campos nuevos (todos opcionales con defaults retrocompatibles):

| Campo | Tipo | Por defecto | Descripción |
| ----- | ---- | ----------- | ----------- |
| `workers` | `int \| None` | `None` | Cantidad de trabajadores solicitada (`>= 1` o `null` para automático). |
| `recursos` | `RecursosPreprocesamientoConfig` | defaults seguros | Umbrales de protección de CPU y RAM. |
| `forward_fill` | `ForwardFillConfig` | `habilitado=false, umbral_confianza=0.5` | Configuración opcional de relleno temporal. |

### 4. `PlanRecursosPreprocesamiento` (dataclass interno en `etapas/preprocesamiento.py` o `dataset/recursos.py`)

Resultado trazable del cálculo de concurrencia segura.

| Campo | Tipo | Descripción |
| ----- | ---- | ----------- |
| `cpus_detectados` | `int` | Núcleos lógicos detectados (`>= 1`). |
| `ram_disponible_mb` | `int \| None` | RAM libre/disponible detectada en MB (`None` si no fue consultable). |
| `limite_cpu` | `int` | Máximo de trabajadores permitido por `max_uso_cpu` (dejando ≥1 núcleo libre si `cpus >= 2`). |
| `limite_ram` | `int \| None` | Máximo de trabajadores permitido por RAM disponible y reserva (`None` si `ram_disponible_mb` es `None`). |
| `workers_solicitados` | `int \| None` | Valor configurado por el usuario (`None` si automático). |
| `workers_efectivos` | `int` | Valor final aplicado (`>= 1`, acotado por tareas, CPU y RAM). |
| `motivo_limite` | `str` | Razón del valor elegido: `"serie"`, `"tareas"`, `"solicitado"`, `"auto_max_workers"`, `"limite_cpu"`, `"limite_ram"`. |

### 5. `ResumenForwardFill` (dataclass en `dataset/forward_fill.py`)

Estadísticas agregadas de relleno temporal (por muestra y acumuladas a nivel de lote).

| Campo | Tipo | Descripción |
| ----- | ---- | ----------- |
| `frames_evaluados` | `int` | Total de keyframes inspeccionados. |
| `frames_completados` | `int` | Keyframes en los que se rellenó al menos un keypoint o grupo. |
| `puntos_completados` | `int` | Total de keypoints individuales completados desde keyframes anteriores. |
| `grupos_completados` | `int` | Total de grupos anatómicos completos reconstruidos desde keyframes anteriores. |
| `por_grupo` | `dict[str, int]` | Puntos completados desglosados por grupo (`pose`, `face`, `left_hand`, `right_hand`). |

### 6. Invariantes sobre `FrameKeypoints` y `Keypoint3D` (`schema_version = 1.1`)

- **Sin cambios de esquema**: `Keypoint3D` y `FrameKeypoints` mantienen `extra="forbid"` y exactamente los mismos campos del contrato 1.1 (`FR-012`).
- **Transición de estado de un keypoint con `forward_fill` activo**:
  - `Válido` (`out_of_frame == False` y `confianza_efectiva >= umbral_confianza`) → se conserva sin cambios y actualiza el historial del grupo para ese punto.
  - `Faltante / Baja confianza` con historial previo → adopta `x`, `y`, `z`, `world`, `visibility`, `presence` del historial más reciente y `out_of_frame = False`; el grupo queda con `detection.<grupo> = True`.
  - `Faltante / Baja confianza` sin historial previo → permanece sin relleno (`FR-010`).

## Diagrama UML de flujo y componentes

```mermaid
flowchart LR
    CFG["config/etapas.json\nPreprocesamientoConfig\n(workers, recursos, forward_fill)"]
    PLAN["Calculador de recursos\n(CPU + RAM + tareas)"]
    PREP["Etapa 1: ejecutar_preprocesamiento\n(transaccion_etapa)"]
    BUILD["DatasetBuilder.build\n(serie o ProcessPoolExecutor)"]
    WORK["Worker aislado\nVideoAnalyzer + select_frames\n(cv2 threads = 1)"]
    FF["aplicar_forward_fill\n(keyframes 10-15)"]
    EXP["Exportación por muestra\n(frames, keypoints.json, metadata.json)"]
    CONSOL["Consolidación determinista\n(index.csv, summary.json, manifest.json)"]

    CFG --> PREP
    PREP --> PLAN
    PLAN --> BUILD
    BUILD --> WORK
    WORK --> FF
    FF --> EXP
    EXP --> CONSOL
```
