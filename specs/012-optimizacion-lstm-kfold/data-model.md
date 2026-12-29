# Modelo de datos: Optimización del modelo LSTM con k-folds y aumentación dirigida on-the-fly

**Feature**: `012-optimizacion-lstm-kfold` | **Fecha**: 2026-12-29

Este documento define las entidades de configuración, particionado, aumentación, caché y reportes que introduce o actualiza `002-modelo-lstm`.

---

## 1. Configuración (`config.py`)

### `ConfiguracionAumentacion`
Configura el pool aleatorio de aumentación dirigida on-the-fly.

| Campo | Tipo | Default | Reglas de validación |
|---|---|---|---|
| `activa` | `bool` | `true` | Permite desactivar aumentación en pruebas puntuales |
| `objetivo_por_clase` | `int` | `4` | Entero `>= 2` (FR-013) |
| `max_transformaciones` | `int` | `2` | Entero en `[1, 5]` (FR-014) |
| `tecnicas` | `list[str]` | `["rotacion_ligera", "traslacion", "escala", "ruido_gaussiano", "cambio_contraste"]` | Sin duplicados; solo técnicas del catálogo permitido; rechaza `espejado_horizontal` explícitamente (FR-009, FR-010) |
| `angulo_max_grados` | `float` | `14.0` | `0 < valor < 15.0` |
| `max_px_x` | `float` | `15.0` | `0 < valor <= 15.0` |
| `max_px_y` | `float` | `15.0` | `0 < valor <= 15.0` |
| `escala_min` | `float` | `0.85` | `0.85 <= escala_min <= 1.0` |
| `escala_max` | `float` | `1.15` | `1.0 <= escala_max <= 1.15` |
| `ruido_imagen_sigma_max` | `float` | `0.05` | `0 < valor <= 0.2` (default 5 % del rango `[0, 1]`, FR-012) |
| `ruido_keypoints_sigma_max` | `float` | `0.01` | `0 < valor <= 0.05` (default 1 % del cuadro, FR-012) |
| `contraste_min` | `float` | `0.8` | `0.1 <= contraste_min <= 1.0` (FR-012) |
| `contraste_max` | `float` | `1.2` | `1.0 <= contraste_max <= 2.0` (FR-012) |

### `ConfiguracionCache`
Configura la caché en memoria de keyframes y keypoints base.

| Campo | Tipo | Default | Reglas de validación |
|---|---|---|---|
| `activa` | `bool` | `true` | Si es `true`, precarga/cachea datos base `uint8` + keypoints (FR-020, FR-021) |
| `limite_memoria_mb` | `int` | `1024` | Entero `>= 16`; si se supera, advierte en español y limita con LRU (FR-022) |

### Extensiones en `DatasetConfig` y `TrainConfig`
- `dataset_root`: default actualizado a `Path("../dataset_out")` (FR-001).
- `k_folds`: `Literal[3, 4] = 3` (FR-004; rechaza cualquier otro valor con mensaje en español).
- `min_videos_por_clase`: `int = 2` (fijo mínimo `>= 2`, FR-006).
- `aumentacion`: `ConfiguracionAumentacion` (con defaults anteriores).
- `cache`: `ConfiguracionCache` (con defaults anteriores).
- `split_ratios`: se conserva como campo opcional por compatibilidad con `configs/dataset.json` y pruebas de regresión, pero no se usa en entrenamiento k-fold.

---

## 2. Particionado K-Fold (`dataset.py`)

### `ClaseExcluida`
| Campo | Tipo | Descripción |
|---|---|---|
| `class_label` | `str` | Etiqueta de la clase excluida |
| `videos_originales` | `int` | Cantidad de `source_sample_id` únicos encontrados |
| `motivo` | `str` | Ej. `"menos_de_2_videos_originales"` |

### `AsignacionPliegue`
| Campo | Tipo | Descripción |
|---|---|---|
| `pliegue` | `int` | Índice `0 .. k-1` |
| `entrenamiento` | `list[str]` | Lista de `sample_id` en entrenamiento |
| `validacion` | `list[str]` | Lista de `sample_id` en validación |
| `videos_entrenamiento` | `list[str]` | Lista de `source_sample_id` en entrenamiento (disjunta de validación) |
| `videos_validacion` | `list[str]` | Lista de `source_sample_id` en validación |
| `clases_presentes_val` | `list[str]` | Clases presentes en el conjunto de validación |
| `clases_ausentes_val` | `list[str]` | Clases elegibles que no tienen muestra en validación en este pliegue |

### `DocumentoPliegues` (`pliegues.json`)
| Campo | Tipo | Descripción |
|---|---|---|
| `schema_version` | `"1.0"` | Versión de esquema |
| `k_folds` | `int` | `3` o `4` |
| `seed` | `int` | Semilla utilizada |
| `min_videos_por_clase` | `int` | Mínimo exigido (`2`) |
| `clases_activas` | `list[str]` | Lista ordenada de clases incluidas en el entrenamiento |
| `clases_excluidas` | `list[ClaseExcluida]` | Clases excluidas por falta de soporte |
| `pliegues` | `list[AsignacionPliegue]` | Exactamente `k_folds` entradas |
| `created_at` | `str` | Marca temporal ISO-8601 UTC |

**Invariantes verificables**:
1. Para cada pliegue: `set(videos_entrenamiento).isdisjoint(set(videos_validacion))`.
2. La unión de `videos_validacion` en los `k` pliegues cubre el 100 % de los videos originales elegibles exactamente una vez cada uno.
3. Para cada clase con 2 videos originales, sus 2 videos aparecen en pliegues de validación distintos.

---

## 3. Caché base (`cache.py`)

### `MuestraCacheada`
Almacena en memoria la representación compacta de una muestra base (sin aumentación).

| Campo | Tipo | Descripción |
|---|---|---|
| `sample_id` | `str` | Identificador de muestra |
| `class_label` | `str` | Etiqueta de clase |
| `imagenes_gris` | `np.ndarray` (`uint8`, `(T_real, H, W)`) | Keyframes seleccionados y redimensionados a `image_size` |
| `grupos_keypoints` | `list[dict[str, list[Keypoint3D]]]` | Keypoints de los `T_real` frames seleccionados |
| `bytes_estimados` | `int` | Tamaño aproximado en memoria |

### `CacheMuestrasBase`
- Mantiene un `OrderedDict[str, MuestraCacheada]` con política LRU acotada por `limite_memoria_mb`.
- Contadores observables para pruebas: `lecturas_disco`, `aciertos_cache`, `desalojos`, `advertencia_limite_emitida`.
- **Nunca almacena secuencias sintéticas** (FR-021).

---

## 4. Aumentación dirigida (`aumentacion.py`)

### `EspecificacionSintetica`
Elemento del plan de una época para entrenamiento.

| Campo | Tipo | Descripción |
|---|---|---|
| `sample_id` | `str` | Muestra de origen (siempre del conjunto de entrenamiento del pliegue) |
| `class_label` | `str` | Etiqueta de clase |
| `es_sintetica` | `bool` | `False` para muestra base; `True` para secuencia sintética |
| `indice_replica` | `int` | `0` para base; `1 .. deficit` para sintéticas |
| `sub_semilla` | `int` | Semilla determinista derivada de `(seed, pliegue, epoca, sample_id, indice_replica)` |

### `RegistroAumentacionPliegue` (`estadisticas_aumentacion.json`)
| Campo | Tipo | Descripción |
|---|---|---|
| `pliegue` | `int` | Índice del pliegue |
| `objetivo_por_clase` | `int` | Objetivo aplicado |
| `sinteticas_por_clase_por_epoca` | `dict[str, int]` | Cantidad de secuencias sintéticas generadas por época para cada clase |
| `total_sinteticas_generadas` | `int` | Total acumulado en todas las épocas completadas |
| `frecuencia_tecnicas` | `dict[str, int]` | Conteo acumulado de veces que se aplicó cada técnica del pool |

---

## 5. Reportes y Predicciones OOF (`train.py`, `evaluate.py`)

### `PrediccionOOF` (elemento de `predicciones_oof.json`)
| Campo | Tipo | Descripción |
|---|---|---|
| `sample_id` | `str` | Identificador de muestra |
| `source_sample_id` | `str` | Video original |
| `subset` | `str` | Subconjunto (`lexical_level` o `fruits_subset`) |
| `class_label` | `str` | Etiqueta real |
| `pliegue` | `int` | Pliegue en el que fue validada |
| `indice_real` | `int` | Índice de clase real |
| `indice_predicho` | `int` | Índice de clase predicha (`argmax`) |
| `etiqueta_predicha` | `str` | Etiqueta predicha |
| `probabilidades` | `list[float]` | Vector softmax del mejor checkpoint de ese pliegue |

### `ResumenPliegue` (elemento de `reporte_kfold.json`)
| Campo | Tipo | Descripción |
|---|---|---|
| `pliegue` | `int` | Índice del pliegue |
| `estado` | `"completado" \| "incompleto"` | Estado de ejecución (cubre interrupción a mitad de pliegues) |
| `mejor_epoca` | `int` | Época con mejor `val_macro_f1` |
| `epocas_ejecutadas` | `int` | Total de épocas ejecutadas |
| `val_loss` | `float` | Mejor pérdida de validación correspondiente |
| `accuracy` | `float` | Accuracy de validación |
| `macro_f1` | `float` | Macro-F1 sobre `clases_presentes_val` (FR-025) |
| `top3_accuracy` | `float` | Top-3 accuracy de validación |
| `bleu_1` | `float` | BLEU-1 de corpus en validación |
| `clases_ausentes_val` | `list[str]` | Clases sin muestras en validación en este pliegue |
| `muestras_omitidas` | `list[str]` | Muestras omitidas por imagen ilegible al llenar la caché |
| `duracion_epocas_seg` | `list[float]` | Tiempo en segundos por cada época ejecutada del pliegue |
| `sinteticas_por_epoca` | `int` | Total de secuencias sintéticas generadas por época en este pliegue |
| `ruta_modelo` | `str` | Ruta relativa al `best_model.keras` del pliegue |

### `ReporteKFold` (`reporte_kfold.json`)
| Campo | Tipo | Descripción |
|---|---|---|
| `schema_version` | `"1.0"` | Versión de esquema |
| `run_id` | `str` | Identificador de la corrida |
| `k_folds` | `int` | Número de pliegues |
| `seed` | `int` | Semilla |
| `clases_activas` | `int` | Cantidad de clases entrenadas |
| `clases_excluidas` | `list[ClaseExcluida]` | Clases excluidas |
| `pliegue_modelo_final` | `int` | Índice del pliegue elegido como modelo final (mayor `macro_f1`) |
| `modelo_final` | `str` | `"best_model.keras"` |
| `glosario_final` | `str` | `"glosario.json"` |
| `pliegues` | `list[ResumenPliegue]` | Detalle por pliegue |
| `agregado_pliegues` | `dict` | `media` y `desv_estandar` de `accuracy`, `macro_f1`, `top3_accuracy`, `bleu_1` |
| `metricas_oof` | `dict` | `accuracy`, `macro_f1`, `top3_accuracy`, `bleu_1` calculadas sobre todas las predicciones OOF |
| `aumentacion` | `dict` | Totales agregados y frecuencia de técnicas en la corrida |
| `pico_ram_mb` | `float \| None` | Pico de memoria RAM del proceso durante la corrida (MB) para SC-005 |
| `created_at` | `str` | Marca temporal ISO-8601 UTC |
