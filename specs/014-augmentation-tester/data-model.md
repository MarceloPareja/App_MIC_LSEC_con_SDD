# Modelo de Datos: Probador Visual de Aumentación (`augmentation_tester`)

**Funcionalidad**: `014-augmentation-tester`  
**Fecha**: 2026-12-31

## Diagrama de Clases y Relaciones (UML)

```mermaid
classDiagram
    class DefinicionTecnica {
        +str nombre
        +AlcanceTecnica alcance
        +Callable aplicar_grupos
        +Callable aplicar_tensor
    }

    class ConfiguracionPruebaAumentacion {
        +Path|None frames_dir
        +Path|None keypoints_path
        +Path|None dataset_root
        +str|None sample_id
        +Path|None output_dir
        +int seed
        +tuple~int,int~ image_size
        +ConfiguracionAumentacion aumentacion
    }

    class EvaluacionConfianzaFrame {
        +int frame_index
        +float puntaje_confianza
        +int puntos_validos_en_cuadro
        +int puntos_fuera_de_cuadro
        +int total_puntos_esperados
    }

    class ResultadoVariante {
        +str tecnica
        +AlcanceTecnica alcance
        +bool modifico_imagen
        +bool modifico_keypoints
        +int sub_semilla
        +Path|None ruta_frame
        +Path|None ruta_plot_keypoints
        +int keypoints_en_cuadro
        +int keypoints_fuera_de_cuadro
    }

    class ResumenPruebaAumentacion {
        +str version_esquema
        +str sample_id
        +str modo_entrada
        +str origen_frames
        +str origen_keypoints
        +int seed
        +tuple~int,int~ image_size
        +EvaluacionConfianzaFrame frame_seleccionado
        +list~EvaluacionConfianzaFrame~ confianza_por_frame
        +Path ruta_frame_original
        +Path ruta_plot_original
        +list~ResultadoVariante~ variantes
        +list~str~ advertencias
        +float duracion_seg
    }

    ConfiguracionPruebaAumentacion --> DefinicionTecnica : consume vía REGISTRO_TECNICAS
    ResumenPruebaAumentacion *-- EvaluacionConfianzaFrame : frame_seleccionado
    ResumenPruebaAumentacion *-- ResultadoVariante : variantes
```

## Entidades y Reglas de Validación

### 1. `AlcanceTecnica` (Literal en `aumentacion.py`)
Valores válidos:
- `"imagen_y_keypoints"`: transforma tanto el frame como los keypoints (actualmente: `rotacion_ligera`, `traslacion`, `escala`, `ruido_gaussiano`).
- `"solo_imagen"`: transforma únicamente la imagen sin alterar los keypoints (actualmente: `cambio_contraste`).
- `"solo_keypoints"`: transforma únicamente los keypoints sin alterar la imagen (soporte preparado para futuras técnicas).

### 2. `DefinicionTecnica` (dataclass congelada en `aumentacion.py`)
| Campo | Tipo | Descripción |
|---|---|---|
| `nombre` | `str` | Identificador canónico de la técnica (debe coincidir con la clave en `REGISTRO_TECNICAS`). |
| `alcance` | `AlcanceTecnica` | Clasificación del alcance de la transformación. |
| `aplicar_grupos` | `Callable` | Aplica la transformación sobre `(imagenes_float32, grupos_frames, config, rng_np, centro_px)`. |
| `aplicar_tensor` | `Callable` | Aplica la transformación vectorizada sobre `(imagenes_float32, keypoints_crudos, config, rng_np, centro_px)`. |

**Reglas de integridad**:
- Toda técnica en `TECNICAS_PERMITIDAS` MUST existir en `REGISTRO_TECNICAS`.
- Ninguna técnica en `TECNICAS_PROHIBIDAS` (p. ej. `espejado_horizontal`) puede registrarse ni ejecutarse.

### 3. `ConfiguracionPruebaAumentacion` (modelo Pydantic en `augmentation_tester.py`)
| Campo | Tipo | Valor por defecto | Validación |
|---|---|---|---|
| `frames_dir` | `Path \| None` | `None` | Requerido junto a `keypoints_path` en modo directo. |
| `keypoints_path` | `Path \| None` | `None` | Requerido junto a `frames_dir` en modo directo. |
| `dataset_root` | `Path \| None` | `None` | Requerido junto a `sample_id` en modo catálogo. |
| `sample_id` | `str \| None` | `None` | Requerido junto a `dataset_root` en modo catálogo. |
| `output_dir` | `Path \| None` | `None` | Si es `None`, se resuelve a `out/augmentation_tester/<sample_id>`. |
| `seed` | `int` | `42` | `>= 0`. |
| `image_size` | `tuple[int, int]` | `(224, 224)` | Ancho y alto `>= 32`. |
| `aumentacion` | `ConfiguracionAumentacion` | `ConfiguracionAumentacion()` | Validado por Pydantic (técnicas permitidas y rangos válidos). |

**Regla de exclusión mutua**:
- Debe proporcionarse exactamente uno de los dos pares: `(frames_dir, keypoints_path)` o `(dataset_root, sample_id)`. Cualquier otra combinación (ambos pares, par incompleto o ninguno) falla con `ValidationError` en español.

### 4. `EvaluacionConfianzaFrame` (modelo Pydantic)
| Campo | Tipo | Validación |
|---|---|---|
| `frame_index` | `int` | `>= 0` |
| `puntaje_confianza` | `float` | En `[0.0, 1.0]`, calculado como `sum(confianza_efectiva(p) for p en 83 puntos LSEC dentro de cuadro) / 83.0`. |
| `puntos_validos_en_cuadro` | `int` | `>= 0`, `<= 83` |
| `puntos_fuera_de_cuadro` | `int` | `>= 0` |
| `total_puntos_esperados` | `int` | Fijo en `83` (`15 pose + 26 face + 21 left_hand + 21 right_hand`). |

### 5. `ResultadoVariante` (modelo Pydantic)
| Campo | Tipo | Regla según `alcance` |
|---|---|---|
| `tecnica` | `str` | Nombre registrado en `REGISTRO_TECNICAS`. |
| `alcance` | `AlcanceTecnica` | Heredado de `DefinicionTecnica.alcance`. |
| `modifico_imagen` | `bool` | `True` si `alcance in {"imagen_y_keypoints", "solo_imagen"}`. |
| `modifico_keypoints` | `bool` | `True` si `alcance in {"imagen_y_keypoints", "solo_keypoints"}`. |
| `sub_semilla` | `int` | Derivada deterministamente desde `(seed, sample_id, frame_index, tecnica)`. |
| `ruta_frame` | `str \| None` | Ruta relativa al directorio de salida (`<tecnica>_frame.png`) si `modifico_imagen` es `True`; `None` si `alcance == "solo_keypoints"`. |
| `ruta_plot_keypoints` | `str \| None` | `<tecnica>_comparacion.png` si `alcance == "imagen_y_keypoints"`; `<tecnica>_keypoints.png` si `alcance == "solo_keypoints"`; **`None`** si `alcance == "solo_imagen"`. |
| `keypoints_en_cuadro` | `int` | Conteo de puntos con `out_of_frame == False` tras la transformación. |
| `keypoints_fuera_de_cuadro` | `int` | Conteo de puntos con `out_of_frame == True` tras la transformación. |

### 6. `ResumenPruebaAumentacion` (modelo Pydantic serializado a `resumen_aumentacion.json`)
Contiene todos los metadatos de trazabilidad descritos en el diagrama y validados por `contracts/resumen_augmentation_tester.schema.json`.
