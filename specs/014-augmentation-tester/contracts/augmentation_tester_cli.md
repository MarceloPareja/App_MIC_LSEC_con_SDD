# Contrato CLI y API Pública: `augmentation_tester`

**Funcionalidad**: `014-augmentation-tester`  
**Componente**: `002-modelo-lstm`

## 1. Invocación por CLI

El módulo se expone mediante dos puntos de entrada equivalentes:

1. Subcomando en la CLI principal de `002-modelo-lstm`:
   ```powershell
   modelo-lstm augmentation-tester [OPCIONES]
   ```
2. Ejecución directa como módulo Python:
   ```powershell
   python -m modelo_lstm.augmentation_tester [OPCIONES]
   ```

### Argumentos

#### Modo de entrada (elegir exactamente uno)
- **Modo directo**:
  - `--frames-dir <RUTA>`: carpeta que contiene los archivos de imagen de los frames del video.
  - `--keypoints <RUTA>`: archivo JSON de keypoints del video con formato de `dataset_out`.
- **Modo catálogo**:
  - `--dataset-root <RUTA>`: ruta raíz de `dataset_out` (p. ej. `../dataset_out`).
  - `--sample-id <ID>`: identificador exacto de la muestra dentro del catálogo descubierto.

#### Opciones generales
- `--output-dir <RUTA>`: carpeta destino para imágenes, gráficos y resumen. Por defecto: `out/augmentation_tester/<sample_id>`.
- `--config <RUTA>`: archivo JSON de configuración (`TrainConfig`, p. ej. `configs/train.json`) del cual se leen `image_size`, `seed` y la sección `aumentacion`.
- `--seed <INT>`: sobrescribe la semilla aleatoria para reproducibilidad (por defecto `42` o el valor de `--config`).
- `--image-size <INT>`: sobrescribe el tamaño cuadrado de preprocesamiento `(N, N)` (por defecto `224` o el valor de `--config`).
- `--tecnicas <LISTA>`: lista separada por comas para restringir el subconjunto de técnicas registradas a probar (por defecto todas las habilitadas en `config.aumentacion.tecnicas`).

### Códigos de salida
- `0` (`EXIT_OK`): ejecución completada; imágenes, plots y `resumen_aumentacion.json` generados.
- `2` (`EXIT_INVALID`): error de validación de argumentos, modos de entrada ambiguos/incompletos, rutas inexistentes, `sample_id` no encontrado, JSON malformado o configuración de aumentación inválida.
- `3` (`EXIT_RUNTIME`): error inesperado en tiempo de ejecución.

### Salida estándar (`stdout`)
Al finalizar con éxito, imprime un resumen JSON legible con `sample_id`, `frame_seleccionado`, `output_dir`, `resumen_path` y el conteo de variantes/plots generados. Los errores recuperables se reportan en español en `stderr` sin dejar archivos parciales.

## 2. Estructura de archivos en `output_dir`

```text
<output_dir>/
├── original_frame.png                 # Frame seleccionado preprocesado (escala de grises, image_size)
├── original_comparacion.png           # Lado a lado: frame original + keypoints originales sobre fondo blanco
├── rotacion_ligera_frame.png          # Frame aumentado (rotacion_ligera)
├── rotacion_ligera_comparacion.png    # Lado a lado: frame + keypoints transformados
├── traslacion_frame.png               # Frame aumentado (traslacion)
├── traslacion_comparacion.png         # Lado a lado: frame + keypoints transformados
├── escala_frame.png                   # Frame aumentado (escala)
├── escala_comparacion.png             # Lado a lado: frame + keypoints transformados
├── ruido_gaussiano_frame.png          # Frame aumentado (ruido_gaussiano)
├── ruido_gaussiano_comparacion.png    # Lado a lado: frame + keypoints transformados
├── cambio_contraste_frame.png         # Frame aumentado (cambio_contraste) — SIN plot de keypoints
├── <futura_solo_kp>_keypoints.png     # Solo para futuras técnicas con alcance "solo_keypoints"
└── resumen_aumentacion.json           # Metadatos estructurados (esquema resumen_augmentation_tester.schema.json)
```

## 3. API Programática (`modelo_lstm.augmentation_tester`)

- `ejecutar_prueba_aumentacion(config: ConfiguracionPruebaAumentacion) -> ResumenPruebaAumentacion`: orquestador principal de punta a punta.
- `calcular_confianza_frame(grupos: dict[str, list[Keypoint3D]]) -> EvaluacionConfianzaFrame`: calcula el puntaje sobre los 83 puntos LSEC.
- `seleccionar_mejor_frame(frames: Sequence[FrameRecord]) -> tuple[FrameRecord, EvaluacionConfianzaFrame, list[EvaluacionConfianzaFrame]]`: selecciona el frame con mayor confianza (desempate por menor `frame_index`).
- `cargar_muestra_entrada(config: ConfiguracionPruebaAumentacion) -> tuple[str, list[FrameRecord], str, str, str]`: resuelve el modo directo o el modo catálogo validando integridad.

## 4. Extensibilidad desde `modelo_lstm.aumentacion`

- `REGISTRO_TECNICAS: dict[str, DefinicionTecnica]`
- `obtener_definicion_tecnica(nombre: str) -> DefinicionTecnica`
- `listar_tecnicas_registradas() -> tuple[str, ...]`
- `aplicar_tecnica(nombre: str, imagenes_uint8: np.ndarray, grupos_frames: np.ndarray | list[dict[str, list[Keypoint3D]]], config: ConfiguracionAumentacion, sub_semilla: int) -> tuple[np.ndarray, np.ndarray | list[dict[str, list[Keypoint3D]]], DefinicionTecnica]`
