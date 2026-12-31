# Investigación Técnica: Probador Visual de Aumentación (`augmentation_tester`)

**Funcionalidad**: `014-augmentation-tester`  
**Fecha**: 2026-12-31  
**Componente**: `002-modelo-lstm` (`src/modelo_lstm/`)

## 1. Registro unificado de transformaciones *on-the-fly* (extensibilidad sin duplicación)

- **Decision**: Refactorizar `src/modelo_lstm/aumentacion.py` para centralizar todas las transformaciones en un registro declarativo `REGISTRO_TECNICAS: dict[str, DefinicionTecnica]`, donde cada entrada declara su `nombre`, su `alcance` (`"imagen_y_keypoints" | "solo_imagen" | "solo_keypoints"`), su función sobre grupos `Keypoint3D` (`aplicar_grupos`) y su función vectorizada sobre tensores `(T, 57, 5)` (`aplicar_tensor`). Exponer las funciones públicas `obtener_definicion_tecnica(nombre)`, `listar_tecnicas_registradas()` y `aplicar_tecnica(nombre, imagenes_uint8, grupos_frames, config, sub_semilla)`.
- **Rationale**: Garantiza que tanto el entrenamiento (`aplicar_pool_aleatorio` y `aplicar_pool_aleatorio_tensor`) como `augmentation_tester` ejecuten exactamente el mismo código de transformación. Si en el futuro se añade una nueva técnica (ya sea conjunta, solo de imagen o solo de keypoints), basta registrarla una sola vez en `REGISTRO_TECNICAS` (y habilitarla en `TECNICAS_PERMITIDAS` / `ConfiguracionAumentacion`); `augmentation_tester` la descubrirá, ejecutará y elegirá automáticamente el tipo de visualización según su `alcance` sin modificar una sola línea en `augmentation_tester.py`.
- **Alternatives considered**:
  - *Reimplementar las 5 transformaciones dentro de `augmentation_tester.py`*: descartada por violar el requisito explícito del usuario, duplicar lógica matemática y generar riesgo de divergencia silenciosa entre entrenamiento y prueba visual.
  - *Llamar a `aplicar_pool_aleatorio` forzando `config.tecnicas = [tecnica]` y `max_transformaciones = 1` sin registro de alcance*: descartada parcialmente porque, aunque reutiliza el pool, seguiría obligando a mantener un mapa separado de alcances (`imagen_y_keypoints` vs `solo_imagen` vs `solo_keypoints`) en `augmentation_tester.py`, requiriendo editar dos archivos cada vez que se agrega una transformación nueva. Con `REGISTRO_TECNICAS`, la fuente de verdad es única.

## 2. Cálculo de confianza de detección de keypoints y selección del mejor frame

- **Decision**: Implementar una función pura `calcular_confianza_frame(grupos)` que evalúa los 83 puntos LSEC canónicos definidos en `dataset.py` (`pose`: 15, `face`: 26, `left_hand`: 21, `right_hand`: 21; normalizando el alias `"wrist"` a `left_hand_0`/`right_hand_0` igual que `preprocessing._nombre_canonico`). Para cada punto presente dentro de cuadro (`not out_of_frame`), suma `confianza_efectiva(punto)` (reutilizando `preprocessing.confianza_efectiva`, acotado en `[0, 1]`); cualquier punto ausente o con `out_of_frame=True` aporta `0.0`. El puntaje del frame es `suma / 83.0`. En caso de empate exacto, gana el menor `frame_index`.
- **Rationale**: Cumple exactamente la aclaración FR-003, es 100% determinista, no produce divisiones por cero incluso cuando un frame no tiene ningún punto detectado (puntaje `0.0`), y reutiliza `confianza_efectiva` de `preprocessing.py` para mantener coherencia con el resto del pipeline.
- **Alternatives considered**:
  - *Promediar solo sobre los puntos presentes en el JSON*: descartada porque un frame con 1 solo punto de confianza 0.99 superaría a un frame completo con los 83 puntos en 0.95.
  - *Usar solo los 57 puntos del tensor bi-stream (sin `face`)*: descartada porque la especificación aclarada exige promediar sobre los 83 puntos LSEC completos presentes en `dataset_out` (incluyendo rostro).

## 3. Formato visual de entrada/salida y renderizado de gráficos de keypoints

- **Decision**:
  - **Preprocesamiento de imagen**: Leer el frame seleccionado en escala de grises y redimensionarlo a `image_size` (por defecto `224×224`) con `cv2.INTER_AREA`, exactamente igual que `preprocessing.load_image` y `cache.py`, para producir un arreglo `uint8 (1, H, W)` fiel 1:1 a la entrada de `aumentacion.py`.
  - **Imágenes aumentadas**: Guardar el frame preprocesado original (`original_frame.png`) y cada frame aumentado (`<tecnica>_frame.png`) en PNG escala de grises `uint8` (`224×224`).
  - **Gráficos de keypoints**: Usar `matplotlib` con backend no interactivo `Agg` (ya dependencia principal en `pyproject.toml` y usado en `graficos.py`):
    - Para la referencia original (`original_comparacion.png`) y cada técnica con `alcance == "imagen_y_keypoints"` (`<tecnica>_comparacion.png`): figura de 2 paneles lado a lado (`1×2`), panel izquierdo con el frame en escala de grises y panel derecho con los keypoints sobre fondo blanco en coordenadas normalizadas `[0, 1]` con eje Y invertido (`0` arriba, `1` abajo, relación de aspecto `1:1`), diferenciando los 4 grupos anatómicos por color (`pose`, `face`, `left_hand`, `right_hand`), leyenda clara y exclusión visual de puntos `out_of_frame=True` (con conteo informativo en subtítulo).
    - Para técnicas con `alcance == "solo_keypoints"` (`<tecnica>_keypoints.png`): figura de 1 panel sobre fondo blanco con los mismos colores/leyenda y sin frame.
    - Para técnicas con `alcance == "solo_imagen"` (p. ej. `cambio_contraste`): no generar ningún archivo de plot de keypoints; solo `<tecnica>_frame.png`.
- **Rationale**: `matplotlib` + `opencv-python` ya están instalados en `002-modelo-lstm` (cero dependencias nuevas), el backend `Agg` funciona en entornos sin pantalla (CI/headless/Windows) y el tiempo de renderizado de 6–7 imágenes `224×224` + figuras PNG es inferior a 2 segundos (muy por debajo del límite `SC-005` de 10 segundos).
- **Alternatives considered**:
  - *Dibujar plots con OpenCV puro*: descartada porque dificulta leyenda, ejes normalizados `[0, 1]`, títulos legibles y composición limpia lado a lado.
  - *Agregar `Pillow` o `seaborn`*: innecesario; `cv2` + `matplotlib` cubren todo sin aumentar dependencias.

## 4. Modos de entrada y protección de privacidad en salidas

- **Decision**:
  - **Entrada mutuamente excluyente**:
    1. *Modo directo*: `--frames-dir <ruta>` + `--keypoints <ruta.json>` (carga el archivo JSON de keypoints usando el mismo formato de `dataset_out` y valida que cada `frame_index` tenga su imagen correspondiente en `frames_dir`).
    2. *Modo catálogo*: `--dataset-root <ruta>` + `--sample-id <id>` (reutiliza `dataset.discover_samples` con `variant="all"` para localizar la muestra exacta por `sample_id`).
    3. Rechazar con código de salida `EXIT_INVALID` (2) y mensaje en español si faltan argumentos, se mezclan ambos modos o no se encuentra el `sample_id`.
  - **Salida segura por defecto**: Guardar por defecto bajo `002-modelo-lstm/out/augmentation_tester/<sample_id>/` (ruta `out/` ya cubierta por `.gitignore` en la raíz del repositorio) o en `--output-dir` si el usuario lo indica.
- **Rationale**: Cumple `FR-002`, `FR-011`, `FR-012` y la restricción constitucional de privacidad, reutilizando `discover_samples` y `_parsear_grupos` de `dataset.py`.
- **Alternatives considered**:
  - *Inferir automáticamente si el usuario pasó un directorio o un `sample_id` en un solo argumento posicional*: descartada por ambigüedad cuando un `sample_id` coincide con un nombre de carpeta local; flags explícitos mutuamente excluyentes son más claros y testeables.

## 5. Integración con CLI y empaquetado en `002-modelo-lstm`

- **Decision**: Crear el módulo `002-modelo-lstm/src/modelo_lstm/augmentation_tester.py` con soporte para:
  1. Importación programática (`from modelo_lstm.augmentation_tester import ejecutar_prueba_aumentacion, ...`).
  2. Subcomando en la CLI principal: `modelo-lstm augmentation-tester ...` (en `cli.py`).
  3. Ejecución directa como módulo: `python -m modelo_lstm.augmentation_tester ...`.
- **Rationale**: Cumple `FR-001` y permite invocar el módulo tanto desde scripts/pruebas como desde la CLI oficial de `002-modelo-lstm` o directamente con `python -m`.
