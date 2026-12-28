# Research: Mediapipe tester (`009-mediapipe-tester`)

**Fecha**: 2026-12-28  
**Rama / Funcionalidad**: `009-mediapipe-tester`

## 1. Auditoría de submódulos y archivos aislados del flujo de entrenamiento

### Decision
Reutilizar los componentes de infraestructura compartidos (`capture.py`, `metrics.py`, `records.py`, `io/frame_writer.py`, `dataset/config.py`, `dataset/conditioning.py`, `landmarks/`, `render/skeleton.py` y los submodelos base de `config.py`) dentro del nuevo submódulo `vision_pipeline/mediapipe_tester/`, **retirar** `SkeletonRefConfig`, `AppConfig`, `OutputConfig`, `RuntimeConfig` y `load_config` de `config.py`, y **eliminar** los submódulos, scripts y configuraciones heredadas que operaban completamente aislados del entrenamiento (`config/app.json`, `config/app_holistic.json`, `pipeline.py`, `io/jsonl_writer.py`, `benchmarks/benchmark_pipeline.py` y los subcomandos CLI `run` y `benchmark`).

### Rationale
- `config/app.json` y `config/app_holistic.json` duplicaban configuración de MediaPipe, encuadre, máscara y filtros con parámetros divergentes respecto a `config/dataset.json` (por ejemplo, `mask.provider: "selfie_segmenter"` en vez de `"pose_bbox"`, ausencia de umbrales de confianza de `dataset.json`, y `backend: "tensorflow"` en `app_holistic.json`).
- `pipeline.py` (`VideoPipeline`), `cli.py` (`run`, `benchmark`), `benchmarks/benchmark_pipeline.py` y `SkeletonRefConfig` (en `config.py`) dependían exclusivamente de `app.json` y no estaban conectados al flujo principal de entrenamiento (`config/dataset.json` → `config/etapas.json`).
- En contraste, `benchmarks/benchmark_dataset.py` sí consume `DatasetConfig` y `DatasetBuilder`, y `clasificacion/rendimiento.py` mide la inferencia del clasificador entrenado; ambos permanecen conectados al flujo principal y se conservan.
- `records.py` (y `test_records.py`) se **conservan** porque `dataset/analyzer.py` importa directamente `WorldPoint` desde `records.py` y preserva el contrato `FrameRecord` `"1.0"` sin introducir migraciones innecesarias; solo se elimina `io/jsonl_writer.py` (usado únicamente por `pipeline.py`).

### Alternatives considered
- **Conservar `pipeline.py`, `app.json` y `run`/`benchmark` en paralelo**: rechazado porque contradice la directriz de eliminar submódulos de prueba/benchmarking aislados del entrenamiento y mantiene configuración duplicada propensa a divergencia.
- **Adaptar `VideoPipeline` para aceptar `DatasetConfig`**: rechazado porque `VideoPipeline` está acoplado a escritura JSONL, `FrameRecord`, extracción de keyframes (`output.frames="keyframes"`) y `OutputConfig`/`RuntimeConfig` ajenos a `dataset.json`; un submódulo dedicado `mediapipe_tester` reutilizando los bloques base resulta más limpio, legible en español y estrictamente acotado a la especificación.

---

## 2. Lectura selectiva de la configuración del dataset sin acoplar muestreo ni aumentación

### Decision
Cargar `config/dataset.json` (o una ruta alternativa indicada con `--config`) mediante un cargador dedicado `cargar_configuracion_extraccion(ruta)` que valida únicamente las secciones `landmarks`, `crop`, `mask`, `mirror` y `filters`, ignorando explícitamente `dataset`, `sampling`, `face` y `debug`, y verificando que `landmarks.enabled` sea `true` y `landmarks.model == "holistic"`.

### Rationale
- Cumple `FR-002` y `FR-003`: si un entorno de prueba no tiene el directorio `../dataset` en disco o incluye secciones de muestreo/aumentación, Mediapipe tester no falla ni intenta ejecutar esas etapas.
- Reutiliza los mismos modelos Pydantic (`LandmarksConfig`, `CropConfig`, `MaskConfig`, `FilterConfig`) que `dataset/config.py`, garantizando validación idéntica sin duplicar reglas ni esquemas (`SC-003`).

### Alternatives considered
- **Usar `load_dataset_config()` directamente sin capa de extracción**: parcialmente válido, pero `DatasetConfig` exige `extra="forbid"` y valida campos de `sampling` y `dataset` que Mediapipe tester debe poder ignorar si se prueba una configuración parcial enfocada en extracción de keypoints. El cargador dedicado acepta un `dataset.json` completo (ignorando `dataset`/`sampling`/`debug`/`face`) y también un JSON mínimo con `landmarks` + `crop` + `mask` + `filters`.

---

## 3. Orden de procesamiento y geometría fiel por modo (cámara vs. video grabado)

### Decision
Aplicar el siguiente flujo por fotograma:
1. **Orientación, espejado y encuadre (`crop`)**: normalizar rotación (en video grabado mediante `read_rotation`) + `mirror` + transformación de encuadre (`crop` / adaptativo igual que `VideoConditioner`) obteniendo `fotograma_base` con `crop.output_size` **sin difuminar ni filtrar**.
2. **Extracción de keypoints**: redimensionar `fotograma_base` a `landmarks.analysis_size`, ejecutar `MediaPipeLandmarker(config.landmarks)` y suavizar con `LandmarkSmoother(config.landmarks.smoothing)`.
3. **Bifurcación por modo**:
   - **Cámara en vivo**: proyectar el esqueleto (`SkeletonRenderer` con `config/skeleton/holistic_lsec.json` por defecto o `--esqueleto`) directamente sobre `fotograma_base` y mostrar en ventana en tiempo real hasta que el usuario pulse `q` o cierre la ventana.
   - **Video grabado**: calcular la máscara de persona (`create_mask_provider(config.mask)` reutilizando los keypoints recién extraídos) y aplicar la cadena de filtros habilitados (`build_filter_chain(config.filters)`: `gaussian`, `saturation`, `grayscale`, `focus`) sobre `fotograma_base`, proyectar el esqueleto encima y escribir el fotograma con `VideoFrameWriter`.

### Rationale
- Garantiza `FR-004`, `FR-005` y `FR-006`: en ambos modos MediaPipe analiza exactamente la misma geometría sin difuminación destructiva; en cámara en vivo el usuario observa baja latencia (≥15 FPS, `SC-002`) con el encuadre exacto del dataset; en video grabado obtiene el video procesado con todos los filtros habilitados y el esqueleto encima.
- Reutiliza `FrameSource` (`drop_policy="oldest"` en cámara para baja latencia y `"block"` en archivo para no perder ningún fotograma, cumpliendo `SC-001`).

### Alternatives considered
- **Aplicar filtros también en cámara en vivo**: descartado por especificación (`FR-004`) y por impacto en latencia en tiempo real.
- **Usar encuadre nativo en cámara en vivo**: descartado en aclaración `Session 2026-12-28` Q2 (opción A).

---

## 4. Resolución de ruta de salida y protección contra sobrescritura

### Decision
En modo video grabado:
- Si `--salida` no se especifica, generar automáticamente `out/mediapipe_tester/<nombre_video>_procesado.mp4` relativo al directorio de trabajo (bajo `out/`, ya excluido en `.gitignore`).
- Resolver rutas absolutas con `Path.resolve()` y rechazar con error claro en español si la ruta de salida coincide con el video de entrada (`FR-008`) o apunta dentro de los directorios configurados del dataset (`dataset/`, `dataset_out/`, `dataset_augmented/`).
- Escribir sobre archivo temporal o limpiar salida incompleta si falla al inicio para no dejar archivos corruptos (`SC-004`).

### Rationale
- Cumple `FR-005`, `FR-008`, `FR-011` y la aclaración Q4 (`Session 2026-12-28`).

---

## 5. Estrategia de entorno virtual y dependencias (`.venv` general vs. `.venv-preprocesamiento`)

### Decision
**No crear un `.venv` propio ni un nuevo extra/lock para `mediapipe_tester`.** El submódulo reutiliza exactamente las dependencias del perfil `preprocesamiento` (`numpy>=1.26,<3.0`, `pydantic>=2.6,<3.0`, `opencv-contrib-python>=4.9,<5.0`, `mediapipe>=0.10.14,<2.0`):
1. **Entorno operativo recomendado**: `.venv-preprocesamiento` (instalado con `requirements/preprocesamiento.lock` + `pip install --no-deps -e .`), ya existente en la arquitectura de cuatro entornos aislados de la funcionalidad 008.
2. **Integración en el `.venv` general de `vision_pipeline/`**: totalmente viable sin conflictos instalando `pip install -e ".[preprocesamiento,dev]"` en `.venv`, siempre que **no** se mezclen en ese mismo entorno los extras `entrenamiento-cpu`, `entrenamiento-gpu` ni `clasificacion`.
3. **Degradación controlada ante dependencias ausentes**: si `mediapipe-tester` se invoca desde un entorno sin `mediapipe` o `cv2` (por ejemplo, `.venv` instalado solo con `.[dev]`, `.venv-aumentacion` o `.venv-entrenamiento`), debe detenerse antes de procesar devolviendo código `2` y un mensaje claro en español indicando activar `.venv-preprocesamiento` o instalar `pip install -e ".[preprocesamiento,dev]"`.

### Rationale
- En `vision_pipeline/pyproject.toml`, las dependencias base (`dependencies`) contienen únicamente `numpy` y `pydantic`; un `.venv` general instalado solo con `pip install -e ".[dev]"` no incluye `mediapipe` ni `opencv-contrib-python` (solo permite correr pruebas unitarias con dobles/fakes).
- Las dependencias reales de `mediapipe_tester` coinciden **100 %** con `requirements/preprocesamiento.in` / `requirements/preprocesamiento.lock` (verificado en `.venv-preprocesamiento`: `numpy 2.4.6`, `pydantic 2.14.4`, `opencv-contrib-python 4.14.0.94`, `mediapipe 1.5.0`), incluyendo soporte HighGUI de OpenCV para `cv2.imshow` en modo cámara en vivo.
- El conflicto real de dependencias del repositorio ocurre únicamente con los perfiles de entrenamiento (`entrenamiento-cpu`/`entrenamiento-gpu` fijan `tensorflow>=2.22` + `numpy<2.2`; `clasificacion` legado fija `tensorflow==2.16.1` + `numpy<2.0`), donde `scripts/verificar_entornos.py` prohíbe explícitamente `mediapipe` y `cv2`. En cambio, `preprocesamiento` + `dev` no presentan conflictos entre sí.
- Usar `.venv-preprocesamiento` como entorno principal garantiza **paridad bit-a-bit de versiones de MediaPipe y OpenCV** con la Etapa 1 (`etapa extraer` / `build-dataset`) y evita proliferar un quinto entorno virtual.

### Alternatives considered
- **Crear un `.venv-mediapipe-tester` y un `requirements/mediapipe-tester.lock` dedicado**: descartado porque duplicaría exactamente `requirements/preprocesamiento.lock` sin añadir ninguna dependencia nueva y aumentaría el costo de mantenimiento.
- **Mover `mediapipe` y `opencv-contrib-python` a `dependencies` base de `pyproject.toml`**: descartado porque rompería el aislamiento verificado por `scripts/verificar_entornos.py`, contaminando `.venv-aumentacion`, `.venv-entrenamiento-cpu` y `.venv-entrenamiento-gpu` con `mediapipe` y `cv2` (dependencias explícitamente prohibidas en esos perfiles).
- **Acoplar `mediapipe_tester` a `.venv-entrenamiento` o `.venv-clasificacion`**: descartado por incompatibilidad de `numpy` y prohibición explícita de `mediapipe`/`cv2` en esos entornos.
