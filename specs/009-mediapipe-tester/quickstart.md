# Quickstart de validación: Mediapipe tester (`009-mediapipe-tester`)

## Prerrequisitos y entorno virtual

`mediapipe-tester` **no requiere un `.venv` propio**: usa exactamente las dependencias del perfil `preprocesamiento` (`numpy`, `pydantic`, `opencv-contrib-python`, `mediapipe`).

Ejecutar todos los comandos desde `vision_pipeline/` eligiendo una de las dos opciones compatibles:

### Opción A (recomendada): entorno aislado `.venv-preprocesamiento`
Garantiza paridad exacta de versiones con la etapa de extracción del dataset (`requirements/preprocesamiento.lock`) y evita conflictos con TensorFlow:

```powershell
cd vision_pipeline
.\.venv-preprocesamiento\Scripts\Activate.ps1
```

*(Si aún no existe, créalo con `py -3.11 -m venv .venv-preprocesamiento`, instala `python -m pip install --require-hashes -r requirements/preprocesamiento.lock` y luego `python -m pip install --no-deps -e .`.)*

### Opción B: entorno general `.venv` con extra `preprocesamiento`
Compatible sin conflictos con `[dev]`, siempre que **no** se instalen `entrenamiento-cpu`, `entrenamiento-gpu` ni `clasificacion` en el mismo `.venv`:

```powershell
cd vision_pipeline
.\.venv\Scripts\Activate.ps1
pip install -e ".[preprocesamiento,dev]"
```

> **Nota**: Un `.venv` instalado únicamente con `pip install -e ".[dev]"` solo instala `numpy` y `pydantic` (dependencias base de `pyproject.toml`), por lo que únicamente sirve para ejecutar pruebas con dobles/fakes y devolverá error controlado al invocar `mediapipe-tester` con video o cámara real.

Asegurarse de contar con:
- `config/dataset.json` (configuración principal del dataset de entrenamiento).
- `config/skeleton/holistic_lsec.json` (definición por defecto del esqueleto).
- Modelo `models/holistic_landmarker.task` (descargado automáticamente si `auto_download: true` o colocado manualmente si no hay red).
- Un video de prueba autorizado en `../test_videos/` (ignorado por Git).

## Escenario 1 — Video grabado con configuración del dataset (US1, SC-001)

```powershell
python -m vision_pipeline mediapipe-tester --video ../test_videos/muestra.mp4
```

**Resultado esperado**:
- Se genera automáticamente `out/mediapipe_tester/muestra_procesado.mp4` (fuera del control de versiones).
- El video procesado aplica todos los filtros habilitados en `config/dataset.json` (`gaussian`, `saturation`, `grayscale`, `focus`) y proyecta el esqueleto Holistic sobre cada fotograma.
- La cantidad de fotogramas procesados coincide con la entrada (sin muestreo de keyframes ni aumentación).
- Los directorios `../dataset` y `../dataset_out` no se crean ni se modifican.

## Escenario 2 — Cámara en vivo (US2, SC-002)

```powershell
python -m vision_pipeline mediapipe-tester --camara 0
```

**Resultado esperado**:
- Se abre la ventana en vivo en menos de 5 segundos mostrando el flujo de la cámara con el encuadre y espejado de `config/dataset.json` y el esqueleto Holistic proyectado.
- No se aplican los filtros de aclaración del modo video ni se escribe ningún archivo de video.
- Al pulsar `q` se cierra la ventana y se libera la cámara limpiamente.

## Escenario 3 — Validación de errores y configuración compartida (US3, SC-003, SC-004)

```powershell
# Video inexistente -> código 2 y mensaje en español
python -m vision_pipeline mediapipe-tester --video ../test_videos/no_existe.mp4

# Intento de sobrescribir la entrada -> código 2 y mensaje en español
python -m vision_pipeline mediapipe-tester --video ../test_videos/muestra.mp4 --salida ../test_videos/muestra.mp4

# Validar configuración principal del dataset
python -m vision_pipeline validate-config --config config/dataset.json
```

## Escenario 4 — Verificación automatizada y regresión (SC-005)

```powershell
python -m compileall -q src tests
pytest
```

**Resultado esperado**:
- Compilación sin errores.
- Pruebas nuevas de `mediapipe_tester` y suite completa de regresión en verde.
