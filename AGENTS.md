# AGENTS.md

## Contexto
- Dos componentes poco conectados: `vision_pipeline/` (Python 3.11–3.13, MediaPipe/TensorFlow/OpenCV) y `android/` (app Kotlin `TraductorLSEC`). El clasificador local `vision_pipeline.clasificacion` es un prototipo CLI aislado; aún no hay integración con la app ni con backend.
- Nombres, comentarios y documentación en **español** (obligatorio por `.specify/memory/constitution.md`).
- Flujo SDD con Spec Kit: cada funcionalidad vive en `specs/NNN-slug/` (`spec.md`, `plan.md`, `tasks.md`, `contracts/`) y usa comandos de `.opencode/commands/`. Mantener trazabilidad entre spec, pruebas y código.

## Comandos y entorno
Ejecutar el pipeline desde `vision_pipeline/`: las rutas de configuración se resuelven relativas al directorio actual (`models/...`, `../dataset` en `config/dataset.json`).

```powershell
cd vision_pipeline
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

pytest                                                   # suite completa; conftest añade src al path
pytest tests/test_dataset_builder.py                     # un archivo
pytest tests/test_clasificacion_datos.py::test_nombre    # una prueba
python -m compileall -q src tests
```

- Pruebas que dependen de TensorFlow/cv2 usan `pytest.importorskip` y se **omiten en silencio** si el intérprete no tiene esas dependencias; comprobar `python -c "import tensorflow"` antes de confiar en una suite verde.
- Entrenamiento/exportación del clasificador requiere un entorno **Python 3.11 aislado** con `pip install -e ".[clasificacion,dev]"` (fija TensorFlow 2.16.1, Keras 3.3.3, NumPy<2). No mezclar ese extra con el entorno principal de desarrollo.
- CLI principal: `python -m vision_pipeline {run,benchmark,validate-config,build-dataset,inspect-dataset}`.
- CLI del clasificador: `python -m vision_pipeline.clasificacion.cli {auditar,particionar,entrenar,exportar,evaluar,inferir,probar-video,multiplicadores}`.
- Los tests de contratos leen esquemas desde `specs/004-filtro-mediapipe/contracts/` y `specs/005-encuadre-video/contracts/` relativos a la raíz del repo; no mover `specs/` ni copiar el paquete fuera del repo.

## Arquitectura: datos que no son obvios
- Punto de entrada y orquestación: `src/vision_pipeline/cli.py`, `pipeline.py`, `geometry.py`, `config.py`. Paquetes: `dataset/` (manifiestos, muestreo, análisis, acondicionamiento, exportación, builder, inspector), `filters/`, `landmarks/`, `render/`, `io/`, `clasificacion/`.
- Filtros: heredar de `VideoFilter`, declarar `name` y decorar con `@register_filter`. `create_filter` importa dinámicamente `filters/<name>.py`; los filtros integrados deben registrarse importándolos en `filters/__init__.py`.
- MediaPipe analiza una copia **sin difuminar** con la misma geometría que la salida; los filtros se aplican antes de dibujar el esqueleto. Sin máscara de persona, el gaussiano no difumina el frame (emite un único warning).
- Los colores del JSON de esqueleto están en **RGB** (se convierten internamente a BGR); los nombres de puntos se validan al cargar.
- El clasificador consume secuencias ya delimitadas de 10–15 keyframes con keypoints Holistic (`pose`, `face`, `left_hand`, `right_hand`); tensor `float32 [1, 10, 450]`, 48 puntos de manos/brazos y 42 de cara/torso. Soporta modos `puntos` y `regiones` y paquetes TFLite separados.
- Los modelos MediaPipe se descargan automáticamente a `models/` en la primera ejecución; sin red deben colocarse manualmente o configurar `auto_download: false` y `mask.provider: "ellipse"`.

## Privacidad, artefactos y Git
- Nunca versionar videos, frames, keypoints, pesos, paquetes `.tflite`, datasets ni salidas. Ya están ignorados: `dataset/`, `dataset_out*/`, `out/`, `vision_pipeline/out/`, `test_videos/*` (salvo `.gitkeep`), `metricas/salidas/`, `models/*.task|*.tflite` y `.venv*`.
- Para pruebas con videos externos usar `test_videos/` (ignorado) y `probar-video`; no tocar `dataset/` ni `dataset_out/`.
- Commits con formato `tipo(alcance): descripción` en imperativo (`feat`, `fix`, `docs`, `refactor`, `test`). Si se elimina o reescribe código, añadir el trailer `Causa: requisito|defecto|refactor` que exige `speckit-metricas`.
- `metricas/sesiones/*.csv` lo generan los hooks de `speckit-metricas`; no editarlos a mano.

## Android
- App Kotlin mínima (`namespace com.traductorLSEC`, `compileSdk 34`, JVM 17) con pruebas JUnit4 en `android/app/src/test/...`. Lógica existente en `ml/LocalModelProcessor.kt`, `ml/InferenceProcessor.kt`, `network/` y `model/EstadoConexion.kt`.
- No hay Gradle wrapper versionado y `android/local.properties` es local/ignorado; compilar con Android Studio o un Gradle/SDK instalados, no asumir `./gradlew`.
