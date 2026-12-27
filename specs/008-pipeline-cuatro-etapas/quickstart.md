# Validación manual por etapas

Desde `vision_pipeline/`, crear cuatro entornos Python. Instalar cada perfil en un entorno limpio, sin combinar extras:

```powershell
py -3.11 -m venv .venv-preprocesamiento
py -3.11 -m venv .venv-aumentacion
py -3.11 -m venv .venv-entrenamiento-cpu
# En Linux con CUDA 13 también puede crearse .venv-entrenamiento-gpu
py -3.11 -m venv .venv-inferencia
```

Cada perfil tiene un archivo lock versionado en `requirements/<perfil>.lock` generado con `pip-compile --generate-hashes` desde su `.in`. Instalar de forma reproducible con el lock y después el proyecto editable sin dependencias adicionales:

```powershell
python -m pip install --require-hashes -r requirements/preprocesamiento.lock
python -m pip install -e . --no-deps
# Análogamente: aumentacion.lock, inferencia.lock
```

Para instalar cada perfil en un entorno temporal limpio, ejecutar el arranque del CLI y comprobar que no aparezcan dependencias exclusivas de otras etapas:

```powershell
python scripts/verificar_entornos.py
# O verificar un perfil específico:
python scripts/verificar_entornos.py --perfil inferencia
```

El verificador procesa preprocesamiento, aumentación, entrenamiento CPU e inferencia en Windows; añade entrenamiento GPU solo en Linux. Cada venv vive en una carpeta temporal y se elimina al terminar. MediaPipe declara Matplotlib como dependencia transitiva, por lo que los locks de preprocesamiento e inferencia también lo instalan; esos entornos siguen excluyendo TensorFlow/Keras de entrenamiento.

Para entrenamiento, instalar exactamente uno de los perfiles:

```powershell
# Perfil CPU (Windows o Linux)
python -m pip install --require-hashes -r requirements/entrenamiento-cpu.lock
python -m pip install -e . --no-deps
# Perfil GPU (solo Linux con CUDA 13)
python -m pip install --require-hashes -r requirements/entrenamiento-gpu.lock
python -m pip install -e . --no-deps
```

No instalar `entrenamiento-cpu` y `entrenamiento-gpu` en el mismo entorno. Elegir el perfil en `config/etapas.json` (`entrenamiento.perfil`: `cpu` o `gpu`). El perfil GPU debe comprobar que existe una GPU visible; si no la hay, la etapa debe fallar con error explícito. El extra `clasificacion` queda como legado de funcionalidades previas y no se usa en el flujo 008.

```powershell
python -m vision_pipeline etapa extraer --config config/etapas.json
python -m vision_pipeline etapa aumentar --config config/etapas.json
python -m vision_pipeline etapa entrenar --config config/etapas.json
python -m vision_pipeline etapa inferir --config config/etapas.json --video test_videos/ejemplo.mp4
```

Mapeo canónico: `extraer` → `preprocesamiento` → `dataset_out`; `aumentar` → `aumentacion` → `dataset_augmented`; `entrenar` → `entrenamiento` → `out/entrenamiento`; `inferir` → `inferencia` → `out/inferencia`. «Reemplazo transaccional» sustituye al término «limpieza».

Verificar después de cada comando el `manifest.json`, estado `completado`, entradas/salidas con `path`, `kind` y `sha256`, y en entrenamiento el perfil y las versiones efectivas de TensorFlow/Keras/NumPy/CUDA. Confirmar que la extracción reemplazó `dataset_out` solo tras validar la nueva pasada (ante fallo se conserva la salida anterior), que la aumentación generó las tres carpetas de splits y gráficos cartesianos con variantes aumentadas solo en entrenamiento, que entrenamiento dejó modelo/informe/gráficas y que inferencia usó el runtime TFLite ligero y registró el video y el hash del modelo sin cambiar las salidas anteriores.

## Reemplazo, reanudación y concurrencia

- Para **reemplazar** una salida, corregir la causa y relanzar la etapa: se genera en un directorio temporal hermano, se valida y solo al final se sustituye la salida configurada.
- Una ejecución **interrumpida** queda como `incompleto` (o `en_progreso` huérfano si no pudo cerrarse) y no se reutiliza parcialmente. Para **reanudar**, liberar manualmente el lock huérfano `<salida>.lock` si existe y relanzar la etapa completa; la salida anterior permanece intacta hasta validar la nueva pasada.
- Si hay otra ejecución activa sobre la misma salida, el bloqueo exclusivo hace fallar la segunda con error `salida_en_uso` sin modificar la salida ni el manifest existente.

## Transferencia entre etapas y entornos

1. Copiar el paquete exportado y su `manifest.json` al entorno de inferencia sin incluir directorios de entrenamiento ni credenciales.
2. Verificar que el manifest esté `completado`, que los hashes SHA-256 coincidan y que el paquete declare un contrato compatible.
3. Ejecutar inferencia en un entorno limpio con solo `inferencia.lock` y confirmar que el manifest registra modelo, video, configuración y resultado.

## Rendimiento

Solo preprocesamiento e inferencia tienen medición de rendimiento obligatoria. Ejecutar cada etapa sobre el fixture sintético en las mismas condiciones (equipo, sistema operativo y carga) en que se midió la línea base del flujo actual; verificar en el manifest `rendimiento` con `unidad`, `latencia_ms_media`, `latencia_ms_p95`, `tasa_unidad_s` y `condiciones`. La latencia p95 no debe superar en más del 20 % la línea base p95; la latencia media y la tasa son métricas informativas sin umbral. Aumentación y entrenamiento no requieren esta medición.

### Estado de verificación de implementación

- La suite focalizada terminó con **87 pruebas aprobadas** en `.venv-clasificacion` (Python 3.11.9): contratos, CLI, perfiles, preprocesamiento, aumentación, entrenamiento, inferencia y regresión de `flujo-cli`.
- Esa máquina tiene TensorFlow **2.16.1**, Keras **3.3.3**, NumPy **1.26.4** y `ai-edge-litert` **2.5.0**. No coincide con el lock CPU/GPU de 008 (TensorFlow 2.22.x y Keras 3.11.x), así que el resultado no acredita la exportación con los perfiles nuevos. La sesión referenciada registró un aborto nativo del conversor TFLite con TensorFlow 2.16.1/Keras 3.3.3.
- Se instaló desde cero en Windows con Python 3.11 el lock de cada perfil de etapa (preprocesamiento, aumentación, entrenamiento CPU e inferencia); los cuatro arrancaron `python -m vision_pipeline etapa --help` y pasaron el chequeo de dependencias exclusivas. TensorFlow CPU instalado fue 2.22.1, Keras 3.16.0 y NumPy 2.1.3.
- En esos entornos se convirtieron modelos sintéticos `puntos` y `regiones` con TensorFlow 2.22.1 y ambos paquetes se validaron y cargaron con `ai-edge-litert` 2.5.0. Esto verifica la ruta CPU en Windows; no demuestra el perfil GPU.
- La salida de entrenamiento se construye en un temporal y solo se sustituye después de que el exportador finalice; las pruebas de fallo confirman que no queda un paquete parcial publicado.
- La máquina expone una RTX 5060 con driver CUDA UMD 13.4, pero el perfil GPU está limitado a Linux y WSL devuelve `E_ACCESSDENIED`; no hay un entorno Linux ejecutable para instalar y validar ese lock. T032 sigue pendiente para el perfil GPU. T033 sigue pendiente para probar la etapa completa de inferencia con video real/sintético y sus fallos transaccionales; la validación de carga LiteRT por sí sola no cubre ese recorrido.
- No existe una medición de línea base reproducible de inferencia sobre el mismo fixture/equipo. Por ello no se declara cumplida la regla p95 ≤ línea base × 1.20; T035 queda pendiente. La inferencia calcula media y p95 a partir de latencias individuales por video y registra equipo, sistema operativo y carga.
