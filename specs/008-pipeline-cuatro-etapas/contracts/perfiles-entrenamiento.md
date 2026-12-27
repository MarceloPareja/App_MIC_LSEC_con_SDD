# Contrato de perfiles de entrenamiento CPU/GPU

**Feature**: `008-pipeline-cuatro-etapas`

## Extras instalables

| Perfil | Extra de `pyproject.toml` | Requisito TensorFlow | Plataforma |
|---|---|---|---|
| `cpu` | `entrenamiento-cpu` | `tensorflow>=2.22,<2.23` | Windows y Linux con wheels compatibles |
| `gpu` | `entrenamiento-gpu` | `tensorflow-cuda13[and-cuda]>=2.22.1,<2.23; sys_platform == 'linux'` | Solo Linux con CUDA 13 |

Los archivos de requisitos correspondientes son `requirements/entrenamiento-cpu.in` y `requirements/entrenamiento-gpu.in`, con sus locks versionados `requirements/entrenamiento-cpu.lock` y `requirements/entrenamiento-gpu.lock` generados con `pip-compile --generate-hashes`. Cada perfil fija además Keras y NumPy compatibles con su versión de TensorFlow.

## Aislamiento, locks y legado

- Las dependencias exclusivas de cada etapa se declaran en su extra correspondiente y no en `[project].dependencies`.
- Cada perfil de etapa tiene un `.lock` versionado; la instalación reproducible usa `python -m pip install --require-hashes -r requirements/<perfil>.lock` y después el proyecto editable sin dependencias adicionales. Los `.in` son la fuente de verdad de restricciones.
- El extra `clasificacion` existente queda como legado de las funcionalidades 006/007; no se usa en el flujo 008 ni se combina con `entrenamiento-cpu`/`entrenamiento-gpu`.
- Instalar un extra de etapa no debe instalar dependencias exclusivas de las otras etapas.

## Reglas de instalación

- El entorno de entrenamiento instala exactamente uno de los dos extras; nunca ambos en el mismo venv.
- La combinación de ambos extras debe detectarse y rechazarse con un error explícito antes de entrenar.
- El perfil `cpu` es el valor por defecto y no requiere GPU.
- El perfil `gpu` falla con un error explícito si el sistema no es Linux, si no existe una wheel CUDA 13 compatible o si no hay al menos un dispositivo GPU visible.
- No se permite fallback silencioso de `gpu` a `cpu`.

## Configuración y manifest

La configuración de la etapa (`config/etapas.json`) selecciona `entrenamiento.perfil` con valor `cpu` o `gpu`. La ejecución registra:

- En `configuration.entrenamiento.perfil`: perfil solicitado (`cpu` o `gpu`).
- En `configuration.entrenamiento.perfil_efectivo`: perfil realmente utilizado.
- En `dependencies`: versión efectiva de `tensorflow` (o `tensorflow-cuda13`), `keras`, `numpy` y `cuda` cuando aplique.
- En el paquete exportado: perfil y versiones de TensorFlow/Keras/NumPy/CUDA usadas para trazabilidad; el formato TFLite consumido por inferencia no depende del entorno de entrenamiento.

## Validación

- Instalar `requirements/entrenamiento-cpu.lock` con `--require-hashes` en un venv limpio y verificar que `tensorflow` corresponde al rango CPU y que no se instalan dependencias exclusivas de otras etapas.
- En Linux con CUDA 13, instalar `requirements/entrenamiento-gpu.lock` y verificar que existe una GPU visible; en Windows o sin GPU, verificar el error explícito del perfil GPU.
- Instalar ambos extras en un venv de prueba y verificar que la etapa de entrenamiento los rechaza.
- Ejecutar un entrenamiento sintético corto en cada perfil disponible y comprobar que el manifest registra perfil y versiones efectivas.
