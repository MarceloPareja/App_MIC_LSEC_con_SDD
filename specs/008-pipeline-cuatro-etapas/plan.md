# Implementation Plan: Pipeline local en cuatro etapas aisladas

**Branch**: `008-pipeline-cuatro-etapas` | **Date**: 2026-12-27 | **Spec**: [spec.md](spec.md)

## Summary

Convertir el flujo existente en cuatro comandos operables por separado y cuatro entornos de instalación: extracción, aumentación/particionado, entrenamiento/exportación e inferencia. El entrenamiento ofrece dos perfiles de instalación mutuamente excluyentes (`entrenamiento-cpu` y `entrenamiento-gpu`) para elegir TensorFlow para CPU o para GPU con CUDA 13 según la plataforma. Cada ejecución valida los manifiestos de entrada, escribe artefactos transaccionalmente y genera `manifest.json` en su salida. Se conserva la arquitectura y CLI actuales mediante subcomandos nuevos y adaptadores sobre builder, transformaciones y clasificador existentes.

## Technical Context

**Language/Version**: Python 3.11 (entrenamiento/exportación); Python 3.11–3.13 en otros entornos.
**Primary Dependencies**: NumPy, OpenCV, Pydantic, MediaPipe; Matplotlib para gráficos de aumentación e informes; TensorFlow/Keras con variantes CPU o GPU exclusivamente en entrenamiento; runtime TFLite ligero sin Keras en inferencia.
**Storage**: Artefactos locales bajo `dataset_out/`, `dataset_augmented/`, `out/entrenamiento/` y `out/inferencia/`.
**Testing**: pytest, pruebas unitarias de manifests, integración de etapas con fixtures sintéticos, validación de resolución de perfiles CPU/GPU, regresión de CLI, concurrencia por bloqueo exclusivo y rendimiento de preprocesamiento e inferencia.
**Target Platform**: Windows y Linux con perfil CPU; perfil GPU solo Linux con CUDA 13 y wheels compatibles (`sys_platform == 'linux'`).
**Project Type**: Paquete Python con CLI.
**Performance Goals**: Medir latencia media/p95 y tasa de procesamiento solo en preprocesamiento e inferencia, con condiciones documentadas (equipo, sistema operativo y carga sintética); la latencia p95 no debe superar en más del 20 % la línea base p95 del flujo actual en las mismas condiciones. La latencia media y la tasa son métricas informativas, sin umbral de aceptación. Aumentación y entrenamiento no tienen mediciones de rendimiento obligatorias en esta funcionalidad. Cada etapa evita repetir el trabajo de etapas anteriores.
**Constraints**: Datos de video fuera de Git; contratos 1.0/1.1 actuales; splits agrupados por origen; salidas de reemplazo restringidas a rutas configuradas; perfiles `entrenamiento-cpu` y `entrenamiento-gpu` no combinables en el mismo entorno.
**Scale/Scope**: Cuatro comandos y cuatro entornos; entrenamiento con dos variantes de dependencias (CPU/GPU); cada fase puede ejecutarse y repetirse individualmente.

## Constitution Check

- Español en código, configuración y documentación: PASS.
- Pruebas de contratos y regresión definidas antes de implementación: PASS; cada fase define primero sus pruebas y luego la implementación (T001-T005 antes de T006-T009, y pruebas antes de implementar en cada historia).
- Privacidad y artefactos ignorados por Git: PASS; `.gitignore` incluye `dataset_augmented/`, `dataset_augmented_*/` y `.venv-*/` (T008).
- Arquitectura y trazabilidad: PASS; contratos, diagramas UML de componentes, despliegue y flujos en `diagrams/` y tareas enlazan manifests con etapas y perfiles de entrenamiento.
- Medición de rendimiento: PASS; preprocesamiento e inferencia registran latencia media/p95, tasa informativa y condiciones de evaluación, con línea base y umbral de regresión del 20 % sobre la latencia p95 (T010, T024, T031). Aumentación y entrenamiento quedan explícitamente excluidos de mediciones de rendimiento.

## Phase 0: Research Decisions

- Mantener cuatro entornos instalables por separado (`preprocesamiento`, `aumentacion`, `entrenamiento`, `inferencia`); el entrenamiento se instala mediante uno de dos extras mutuamente excluyentes: `entrenamiento-cpu` o `entrenamiento-gpu`.
- Mover las dependencias exclusivas (TensorFlow, MediaPipe, OpenCV, Matplotlib, etc.) fuera de `[project].dependencies` hacia extras aislados por etapa, de modo que instalar un perfil no arrastre las dependencias de los otros.
- El extra `clasificacion` existente queda como legado de las funcionalidades previas (006/007) y no se usa en el flujo 008; no se elimina ni se mezcla con los nuevos perfiles `entrenamiento-cpu`/`entrenamiento-gpu`.
- Perfil CPU de entrenamiento: `tensorflow>=2.22,<2.23` en `requirements/entrenamiento-cpu.in`, disponible en Windows y Linux con wheels compatibles.
- Perfil GPU de entrenamiento: `tensorflow-cuda13[and-cuda]>=2.22.1,<2.23; sys_platform == 'linux'` en `requirements/entrenamiento-gpu.in`, soportado solo en Linux con CUDA 13.
- Cada perfil fija Keras y NumPy compatibles con su versión de TensorFlow; la configuración efectiva y las versiones instaladas se registran en el manifest. No se instalan ambos extras en el mismo venv.
- Cada perfil de etapa dispone de un archivo `.lock` versionado generado con `pip-compile --generate-hashes` desde su `.in`; la instalación reproducible usa `pip install --require-hashes -r requirements/<perfil>.lock`. Si una plataforma requiere resolución distinta, se versiona un lock específico con sufijo de plataforma; los `.in` son la fuente de verdad de restricciones.
- La selección de perfil (`cpu` o `gpu`) se declara en `config/etapas.json`; un perfil GPU sin plataforma Linux o sin GPU visible falla con error explícito y no hace fallback silencioso a CPU.
- La inferencia usa un runtime TFLite ligero sin Keras ni TensorFlow de entrenamiento; la versión concreta se fija en `requirements/inferencia.in` y su lock asociado, y se valida con el paquete exportado.
- Aumentación de puntos se implementa con NumPy y operaciones geométricas existentes; Matplotlib queda exclusiva de `aumentacion` y `entrenamiento`.
- Cada etapa escribe en un directorio temporal hermano, valida el resultado y solo entonces reemplaza la salida configurada; si falla o se interrumpe, la salida anterior permanece intacta. Solo se permiten las cuatro salidas configuradas.
- Cada etapa adquiere un bloqueo exclusivo mediante archivo hermano `<salida>.lock` con creación atómica antes de escribir; si otra ejecución ya lo posee, se rechaza con error explícito sin tocar la salida ni el manifest. El bloqueo se libera al terminar y un lock huérfano se documenta para recuperación manual.
- El manifest es JSON versión 1.0, con estado `en_progreso`, `completado`, `fallido` o `incompleto`; las entradas/salidas llevan `path` relativo, `kind` y `sha256` obligatorio (hash determinista del árbol para directorios/datasets); `finished_at` y `error` se validan condicionalmente al estado y la escritura final es atómica.
- Preprocesamiento e inferencia registran en el manifest `rendimiento` con latencia media/p95, tasa por unidad (informativa) y condiciones de evaluación; la latencia p95 no debe superar en más del 20 % la línea base p95 del flujo actual en las mismas condiciones. Aumentación y entrenamiento no registran ni se evalúan por rendimiento en esta funcionalidad.
- Agrupar splits por hash y `origin_id`/video fuente; las variantes aumentadas se generan solo para el split de entrenamiento y validación/prueba conservan únicamente la variante original.
- Mantener una sola estrategia activa en extracción. La configuración selecciona una estrategia de `dataset.json`; no se generan las otras variantes históricas.
- Reanudación: una ejecución interrumpida pasa a `incompleto` y no se reutiliza parcialmente; para continuar se libera el bloqueo si quedó huérfano y se relanza la etapa completa conservando la salida anterior hasta validar la nueva pasada.

## Phase 1: Design

### Perfiles de entrenamiento

| Perfil | Extra | Dependencia TensorFlow | Plataforma |
|---|---|---|---|
| `cpu` | `entrenamiento-cpu` | `tensorflow>=2.22,<2.23` | Windows y Linux con wheels compatibles |
| `gpu` | `entrenamiento-gpu` | `tensorflow-cuda13[and-cuda]>=2.22.1,<2.23; sys_platform == 'linux'` | Solo Linux con CUDA 13 |

Reglas del contrato:

- Instalar exactamente uno de los dos extras en el entorno de entrenamiento; la combinación de ambos debe rechazarse.
- El perfil `gpu` exige Linux, dependencia CUDA 13 y al menos un dispositivo GPU visible; si falta alguno, la etapa falla con mensaje accionable.
- El perfil `cpu` es el valor por defecto y funciona sin GPU.
- El manifest y el paquete exportado registran perfil, versión efectiva de TensorFlow, Keras, NumPy y CUDA cuando aplique.
- Archivos lock por perfil: `requirements/preprocesamiento.lock`, `requirements/aumentacion.lock`, `requirements/entrenamiento-cpu.lock`, `requirements/entrenamiento-gpu.lock` y `requirements/inferencia.lock`.
- La exportación a TFLite debe validarse con la versión de TensorFlow del perfil activo y resolverse o mitigarse en Windows antes de dar la etapa por completa (T023); si el bloqueo persiste, debe acotarse el alcance/plataforma en la especificación sin publicar paquetes parciales.

### Mapeo canónico etapa, comando y manifest

| Etapa | Comando | `stage` del manifest | Salida configurada | Extra(s) |
|---|---|---|---|---|
| Preprocesamiento y extracción | `etapa extraer` | `preprocesamiento` | `dataset_out` | `preprocesamiento` |
| Aumentación y particionado | `etapa aumentar` | `aumentacion` | `dataset_augmented` | `aumentacion` |
| Entrenamiento y exportación | `etapa entrenar` | `entrenamiento` | `out/entrenamiento` | `entrenamiento-cpu` o `entrenamiento-gpu` |
| Inferencia de videos externos | `etapa inferir` | `inferencia` | `out/inferencia` | `inferencia` |

«Reemplazo transaccional» sustituye al término «limpieza» para todas las etapas.

### Manifest, bloqueo y rendimiento

- Entradas y salidas del manifest: `{path, kind, sha256, count?}` con `path` relativo normalizado (sin unidad Windows, `:`, `\`, `//`, `..`, `.` ni barra final), `kind` en `archivo|directorio|video|dataset|paquete|manifest` y `sha256` de 64 hex minúsculas obligatorio; en directorios/datasets es el hash del árbol ordenado.
- Estados e invariantes: `en_progreso` exige `finished_at=null` y `error=null`; `completado` exige `finished_at` fecha-hora y `error=null`; `fallido` e `incompleto` exigen `finished_at` fecha-hora y `error={code,message}`.
- Bloqueo exclusivo: archivo hermano `<salida>.lock` creado atómicamente; si existe, la segunda ejecución falla con error `salida_en_uso` sin modificar salida ni manifest.
- Rendimiento: solo preprocesamiento e inferencia completados requieren `rendimiento` en el manifest con `unidad`, `latencia_ms_media`, `latencia_ms_p95`, `tasa_unidad_s` (informativa) y `condiciones` (`equipo`, `sistema_operativo`, `descripcion_carga`); el umbral del 20 % se evalúa sobre `latencia_ms_p95`.

### Diagramas UML

Los diagramas vigentes se mantienen en `specs/008-pipeline-cuatro-etapas/diagrams/` y forman parte del diseño antes de implementar:

- `diagrams/componentes.puml`: componentes de las cuatro etapas, adaptadores existentes, perfiles CPU/GPU y artefactos.
- `diagrams/despliegue.puml`: entornos aislados, perfiles de entrenamiento CPU/GPU y carpetas de salida locales.
- `diagrams/flujos.puml`: flujo entre etapas, validación de manifests, reemplazo transaccional y aumento solo en entrenamiento.

### Project Structure

```text
vision_pipeline/
├── pyproject.toml
├── config/
│   └── etapas.json
├── requirements/
│   ├── preprocesamiento.in
│   ├── preprocesamiento.lock
│   ├── aumentacion.in
│   ├── aumentacion.lock
│   ├── entrenamiento-cpu.in
│   ├── entrenamiento-cpu.lock
│   ├── entrenamiento-gpu.in
│   ├── entrenamiento-gpu.lock
│   ├── inferencia.in
│   └── inferencia.lock
├── src/vision_pipeline/
│   ├── etapas/
│   │   ├── configuracion.py
│   │   ├── manifests.py
│   │   ├── bloqueo.py
│   │   ├── preprocesamiento.py
│   │   ├── aumentacion.py
│   │   ├── particiones.py
│   │   ├── graficos.py
│   │   ├── entrenamiento.py
│   │   └── inferencia.py
│   └── cli.py
└── tests/
    ├── test_etapas_manifests.py
    ├── test_etapas_contratos.py
    ├── test_etapas_entornos.py
    ├── test_etapas_cli.py
    ├── test_etapa_preprocesamiento.py
    ├── test_etapa_aumentacion.py
    ├── test_etapa_entrenamiento.py
    ├── test_etapas_entrenamiento_perfiles.py
    ├── test_etapa_inferencia.py
    └── test_etapas_e2e.py
```

**Structure Decision**: Añadir un paquete de orquestación por etapas que reutiliza `DatasetBuilder`, `flujo_entrenamiento`, las transformaciones (`flujos/aumentacion.py`), las particiones existentes (`clasificacion/particiones.py`) y `video_externo`; no duplicar procesamiento ni cambiar contratos existentes de forma incompatible. Los perfiles CPU/GPU y sus locks se resuelven en `pyproject.toml`, `requirements/*.in`, `requirements/*.lock`, `config/etapas.json` y la validación de `etapas/entrenamiento.py`, con contrato documentado en `contracts/perfiles-entrenamiento.md`. El bloqueo exclusivo por salida se implementa en `etapas/bloqueo.py`. El extra `clasificacion` queda como legado y no se usa en 008.

## Risks

- El conversor TFLite actualmente aborta nativamente en el entorno Windows observado; T023 debe implementar una corrección o workaround para Windows y los perfiles CPU/GPU, o documentar y acotar la limitación en la especificación; la etapa nunca debe publicar un paquete parcial.
- El código de gráficos actual falla en dos pruebas por discrepancia entre clases/ticks; la nueva función de visualización debe fijar ticks desde sus etiquetas y corregir la ruta existente si comparte helper.
- TensorFlow 2.22, Keras y NumPy deben validarse por perfil y plataforma; la restricción histórica de NumPy `<2` de TensorFlow 2.16.1 no debe asumirse sin comprobación con los nuevos rangos.
- El perfil GPU depende de wheels Linux con CUDA 13; Windows y otras plataformas deben usar el perfil CPU o fallar explícitamente.
- La instalación combinada de `entrenamiento-cpu` y `entrenamiento-gpu` puede producir conflictos de paquetes; debe detectarse y rechazarse antes de entrenar.
- Reemplazo de carpetas puede destruir trabajo previo; la ruta debe validarse y el reemplazo debe limitarse a las cuatro salidas documentadas.
