# Investigación: pipeline local en cuatro etapas aisladas

**Feature**: `008-pipeline-cuatro-etapas` | **Fecha**: 2026-12-27

## Decisiones resueltas

### Perfiles de TensorFlow para entrenamiento (CPU/GPU)

- **Decisión**: exponer dos extras mutuamente excluyentes para el entorno de entrenamiento:
  - `entrenamiento-cpu`: `tensorflow>=2.22,<2.23`, disponible en Windows y Linux con wheels compatibles.
  - `entrenamiento-gpu`: `tensorflow-cuda13[and-cuda]>=2.22.1,<2.23; sys_platform == 'linux'`, soportado solo en Linux con CUDA 13.
- **Motivo**: permite elegir el build de TensorFlow adecuado sin mezclar dependencias GPU y CPU ni afectar los otros tres entornos; el marcador de plataforma evita instalar wheels CUDA en sistemas no soportados.
- **Alternativas consideradas**:
  - Un único extra con TensorFlow CPU y GPU simultáneos: provoca conflictos de paquetes y resolución de dependencias no reproducible.
  - Usar solo CPU: descarta aceleración GPU en Linux para entrenamiento.
  - Dejar la elección fuera de los extras: obliga a instalaciones manuales no reproducibles.
- **Reglas**: instalar exactamente un perfil en el venv de entrenamiento; rechazar la combinación de ambos; el perfil `gpu` falla explícitamente fuera de Linux o si no detecta GPU; el perfil `cpu` es el valor por defecto.
- **Trazabilidad**: el manifest registra perfil, versión efectiva de TensorFlow, Keras, NumPy y CUDA cuando aplique; el paquete exportado conserva esas versiones para auditoría.
- **Dependencias aisladas**: las dependencias exclusivas salen de `[project].dependencies` hacia extras por etapa para que instalar un perfil no arrastre dependencias de las otras etapas.
- **Locks**: cada perfil tiene `requirements/<perfil>.lock` versionado generado con `pip-compile --generate-hashes`; la instalación reproducible usa `pip install --require-hashes -r requirements/<perfil>.lock`. Los archivos son `preprocesamiento.lock`, `aumentacion.lock`, `entrenamiento-cpu.lock`, `entrenamiento-gpu.lock` e `inferencia.lock`; si una plataforma necesita resolución distinta, se versiona un lock con sufijo de plataforma. Los `.in` son la fuente de verdad de restricciones.
- **Legado**: el extra `clasificacion` existente se conserva como legado de las funcionalidades 006/007 y no se usa ni se mezcla con el flujo 008, que solo reconoce `entrenamiento-cpu` y `entrenamiento-gpu`.

### Runtime de inferencia

- **Decisión**: usar un runtime TFLite ligero sin Keras ni TensorFlow de entrenamiento en el entorno de inferencia (`requirements/inferencia.in`).
- **Motivo**: FR-009 y SC-006 exigen cargar el paquete exportado y procesar videos externos sin el entorno de entrenamiento; además reduce el tamaño y los conflictos del entorno de inferencia.
- **Alternativas consideradas**:
  - Instalar TensorFlow y Keras en inferencia: contradice el aislamiento ligero y duplica dependencias pesadas.
  - Usar el entorno de entrenamiento para inferir: incumple la separación de entornos.
- **Pendiente de fijación**: la versión exacta del runtime TFLite compatible se fija en `requirements/inferencia.in` y se valida con el paquete TFLite exportado.

### Compatibilidad de exportación TFLite

- **Decisión**: validar la exportación TFLite con la versión de TensorFlow del perfil activo y resolver o mitigar el aborto del conversor en Windows (T023) antes de dar la etapa por completa; si persiste el bloqueo, acotar plataforma/alcance en la especificación. Nunca se publica un paquete parcial.
- **Motivo**: el plan anterior detectó abortos nativos del conversor en Windows; el perfil CPU/GPU cambia la versión de TensorFlow y puede cambiar el comportamiento del conversor; FR-008 y SC-006 exigen un modelo exportado cargable en inferencia.
- **Alternativas consideradas**: fijar una versión única de TensorFlow para todos los perfiles (impide GPU con el rango solicitado), aceptar solo documentar el bloqueo (no cumple SC-006) o publicar paquetes parciales (viola FR-011 y SC-002).

### Salidas transaccionales y rutas autorizadas

- **Decisión**: cada etapa genera en un directorio temporal hermano, valida y reemplaza al final la salida configurada; solo se permiten las cuatro salidas configuradas y cualquier otra ruta se rechaza.
- **Motivo**: una pasada fallida o interrumpida no debe destruir la salida anterior; el reemplazo debe quedar acotado para proteger entradas y otras etapas.
- **Alternativas consideradas**: borrar la salida al inicio (pierde datos válidos ante fallo) o permitir confirmación interactiva para rutas arbitrarias (amplía el riesgo de borrado accidental).

### Aumentación y particiones

- **Decisión**: particionar primero por grupos de origen y generar variantes aumentadas solo para el split de entrenamiento; validación y prueba conservan solo la variante original.
- **Motivo**: mantiene la regla de la funcionalidad 007, evita fuga de información y alinea la especificación con el flujo de entrenamiento existente.
- **Alternativas consideradas**: aumentar todas las muestras antes de particionar (mezcla variantes sintéticas en validación/prueba y contradice 007).

### Manifest y contratos

- **Decisión**: manifest JSON 1.0 con estado `en_progreso`, `completado`, `fallido` o `incompleto`, escritura atómica, registro de versiones de dependencias y entradas/salidas `{path, kind, sha256, count?}` con SHA-256 obligatorio (hash determinista de árbol para directorios/datasets) y rutas relativas normalizadas; `en_progreso` exige `finished_at=null` y `error=null`, `completado` exige `finished_at` y `error=null`, y `fallido`/`incompleto` exigen `finished_at` y `error={code, message}`. Los contratos de dataset 1.0/1.1 y del paquete del clasificador se conservan.
- **Motivo**: permite validar cada etapa, auditar insumos y salidas y rechazar ejecuciones incompletas o incompatibles sin ambigüedad.
- **Alternativas consideradas**: escribir el manifest progresivamente sin atomicidad (expone estados parciales), dejar hashes opcionales (impide verificar integridad) o crear un esquema nuevo incompatible (rompe el flujo existente).

### Rendimiento medible

- **Decisión**: solo preprocesamiento e inferencia miden y registran latencia media, p95, tasa por unidad y condiciones (equipo, sistema operativo y descripción de carga) en el manifest. La línea base p95 se obtiene con el flujo actual en las mismas condiciones y el umbral de aceptación es no superar en más del 20 % la latencia p95 base; la latencia media y la tasa son métricas informativas sin umbral. Aumentación y entrenamiento quedan excluidos de mediciones de rendimiento obligatorias.
- **Motivo**: cumple el Principio IV sin imponer objetivos de rendimiento a fases de aumentación/entrenamiento que dependen de datos y hardware variable.
- **Alternativas consideradas**: medir solo una de las dos etapas (deja sin evidencia la otra) o exigir mediciones a las cuatro (añade ruido y coste sin objetivo operativo definido).

### Concurrencia y recuperación

- **Decisión**: bloqueo exclusivo por archivo hermano `<salida>.lock` adquirido atómicamente antes de escribir. Si ya existe, la segunda ejecución falla con error `salida_en_uso` sin modificar salida ni manifest. Un lock huérfano se recupera manualmente; una ejecución interrumpida queda `incompleto` y se relanza completa, sin reanudar desde artefactos parciales.
- **Motivo**: evita que dos etapas se pisen la salida y mantiene la salida previa intacta hasta validar una nueva pasada.
- **Alternativas consideradas**: no bloquear (corrupción silenciosa por carreras) o reanudar desde parciales (estado incierto y riesgo de mezclar pasadas).

### Estrategia única de extracción

- **Decisión**: mantener una sola estrategia activa seleccionada desde `config/dataset.json`; no generar las variantes históricas de extracción en la misma pasada.
- **Motivo**: el manifest debe identificar una única configuración efectiva y evitar ambigüedad en los datos de entrada a aumentación.
- **Alternativas consideradas**: ejecutar todas las estrategias disponibles (duplica datos y complica conteos y trazabilidad).

## Incertidumbres restantes

Ninguna `NEEDS CLARIFICATION` abierta en el plan. La versión exacta del runtime TFLite y la matriz final de Keras/NumPy por perfil se validan al ejecutar las tareas de investigación/implementación correspondientes y quedan fijadas en los archivos de requisitos y sus locks. La resolución o mitigación del conversor TFLite en Windows queda asignada a T023 antes de completar la etapa de entrenamiento. Los umbrales de rendimiento de preprocesamiento e inferencia quedan fijados en SC-008 y se validan en T010, T024 y T031.
