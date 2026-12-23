# Validación rápida: Encuadre adaptable de video para LSEC

Esta guía define las verificaciones para la funcionalidad 005. Las pruebas se escriben antes de
implementar el cambio. Ejecutar con videos de prueba sintéticos o autorizados; no copiar videos
personales al repositorio.

## Requisitos previos

- Conjunto de aceptación definido en `acceptance-set.json`: al menos ocho clips autorizados (cuatro por orientación: nominal, límite inferior, límite superior de tolerancia y rotación por metadatos); el manifiesto contiene IDs no personales, metadatos de video y hashes, no los archivos identificables. Los clips y anotaciones se guardan fuera de Git.

- Python 3.10–3.13 y dependencias de desarrollo instaladas desde `vision_pipeline/`.
- Modelo Holistic disponible en `vision_pipeline/models/` o descargado de acuerdo con la
  configuración existente.
- Un video de prueba 16:9 y otro 9:16, de hasta 10 segundos, con una persona haciendo señas.
- Para revisar cobertura, preparar anotaciones de cabeza, torso y ambas manos en los cuadros
  evaluados. Mantener clips y anotaciones fuera del control de versiones.

## 1. Suite enfocada del filtro

Desde `vision_pipeline/`:

    pytest tests/test_geometry.py tests/test_dataset_conditioning.py tests/test_dataset_analyzer.py tests/test_dataset_builder.py tests/test_dataset_contracts.py tests/test_dataset_errors.py

**Resultado esperado**: todos los casos de orientación, encuadre, fallback, exportación,
compatibilidad de metadata y regresión pasan. Las pruebas de detección pueden usar dobles de
MediaPipe para que la suite unitaria no dependa de descargas ni de un modelo real.

## 2. Procesar una muestra de cada orientación

Ejecutar el comando de muestra única definido por el contrato vigente de `build-dataset`, usando
una configuración temporal que apunte a cada clip. Por ejemplo:

    python -m vision_pipeline build-dataset --config config/dataset.json --sample-id vb_000001 --output-root ../dataset_out_005_16x9

Repetir con el clip vertical y otro directorio de salida. No sobrescribir las salidas existentes.

**Comprobar**:

1. `processed.mp4` se reproduce en la orientación visible original.
2. `metadata.json` declara metadata 1.1 y valida contra `contracts/metadata.schema.json`; su
   objeto `preprocess.framing` valida también contra `contracts/framing.schema.json`.
3. Los cuadros seleccionados comparten el tamaño configurado (640×640 por defecto) y no muestran
   estiramiento.
4. El signante, cabeza, torso y manos anotados permanecen visibles; al acercarse las manos al
   borde, el encuadre se amplía o pasa al cuadro completo en vez de cortar o dar un salto.
5. La transformación registrada coincide con la aplicada en el video y los cuadros exportados.

## 3. Contrato y compatibilidad

    pytest tests/test_dataset_contracts.py

Validar una muestra anterior metadata 1.0 y una nueva 1.1. El inspector conserva lectura 1.0; la
nueva salida requiere la sección de encuadre y rechaza rectángulos, dimensiones, escalas o índices
inválidos.

## 4. Compilación y regresión por historia

Después de implementar cada historia, compilar el paquete con `python -m compileall -q src` desde `vision_pipeline/` y ejecutar sus pruebas focalizadas y regresión afectada antes de avanzar. Registrar comandos y resultados en `quickstart.md`; si falla compilación o regresión, corregir y repetir.

## 5. Regresión total

    pytest

**Resultado esperado**: la suite completa sigue pasando, incluyendo transformaciones y resultados
previos de proporciones no objetivo.

## 6. Protocolo de anotación, rendimiento y usabilidad

Antes de evaluar, dos personas anotadoras marcan independientemente por cuadro la visibilidad de cabeza, torso, brazos y cada mano; se registran discrepancias y su adjudicación. Un cuadro SC-002 es elegible si todas esas partes están presentes en el origen. Una transición SC-004 se etiqueta de riesgo cuando la caja anotada de una mano intersecta el margen de seguridad del `crop_rect` vigente o lo rebasa; el margen/configuración queda registrado junto con la anotación. El evaluador compara salida y anotaciones para decidir visibilidad; revisores que no ven los parámetros marcan si el cambio de encuadre entre cuadros contiguos resulta brusco con una rúbrica de sí/no. Cada transición de riesgo es calificada como "salto brusco: sí/no" por al menos dos revisores que no ven la configuración ni los parámetros; si hay desacuerdo, un tercer revisor adjudica, y una transición cuenta como salto brusco solo si la adjudicación final es "sí". El criterio SC-004 se cumple si al menos el 95% de las transiciones de riesgo no son calificadas como salto brusco; se reportan numeradores, denominadores y porcentajes por orientación y en agregado, junto con el número de revisores y los desacuerdos adjudicados.

Capturar siete ejecuciones baseline y siete ejecuciones nuevas por cada clip del conjunto `acceptance-set.json`, en el mismo equipo y configuración. Registrar Python, OpenCV, MediaPipe, resolución, duración y condiciones de ejecución. Comparar medianas por el mismo clip; reportar duración total, latencia total, p50/p95 por cuadro y de inferencia, y FPS efectivo del pipeline/análisis e inferencia. La mediana de duración por orientación debe quedar dentro del aumento máximo del 15% de SC-006. Reportar numeradores, denominadores y porcentajes por clip y orientación. Para SC-005 indicar cuántas personas evaluaron y cuántas consideraron listo el encuadre sin asistencia. La app móvil y sus advertencias por variaciones de brazos o rostro no se evalúan en esta característica.

## 7. Registro de ejecución (convergencia)

Entorno de ejecución: Windows 11, Python 3.13.17, OpenCV 4.14.0, MediaPipe 1.2.2, pytest 9.2.0,
jsonschema 4.26.0, CPU Intel64 Family 6 Model 198. Todos los comandos se ejecutaron desde
`vision_pipeline/` salvo los de `inspect-dataset`, que usan rutas desde la raíz del repositorio.

### Checkpoints de compilación y pruebas

| Checkpoint | Comandos | Resultado |
|---|---|---|
| T008 (US1) | `python -m compileall -q src`; `python -m pytest tests/test_geometry.py tests/test_dataset_conditioning.py tests/test_dataset_analyzer.py --disable-warnings` | compilación exit 0; 29 passed |
| T013 (US2) | `python -m compileall -q src`; `python -m pytest tests/test_geometry.py tests/test_dataset_conditioning.py tests/test_dataset_analyzer.py --disable-warnings` | compilación exit 0; 29 passed |
| T020 (US3) | `python -m compileall -q src`; `python -m pytest tests/test_dataset_contracts.py tests/test_dataset_builder.py tests/test_dataset_errors.py --disable-warnings` | compilación exit 0; 33 passed, 14 warnings |
| T025 (final) | `python -m compileall -q src`; `python -m pytest --disable-warnings -rN` | compilación exit 0; 105 passed, 171 warnings |

Las advertencias de pytest provienen de dependencias de MediaPipe/pydantic; no son fallos.

### Validación de metadata 1.0 y 1.1 con `inspect-dataset`

- Paquete metadata 1.0 de regresión, generado en `vision_pipeline/out/legacy_10_validation` con el
  ayudante de pruebas `_escribir_paquete_minimo(..., legacy=True)` (salida ignorada por Git):
  `python -m vision_pipeline inspect-dataset --root vision_pipeline/out/legacy_10_validation --json`
  -> `ok: true`, `checked_variants: 1`, `errors: []`.
- Paquete metadata 1.1 de extremo a extremo en `vision_pipeline/out/person_validation_out`:
  `python -m vision_pipeline inspect-dataset --root vision_pipeline/out/person_validation_out --json`
  -> `ok: true`, `checked_variants: 8`, `errors: []`.

### T027: clips de rotación con metadatos reales

`clip_16x9_rotation.mp4` y `clip_9x16_rotation.mp4` se regeneraron con
`ffmpeg -display_rotation 90 -i <nominal opuesto> -c copy`, de modo que OpenCV expone
`CAP_PROP_ORIENTATION_META = 270` en ambos y las dimensiones visibles son 1280×720 (16:9) y
720×1280 (9:16). `acceptance-set.json` se actualizó con los hashes nuevos
(`a806ae307d8b…` y `fbcb5370964a…`) y `rotation_degrees = 270`; los seis clips restantes
conservan su hash.

### T028: muestra válida metadata 1.1 con persona detectable

Los clips `vision_pipeline/out/person_validation/person_16x9.mp4` (1280×720) y
`person_9x16.mp4` (720×1280) se generaron localmente a partir de la imagen de muestra pública
`messi5.jpg` del repositorio OpenCV 4.x (`samples/data`, fuera de Git y del conjunto de
aceptación) con paneo/zoom leve durante 30 cuadros a 15 FPS. Para esta validación se usó una
copia temporal de la configuración con los filtros desactivados
(`C:\Users\marpa\AppData\Local\Temp\opencode\person_ds_config_005.json`), porque con los cuatro
filtros activos el modelo Holistic no detectó persona en el primer cuadro de esta imagen y el
seguimiento por video quedó vacío. Resultado de `build-dataset`:
`variants_ok: 4`, `variants_partial: 4`, `variants_failed: 0`,
`group_coverage: 0.8667` (pose 1.0, left_hand 1.0, right_hand 0.8667, face 0.2167); la
validación con `inspect-dataset` se reportó arriba. Esto cubre una muestra válida por orientación
(16:9 `ok` y 9:16 `partial`) y deja registrada la limitación de los filtros activos.

### T029 y T030: rendimiento

`benchmark-baseline.md` y `benchmark-results.md` se generaron desde
`benchmark-baseline.json` y `benchmark-results.json` (siete ejecuciones pareadas por clip y
orientación). SC-006 se cumple: mediana agregada 3.820 s base frente a 3.734 s nueva
(Δ = −2.24 %); landscape Δ = −1.92 % y portrait Δ = −2.37 %. Los clips sintéticos no contienen
persona detectable, por lo que miden el costo del pipeline y de la inferencia MediaPipe, no la
calidad de landmarks.

### T031 y T032: evaluación humana pendiente

No se ejecutaron la evaluación con al menos diez personas (SC-005) ni la anotación y revisión
ciega con revisores humanos (SC-002/SC-004); `usability-results.md` contiene solo la verificación
sintética y declara esas tareas como pendientes. Por eso T024, T031 y T032 permanecen sin marcar.
La fase de convergencia añadió T033 y T034 para cubrir exactamente esos mismos huecos humanos;
también permanecen sin marcar hasta contar con participantes y clips autorizados.

### Revalidación tras convergencia

`python -m compileall -q src` (exit 0), `python -m pytest --disable-warnings -rN`
(105 passed, 171 warnings) y `inspect-dataset` sobre los paquetes metadata 1.0
(`checked_variants: 1`) y 1.1 (`checked_variants: 8`) se repitieron con resultado `ok: true` y
`errors: []`.
