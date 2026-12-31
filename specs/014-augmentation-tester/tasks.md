---

description: "Lista de tareas para el Probador Visual de Aumentación (augmentation_tester)"
---

# Tasks: Probador Visual de Aumentación (`augmentation_tester`)

**Input**: Documentos de diseño en `specs/014-augmentation-tester/` (`spec.md`, `plan.md`, `research.md`, `data-model.md`, `contracts/`, `quickstart.md`)  
**Prerequisites**: `plan.md` (requerido), `spec.md` (requerido), `research.md`, `data-model.md`, `contracts/augmentation_tester_cli.md`, `contracts/resumen_augmentation_tester.schema.json`

**Tests**: Incluidas de forma obligatoria antes de la implementación por el Principio III de `.specify/memory/constitution.md` (*Pruebas antes de implementación*).

**Organization**: Agrupadas por fase e historia de usuario (`US1`, `US2`, `US3`) para habilitar entrega incremental y validación independiente.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Puede ejecutarse en paralelo (archivos distintos, sin dependencia de tareas incompletas)
- **[Story]**: Historia de usuario a la que pertenece la tarea (`[US1]`, `[US2]`, `[US3]`)
- Todas las tareas incluyen rutas exactas de archivo relativas a la raíz del repositorio

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Confirmar la línea base del componente `002-modelo-lstm` antes de introducir cambios.

- [X] T001 Verificar la línea base de pruebas existentes y compilación ejecutando `pytest tests/test_aumentacion.py tests/test_cli.py tests/test_contracts.py` y `python -m compileall -q src tests` en `002-modelo-lstm/`
- [X] T002 [P] Verificar las exportaciones públicas actuales en `002-modelo-lstm/src/modelo_lstm/__init__.py` y confirmar que `out/` está cubierto en `.gitignore` para las salidas por defecto del probador

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Refactorizar `aumentacion.py` hacia un registro declarativo unificado (`REGISTRO_TECNICAS`) para que tanto el entrenamiento *on-the-fly* como `augmentation_tester` consuman exactamente las mismas transformaciones y cualquier técnica nueva quede soportada automáticamente.

**⚠️ CRITICAL**: Ninguna historia de usuario puede comenzar hasta completar esta fase.

- [X] T003 Escribir pruebas unitarias del registro unificado (`REGISTRO_TECNICAS`, `DefinicionTecnica`, `AlcanceTecnica`, `obtener_definicion_tecnica`, `listar_tecnicas_registradas`, `aplicar_tecnica` sobre grupos y tensores, y rechazo de técnicas no registradas/prohibidas) en `002-modelo-lstm/tests/test_aumentacion.py`
- [X] T004 Definir `AlcanceTecnica` (`Literal["imagen_y_keypoints", "solo_imagen", "solo_keypoints"]`), `DefinicionTecnica` (dataclass congelada con `nombre`, `alcance`, `aplicar_grupos`, `aplicar_tensor`) y `REGISTRO_TECNICAS` con las 5 técnicas actuales (`rotacion_ligera`, `traslacion`, `escala`, `ruido_gaussiano` con alcance `imagen_y_keypoints`; `cambio_contraste` con alcance `solo_imagen`) en `002-modelo-lstm/src/modelo_lstm/aumentacion.py`
- [X] T005 Implementar `obtener_definicion_tecnica`, `listar_tecnicas_registradas`, `registrar_tecnica` y `aplicar_tecnica` (soportando `np.ndarray` `(T, 57, 5)` y `list[dict[str, list[Keypoint3D]]]`) en `002-modelo-lstm/src/modelo_lstm/aumentacion.py` y sincronizar `ConfiguracionAumentacion._validar_tecnicas` en `002-modelo-lstm/src/modelo_lstm/config.py` para aceptar cualquier técnica registrada en `REGISTRO_TECNICAS` (excluyendo `TECNICAS_PROHIBIDAS`)
- [X] T006 Refactorizar `aplicar_pool_aleatorio` y `aplicar_pool_aleatorio_tensor` para despachar exclusivamente desde `REGISTRO_TECNICAS` preservando 100% de retrocompatibilidad en `002-modelo-lstm/src/modelo_lstm/aumentacion.py`
- [X] T007 Ejecutar `pytest tests/test_aumentacion.py` en `002-modelo-lstm/` para validar pruebas nuevas y regresión del pool de aumentación

**Checkpoint**: Registro unificado operativo y retrocompatible — las historias de usuario ya pueden implementarse.

---

## Phase 3: User Story 1 - Inspección visual de todas las técnicas de aumentación sobre el mejor frame (Priority: P1) 🎯 MVP

**Goal**: Permitir cargar una muestra de `dataset_out` (modo directo o modo catálogo), seleccionar automáticamente el frame con mayor confianza sobre los 83 puntos LSEC, preprocesarlo al formato exacto del modelo (`224×224` escala de grises) y generar de forma reproducible el frame original y una variante aumentada por cada técnica habilitada.

**Independent Test**: Entregar una muestra sintética válida de `dataset_out` (en modo directo y en modo catálogo) y verificar que se elige el frame de mayor confianza (con desempate por menor índice), que se generan `original_frame.png` y `<tecnica>_frame.png` para las 5 técnicas en escala de grises `224×224`, y que dos ejecuciones con igual semilla son idénticas.

### Tests for User Story 1 ⚠️

> **NOTE: Escribir estas pruebas PRIMERO y confirmar que fallan antes de implementar `augmentation_tester.py`**

- [X] T008 [P] [US1] Escribir pruebas unitarias de `ConfiguracionPruebaAumentacion` y `cargar_muestra_entrada` (modo directo `frames_dir` + `keypoints_path`, modo catálogo `dataset_root` + `sample_id`, rechazo por exclusión mutua de modos mezclados/incompletos, rutas inexistentes, `sample_id` desconocido y JSON malformado) en `002-modelo-lstm/tests/test_augmentation_tester.py`
- [X] T009 [P] [US1] Escribir pruebas unitarias de `calcular_confianza_frame` (promedio sobre 83 puntos LSEC, ausentes y `out_of_frame=True` = `0`, normalización de alias `wrist`), `seleccionar_mejor_frame` (máxima confianza, desempate determinista por menor `frame_index`, caso confianza `0` con advertencia) y generación reproducible de `original_frame.png` y `<tecnica>_frame.png` en escala de grises `image_size` en `002-modelo-lstm/tests/test_augmentation_tester.py`

### Implementation for User Story 1

- [X] T010 [US1] Definir los modelos Pydantic `ConfiguracionPruebaAumentacion` (exclusión mutua estricta entre `(frames_dir, keypoints_path)` y `(dataset_root, sample_id)`, `seed >= 0`, `image_size` con ancho y alto `>= 32`), `EvaluacionConfianzaFrame` (`total_puntos_esperados = 83`, `puntaje_confianza` en `[0.0, 1.0]`), `ResultadoVariante` y `ResumenPruebaAumentacion` en `002-modelo-lstm/src/modelo_lstm/augmentation_tester.py`
- [X] T011 [US1] Implementar `cargar_muestra_entrada` (reutilizando `discover_samples` y `_parsear_grupos` de `dataset.py`) con validación de correspondencia entre frames y keypoints y mensajes de error recuperables en español sin generar archivos parciales en `002-modelo-lstm/src/modelo_lstm/augmentation_tester.py`
- [X] T012 [US1] Implementar `calcular_confianza_frame` (reutilizando `confianza_efectiva` y `_nombre_canonico` de `preprocessing.py` sobre los 83 puntos LSEC) y `seleccionar_mejor_frame` (con advertencia si la confianza máxima es `0.0`) en `002-modelo-lstm/src/modelo_lstm/augmentation_tester.py`
- [X] T013 [US1] Implementar el preprocesamiento fiel al modelo (escala de grises `uint8` redimensionada a `image_size` con `cv2.INTER_AREA`), la aplicación individual de cada técnica de `config.aumentacion.tecnicas` mediante `aumentacion.aplicar_tecnica` con sub-semilla determinista y el guardado de `original_frame.png` y `<tecnica>_frame.png` en `002-modelo-lstm/src/modelo_lstm/augmentation_tester.py`

**Checkpoint**: User Story 1 completamente funcional y verificable de forma independiente (MVP).

---

## Phase 4: User Story 2 - Visualización sincronizada de keypoints transformados y exclusión en técnicas solo de imagen (Priority: P1)

**Goal**: Generar visualizaciones gráficas de keypoints según el `alcance` declarado en `REGISTRO_TECNICAS`: composición lado a lado (frame + plot sobre fondo blanco) para referencia original y técnicas `imagen_y_keypoints`, gráfico independiente sobre fondo blanco para técnicas `solo_keypoints`, y ningún gráfico de keypoints para técnicas `solo_imagen` (`cambio_contraste`).

**Independent Test**: Inspeccionar los archivos en `output_dir` tras ejecutar `ejecutar_prueba_aumentacion`: confirmar presencia de `original_comparacion.png` y `<tecnica>_comparacion.png` para las 4 técnicas geométricas/ruido, ausencia total de plot para `cambio_contraste`, y generación automática de `<nueva>_keypoints.png` al registrar dinámicamente una técnica `solo_keypoints` en `REGISTRO_TECNICAS` sin tocar `augmentation_tester.py`.

### Tests for User Story 2 ⚠️

- [X] T014 [P] [US2] Escribir pruebas unitarias de renderizado y extensibilidad verificando: composición lado a lado para `original` y técnicas `imagen_y_keypoints`, ausencia estricta de plot para `solo_imagen` (`cambio_contraste`), consumo automático de una técnica sintética nueva con `alcance="solo_keypoints"` (generando `<tecnica>_keypoints.png` y `ruta_frame=None`) sin modificar `augmentation_tester.py`, y manejo limpio de puntos `out_of_frame=True` en `002-modelo-lstm/tests/test_augmentation_tester.py`

### Implementation for User Story 2

- [X] T015 [US2] Implementar el renderizador de keypoints con `matplotlib` (backend `Agg`) sobre fondo blanco en coordenadas normalizadas `[0, 1]` con eje Y invertido, diferenciación cromática de `pose`, `face`, `left_hand` y `right_hand`, leyenda y exclusión visual/conteo de puntos `out_of_frame=True` en `002-modelo-lstm/src/modelo_lstm/augmentation_tester.py`
- [X] T016 [US2] Implementar la figura compuesta lado a lado (`original_comparacion.png` y `<tecnica>_comparacion.png`) y la figura independiente (`<tecnica>_keypoints.png`) despachando automáticamente según `DefinicionTecnica.alcance` (`imagen_y_keypoints`, `solo_keypoints`, `solo_imagen`) en `002-modelo-lstm/src/modelo_lstm/augmentation_tester.py`
- [X] T017 [US2] Integrar el despacho de renderizado y los conteos `keypoints_en_cuadro` / `keypoints_fuera_de_cuadro` en `ejecutar_prueba_aumentacion` dentro de `002-modelo-lstm/src/modelo_lstm/augmentation_tester.py`

**Checkpoint**: User Stories 1 y 2 completas y verificadas (incluida la extensibilidad automática de nuevas técnicas).

---

## Phase 5: User Story 3 - Trazabilidad, CLI y resumen interpretable de la prueba (Priority: P2)

**Goal**: Exponer el módulo mediante `modelo-lstm augmentation-tester` y `python -m modelo_lstm.augmentation_tester`, persistir `resumen_aumentacion.json` conforme al contrato JSON Schema y respetar la carpeta de salida por defecto ignorada por Git (`out/augmentation_tester/<sample_id>`).

**Independent Test**: Invocar la CLI en ambos modos (directo y catálogo), validar `resumen_aumentacion.json` contra `specs/014-augmentation-tester/contracts/resumen_augmentation_tester.schema.json`, verificar códigos de salida (`0` éxito, `2` error recuperable) y medir tiempo de ejecución `< 10 s`.

### Tests for User Story 3 ⚠️

- [X] T018 [P] [US3] Agregar prueba de contrato que valide `resumen_aumentacion.json` contra `specs/014-augmentation-tester/contracts/resumen_augmentation_tester.schema.json` en `002-modelo-lstm/tests/test_contracts.py`
- [X] T019 [P] [US3] Agregar pruebas de integración CLI (`modelo-lstm augmentation-tester` y `python -m modelo_lstm.augmentation_tester`) cubriendo modo directo, modo catálogo, `--config`, `--seed`, `--image-size`, `--tecnicas`, códigos de salida `0`/`2` y rendimiento `< 10 s` en `002-modelo-lstm/tests/test_cli.py` y `002-modelo-lstm/tests/test_augmentation_tester.py`

### Implementation for User Story 3

- [X] T020 [US3] Completar la serialización de `resumen_aumentacion.json` (con `version_esquema="1.0"`, `duracion_seg`, `advertencias`, directorio por defecto `out/augmentation_tester/<sample_id>` y manejo predecible de `output_dir` no vacío limpiando artefactos previos del probador y registrando advertencia) y el punto de entrada `main()` (`if __name__ == "__main__"`) en `002-modelo-lstm/src/modelo_lstm/augmentation_tester.py`
- [X] T021 [US3] Registrar el subcomando `augmentation-tester` con los flags del contrato (`--frames-dir`, `--keypoints`, `--dataset-root`, `--sample-id`, `--output-dir`, `--config`, `--seed`, `--image-size`, `--tecnicas`) y manejo de `EXIT_OK`/`EXIT_INVALID`/`EXIT_RUNTIME` en `002-modelo-lstm/src/modelo_lstm/cli.py`
- [X] T022 [US3] Exportar las funciones y modelos públicos de `augmentation_tester` y del registro de `aumentacion` en `002-modelo-lstm/src/modelo_lstm/__init__.py`

**Checkpoint**: Todas las historias de usuario (US1, US2, US3) operativas, integradas en CLI y validadas por contrato.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Documentación en español, regresión completa del paquete y verificación final de privacidad.

- [X] T023 [P] Documentar el uso de `augmentation_tester` (modo directo, modo catálogo, salidas generadas y cómo registrar nuevas técnicas en `REGISTRO_TECNICAS`) en `002-modelo-lstm/README.md`
- [X] T024 Ejecutar la suite completa de pruebas (`pytest`) y la verificación de compilación (`python -m compileall -q src tests`) en `002-modelo-lstm/`
- [X] T025 Validar los escenarios de `specs/014-augmentation-tester/quickstart.md` y confirmar con `git status` que no se versionan archivos de salida en `out/`

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: Sin dependencias — puede comenzar de inmediato.
- **Foundational (Phase 2)**: Depende de Phase 1 — **BLOQUEA** todas las historias de usuario (`US1`, `US2`, `US3`).
- **User Story 1 (Phase 3 - P1)**: Depende de Phase 2 — entrega el MVP (carga, selección del mejor frame y variantes aumentadas).
- **User Story 2 (Phase 4 - P1)**: Depende de Phase 3 (comparte `augmentation_tester.py` y el bucle de variantes de `US1`).
- **User Story 3 (Phase 5 - P2)**: Depende de Phase 4 (serializa el resumen completo con rutas de plots y expone el flujo entero vía CLI).
- **Polish (Phase 6)**: Depende de Phase 5.

### Parallel Opportunities

- En **Phase 1**: `T002` puede correr en paralelo con `T001`.
- En **Phase 3 (US1)**: `T008` y `T009` (pruebas unitarias) pueden escribirse en paralelo.
- En **Phase 5 (US3)**: `T018` (`test_contracts.py`) y `T019` (`test_cli.py` / `test_augmentation_tester.py`) pueden escribirse en paralelo.
- En **Phase 6**: `T023` (`README.md`) puede redactarse en paralelo antes de la validación final `T024`/`T025`.

---

## Parallel Example: User Story 3

```text
# Escribir pruebas de contrato y CLI en paralelo antes de conectar cli.py:
Task: "T018 [P] [US3] Agregar prueba de contrato en 002-modelo-lstm/tests/test_contracts.py"
Task: "T019 [P] [US3] Agregar pruebas de integración CLI en 002-modelo-lstm/tests/test_cli.py"
```

---

## Implementation Strategy

### MVP First (Phase 1 + Phase 2 + User Story 1)

1. Completar Phase 1 (verificación de línea base).
2. Completar Phase 2 (`REGISTRO_TECNICAS` en `aumentacion.py` + regresión verde).
3. Completar Phase 3 (`US1`: carga, selección del mejor frame y generación de imágenes aumentadas).
4. **Checkpoint MVP**: Validar `US1` de forma independiente.

### Incremental Delivery

1. Añadir Phase 4 (`US2`: plots de keypoints lado a lado / fondo blanco / exclusión en `solo_imagen` + prueba de extensibilidad automática).
2. Añadir Phase 5 (`US3`: `resumen_aumentacion.json` validado por schema + subcomando CLI `augmentation-tester` + `python -m`).
3. Completar Phase 6 (`README.md`, `pytest` completo, `compileall` y verificación de privacidad).
