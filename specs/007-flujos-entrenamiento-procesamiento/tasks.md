---
description: "Lista de tareas de flujos de entrenamiento y procesamiento"
---

# Tasks: Flujos separados de entrenamiento y procesamiento

**Input**: Documentos de diseño en `specs/007-flujos-entrenamiento-procesamiento/`

**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/`, `quickstart.md` y `.specify/memory/constitution.md`

**Tests**: Sí. La especificación y la constitución exigen definir pruebas antes de implementar cada funcionalidad. Las tareas de prueba se listan antes de su implementación correspondiente y deben fallar primero.

**Organization**: Tareas agrupadas por historia de usuario para que cada historia sea implementable y verificable de forma independiente.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Puede ejecutarse en paralelo (archivos distintos, sin dependencia de tareas incompletas)
- **[Story]**: Historia de usuario asociada (`US1`, `US2`, `US3`); solo en fases de historia
- Todas las tareas incluyen rutas de archivo exactas relativas a la raíz del repositorio

## Path Conventions

- Paquete principal: `vision_pipeline/src/vision_pipeline/`
- Pruebas: `vision_pipeline/tests/`
- Configuración: `vision_pipeline/config/`
- Documentación raíz: `CONFIG_ENTRENAMIENTO.md`, `ejecuciones-modelo/PLANTILLA_INFORME.md`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Preparar dependencias, archivos de configuración y estructura documental base del flujo.

- [X] T001 Agregar `scikit-learn>=1.4,<2` y `matplotlib>=3.8,<4` al extra `clasificacion` en `vision_pipeline/pyproject.toml`, manteniendo TensorFlow 2.16.1/Keras 3.3.3/NumPy `<2`.
- [X] T002 [P] Crear `vision_pipeline/config/flujo_entrenamiento.json` con versión `"1.0"` y bloques `dataset`, `muestreo`, `aumentacion`, `entrenamiento`, `particiones`, `salida` e `informes` conforme a `contracts/configuracion-flujos.md`.
- [X] T003 [P] Crear `vision_pipeline/config/flujo_procesamiento.json` con versión `"1.0"`, `salida.directorio`, `salida.formato: "json"` y `stream.ventana_s: 1.0`.
- [X] T004 [P] Actualizar `.gitignore` para ignorar `ejecuciones-modelo/*` salvo `PLANTILLA_INFORME.md` y `.gitkeep`, y crear `ejecuciones-modelo/PLANTILLA_INFORME.md` como plantilla versionada del informe.
- [X] T005 [P] Crear el esqueleto del paquete `vision_pipeline/src/vision_pipeline/flujos/__init__.py` con exportaciones públicas iniciales y sin importar TensorFlow, scikit-learn ni matplotlib al importar el paquete.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Núcleo compartido de configuración, particiones, preparación, metadatos de paquete e inferencia con probabilidades que requieren ambas historias.

**⚠️ CRITICAL**: Ninguna historia de usuario puede considerarse completa hasta terminar esta fase.

### Pruebas base

- [X] T006 [P] Escribir `vision_pipeline/tests/test_flujos_configuracion.py` con casos de configuración válida e inválida: `muestreo.estrategia` permitida en `dataset.json`, `epocas`/`lote` enteros positivos no booleanos, `tasa_aprendizaje > 0` finita, `minimo_videos >= 2`, `regla` en `heredada`/`proporciones`, proporciones con suma `1` (tolerancia `1e-6`), `entrenamiento > 0`, `prueba > 0`, rutas dentro de raíces autorizadas y dependencias de gráficos exigidas cuando `informes.graficos` es `true`.
- [X] T007 [P] Escribir `vision_pipeline/tests/test_flujos_particiones.py` con casos `N=1` excluida por `soporte_insuficiente`, `N=2` → `entrenamiento=1`, `validacion=0`, `prueba=1` con `validacion_ausente`, `N>=3` con regla `heredada`, regla `proporciones` determinista con semilla, no fuga por hash/origen/variantes y compatibilidad de lectura con manifiestos `clasificacion.particiones/1.0`.
- [X] T008 [P] Escribir pruebas de bloque `flujo_entrenamiento` en `vision_pipeline/tests/test_flujos_entrenamiento.py` verificando que `exportacion.py` incluye el bloque completo en `metadata.json`, que participa en `hash_paquete` y que los comandos heredados `inferir`/`evaluar` siguen aceptando paquetes 1.0 sin bloque.
- [X] T009 [P] Escribir pruebas de probabilidades en `vision_pipeline/tests/test_flujos_procesamiento.py` verificando que `inferencia.py` expone confianza y distribución completa por glosa del vocabulario sin romper los contratos 006.

### Implementación base

- [X] T010 Implementar `vision_pipeline/src/vision_pipeline/flujos/configuracion.py`: modelos Pydantic 2 de `ConfiguracionFlujoEntrenamiento` y `ConfiguracionFlujoProcesamiento`, carga de JSON, construcción de configuración efectiva con precedencia `clasificacion.json` → `flujo_entrenamiento.json` → validación, y mensajes de error accionables sin crear salidas parciales. Debe cumplir las reglas de `data-model.md` sección 1 y `contracts/configuracion-flujos.md`.
- [X] T011 Implementar `vision_pipeline/src/vision_pipeline/flujos/comun.py`: resolución de raíces autorizadas e ignoradas por Git, reutilización de `DatasetBuilder`, filtros, MediaPipe y `preparar_secuencia`, reintentos de detección de MediaPipe hasta 3 veces ante fallos transitorios devolviendo fallo persistente con motivo, cálculo de `hash_preprocesamiento` y helpers canónicos de hash/versionado compartidos por ambos flujos.
- [X] T012 Extender `vision_pipeline/src/vision_pipeline/clasificacion/particiones.py` con regla parametrizada `heredada`/`proporciones`, `minimo_videos >= 2`, `N=2` → 1/0/1, exclusión de `N=1`, agrupación global por video original/hash, campo `validacion_ausente`, manifiesto `clasificacion.particiones/1.1`, `hash_asignaciones`, `congelado: true` y lectura compatible de `1.0`, conforme a `data-model.md` sección 3.
- [X] T013 Extender `vision_pipeline/src/vision_pipeline/clasificacion/exportacion.py` para guardar en `metadata.json` el bloque `flujo_entrenamiento` (`esquema: "flujos.entrenamiento/1.0"`, `version_esquema`, `version_configuracion`, `semilla`, `muestreo`, `filtros`, `preprocesamiento` con `hash_preprocesamiento`, `normalizacion`, `aumentacion`, `entrenamiento`, `particiones`, `vocabulario`, `paquete`), `estrategia_muestreo` y `version_esquema_flujo`, e incluirlo en `calcular_hash_paquete` sin romper la lectura de paquetes 1.0 heredados.
- [X] T014 Extender `vision_pipeline/src/vision_pipeline/clasificacion/inferencia.py` con un método que devuelva todas las probabilidades del vocabulario y la confianza de la glosa predicha, conservando el comportamiento actual de los comandos 006.
- [X] T015 [P] Extraer/refactorizar utilidades reutilizables en `vision_pipeline/src/vision_pipeline/clasificacion/video_externo.py` para preparar segmentos y muestrear con una estrategia dada, sin modificar el comportamiento de `probar-video` ni romper sus pruebas.
- [X] T016 [P] Extender `vision_pipeline/src/vision_pipeline/clasificacion/entrenamiento.py` para soportar validación vacía declarada, registrar historial de pérdida/exactitud y permitir métricas de entrenamiento por epoch sin alterar los contratos 006.
- [X] T017 [P] Extender `vision_pipeline/src/vision_pipeline/clasificacion/evaluacion.py` para conservar probabilidades por muestra, incluir columna `indeterminado` en la matriz de confusión y calcular exactitud contando indeterminadas como errores, sin aplicar umbral bloqueante por valor de exactitud.

**Checkpoint**: Núcleo compartido listo; las historias pueden avanzar sobre contratos estables.

---

## Phase 3: User Story 1 - Entrenar el clasificador con muestreo y aumento configurables (Priority: P1) 🎯 MVP

**Goal**: Recibir videos etiquetados, preparar keypoints con filtros y MediaPipe, particionar sin fuga, aumentar solo entrenamiento, entrenar con epochs/splits configurables, exportar paquete con bloque de flujo y generar informe con métricas, gráficos y capturas.

**Independent Test**: Con datos sintéticos o autorizados fuera de Git y una configuración válida, ejecutar `flujo-entrenamiento` y comprobar paquete, configuración efectiva, informe Markdown, gráficos, capturas, exclusiones y que una exactitud baja no bloquea la ejecución.

### Pruebas de la historia

- [X] T018 [P] [US1] Escribir `vision_pipeline/tests/test_flujos_aumentacion.py`: cada técnica del catálogo inicial dentro de límites (`espejado_horizontal`, `rotacion_ligera < 15°`, `traslacion <= 15 px`, `escala` entre 0.85 y 1.15), rechazo de `rotacion_perspectiva` y `rotacion_articulaciones` como técnicas desconocidas pospuestas, `2^k−1` copias por subconjuntos no vacíos en orden configurado, determinismo por sub-semilla, intercambio de lados al espejar, puntos ausentes preservados y no aplicación a validación/prueba.
- [X] T019 [P] [US1] Escribir `vision_pipeline/tests/test_flujos_entrenamiento.py` (ampliar) con orquestación usando dobles de MediaPipe/TensorFlow: entradas inválidas sin salida parcial, video con menos de 10 frames reportado como no procesable sin detener el lote, fallo transitorio de MediaPipe reintentado hasta 3 veces y fallo persistente tras agotar reintentos reportado con motivo y sin muestra/paquete parcial, dataset vacío con conteos en cero, caso `N=2` con validación ausente declarada, configuración efectiva registrada y exactitud baja registrada como métrica no bloqueante.
- [X] T020 [P] [US1] Escribir `vision_pipeline/tests/test_flujos_informes.py`: creación de `informe.md`, `configuracion_efectiva.json`, `metricas_evaluacion.json`, gráficos PNG (`matriz_confusion.png`, `metricas_por_clase.png`, `curvas_precision_recall.png`, `historial_entrenamiento.png`, `distribucion_confianza.png`, y `curvas_roc.png` cuando aplique), `capturas/README.md`, marcadores `<!-- Insertar captura: ... -->`, secciones obligatorias, indicador no bloqueante de exactitud, `.gitignore` y contenido de `CONFIG_ENTRENAMIENTO.md`.
- [X] T021 [P] [US1] Escribir pruebas de `flujo-entrenamiento` en `vision_pipeline/tests/test_flujos_cli.py`: `--help`, comando con `--config`, códigos de salida, errores accionables y JSON/Markdown generados en directorio temporal.

### Implementación de la historia

- [X] T022 [US1] Implementar `vision_pipeline/src/vision_pipeline/flujos/aumentacion.py` con el catálogo geométrico inicial (`espejado_horizontal`, `rotacion_ligera`, `traslacion`, `escala`) sobre copias de `Secuencia`/`Cuadro`/`Punto` antes de `preparar_secuencia`, rechazo de técnicas pospuestas (`rotacion_perspectiva`, `rotacion_articulaciones`) como desconocidas, generación de `2^k−1` copias por subconjuntos no vacíos, sub-semilla determinista derivada de `(semilla, subconjunto, identidad de muestra, parámetros)`, conservación de `sample_id`, `subset`, `class_label`, `variante` y grupo de partición, y reglas de `data-model.md` sección 2.
- [X] T023 [US1] Implementar `vision_pipeline/src/vision_pipeline/flujos/flujo_entrenamiento.py` con las etapas del contrato: entrada de videos, preparación visual/MediaPipe reutilizando `DatasetBuilder` y reintentos hasta 3 veces ante fallos transitorios de detección, muestreo configurado, auditoría, particiones congeladas, preparación de secuencias, aumentación solo en entrenamiento, entrenamiento, exportación, evaluación de prueba e informe; registrar exclusiones, bloqueos operativos, fallos persistentes con motivo y configuración efectiva sin bloquear por exactitud.
- [X] T024 [P] [US1] Implementar `vision_pipeline/src/vision_pipeline/flujos/graficos.py` con backend `matplotlib.use("Agg")`: `ConfusionMatrixDisplay`, `PrecisionRecallDisplay`, `RocCurveDisplay` condicional, barras de métricas por clase con `sklearn.metrics.precision_recall_fscore_support`, historial de entrenamiento y distribución de confianza; error accionable si faltan dependencias cuando `informes.graficos` es `true`.
- [X] T025 [US1] Implementar `vision_pipeline/src/vision_pipeline/flujos/informes.py`: creación de `ejecuciones-modelo/<AAAAMMDD-HHMMSS>-<version_modelo>-<hash8>/` con `informe.md`, JSON de configuración y métricas, `graficos/` y `capturas/README.md`; incluir encabezado con resultado (`exitosa`, `bloqueada`, `fallida`), configuración efectiva, dataset/particiones, aumentación, entrenamiento, evaluación con indeterminadas como errores, gráficos, bloqueos operativos, limitaciones, trazabilidad y observaciones de refinamiento cuando la exactitud sea baja.
- [X] T026 [US1] Agregar subcomando `flujo-entrenamiento --config config/flujo_entrenamiento.json` en `vision_pipeline/src/vision_pipeline/cli.py`, con validación previa de configuración, salida estructurada de resumen, código distinto de 0 ante errores de contrato y sin escribir modelo/informe parcial.
- [X] T027 [P] [US1] Crear `CONFIG_ENTRENAMIENTO.md` en la raíz con requisitos e instalación, archivos configurables y campos permitidos, precedencia, ejemplos de muestreo/aumentación/splits/epochs, comando de ejecución, ubicación de informes, procedimiento para insertar capturas y nota explícita de que los valores de exactitud son línea base no bloqueante para refinamiento iterativo.
- [X] T028 [US1] Implementar en `flujo_entrenamiento.py` y `evaluacion.py` la política de exactitud no bloqueante: una exactitud inferior al 80 % no marca la ejecución como fallida ni impide considerarla exitosa; se registra la métrica y se reservan `bloqueada`/`fallida` únicamente para causas operativas o de contrato.

**Checkpoint**: User Story 1 ejecutable de punta a punta con datos sintéticos y verificable de forma independiente.

---

## Phase 4: User Story 2 - Predecir la seña y su confianza sobre un video nuevo (Priority: P1)

**Goal**: Procesar video grabado o stream en vivo aplicando la preparación registrada en el paquete, la estrategia de muestreo del entrenamiento y devolviendo glosa, confianza y distribución completa de probabilidades o estado indeterminado con motivo.

**Independent Test**: Con un paquete entrenado válido (real o sintético) y un video/stream de prueba, ejecutar `flujo-procesamiento` y comprobar validación de paquete, resultados JSON completos, ventanas de 1 s, estados indeterminados con motivo y rechazo de paquetes incompatibles.

### Pruebas de la historia

- [X] T029 [P] [US2] Ampliar `vision_pipeline/tests/test_flujos_procesamiento.py`: rechazo de paquete ausente/corrupto/sin `flujo_entrenamiento`/sin `estrategia_muestreo`/con versión desconocida, uso exacto de estrategia, filtros, preprocesamiento y normalización del paquete, video externo con confianza y probabilidades completas, resultado `indeterminado` por cobertura insuficiente o confianza baja con motivo no vacío y sin glosa confirmada.
- [X] T030 [P] [US2] Ampliar `vision_pipeline/tests/test_flujos_procesamiento.py` con stream simulado por archivo: ventanas consecutivas de 1 s, una línea JSON por ventana con `indice_ventana`, `inicio_s`, `fin_s`, `completa`, `resultado`, ventana incompleta o stream interrumpido como `indeterminado`/no procesable con motivo, y `--max-ventanas`.
- [X] T031 [P] [US2] Escribir en `vision_pipeline/tests/test_flujos_procesamiento.py` la prueba de frontera de dependencias: verificar que la ruta de inferencia de `flujo_procesamiento.py` no importa scikit-learn ni matplotlib.

### Implementación de la historia

- [X] T032 [US2] Implementar `vision_pipeline/src/vision_pipeline/flujos/flujo_procesamiento.py`: validación de paquete con `validar_paquete` y bloque `flujo_entrenamiento`, preparación de video grabado con segmento `--inicio`/`--fin`, lectura de stream con OpenCV y agrupación en ventanas de `stream.ventana_s`, reutilización de `DatasetBuilder`/filtros/MediaPipe/muestreo registrado incluidos reintentos de detección hasta 3 veces ante fallos transitorios, normalización del paquete e inferencia sin reentrenar.
- [X] T033 [US2] Implementar en `flujo_procesamiento.py` el modelo de salida `ResultadoProcesamiento` de `data-model.md` sección 6 y el contrato JSON: `solicitud_id`, `secuencia_id`, `origen`, `estado`, `glosa`, `confianza`, `probabilidades` completas del vocabulario, `cobertura`, `cobertura_por_grupo`, `motivo`, `version_modelo`, `hash_paquete` y `configuracion_procesamiento`; `indeterminado`/`invalido` sin glosa confirmada y con motivo no vacío.
- [X] T034 [US2] Implementar en `flujo_procesamiento.py` los errores del contrato: paquete incompatible, archivo corrupto/ilegible, stream no disponible, entrada estructuralmente inválida, configuración fuera de raíces permitidas, escritura temporal solo en directorio de trabajo ignorado y sin predicción/salida parcial.
- [X] T035 [US2] Agregar subcomando `flujo-procesamiento --config --paquete (--video | --stream) [--inicio] [--fin] [--max-ventanas] [--salida]` en `vision_pipeline/src/vision_pipeline/cli.py`, con salida JSON/JSONL por `stdout` o archivo, `--help`, códigos de salida y rechazo de intentos de sobrescribir estrategia del paquete por CLI.
- [X] T036 [P] [US2] Actualizar `vision_pipeline/README.md` con enlaces a `CONFIG_ENTRENAMIENTO.md` y ejemplos de comandos `flujo-entrenamiento` y `flujo-procesamiento`.

**Checkpoint**: User Story 2 ejecutable con paquete entrenado válido y verificable de forma independiente.

---

## Phase 5: User Story 3 - Mantener trazabilidad y consistencia entre ambos flujos (Priority: P2)

**Goal**: Garantizar que procesamiento use la misma preparación registrada en entrenamiento, que las particiones no filtren datos entre splits y que cada resultado sea auditable por origen, modelo y configuración.

**Independent Test**: Ejecutar entrenamiento con configuración registrada, procesar un video y comprobar paridad de preparación, reproducibilidad de particiones/muestreo y trazabilidad completa de resultados y configuraciones efectivas.

### Pruebas de la historia

- [X] T037 [P] [US3] Ampliar `vision_pipeline/tests/test_flujos_particiones.py` con pruebas de no fuga global entre variantes, duplicados por hash, copias aumentadas y video original; verificar que ninguna variante cruza particiones y que `verificar_particiones` rechaza fugas y grupos no descritos.
- [X] T038 [P] [US3] Ampliar `vision_pipeline/tests/test_flujos_entrenamiento.py` con reproducibilidad: misma configuración, semilla y datos producen mismas particiones, índices de muestreo y copias aumentadas, y configuración efectiva con `id`/hash reproducible y campos de `data-model.md` sección 4.
- [X] T039 [P] [US3] Ampliar `vision_pipeline/tests/test_flujos_procesamiento.py` con trazabilidad: cada resultado identifica solicitud/secuencia, origen, modelo, hash del paquete y configuración aplicada; procesar con paquete entrenado usa exactamente la misma estrategia de muestreo, filtros, `hash_preprocesamiento` y versión de normalización del entrenamiento.
- [X] T040 [P] [US3] Escribir en `vision_pipeline/tests/test_flujos_informes.py` pruebas de cumplimiento de privacidad: las salidas de ejecución se escriben solo en raíces autorizadas ignoradas por Git, no se versionan videos/frames/keypoints/modelos/capturas reales y el repositorio no contiene artefactos reales generados por las pruebas.

### Implementación y correcciones de trazabilidad

- [X] T041 [US3] Revisar y ajustar `vision_pipeline/src/vision_pipeline/flujos/comun.py` y `flujos/configuracion.py` para que el hash canónico de preprocesamiento, normalización y configuración efectiva sea idéntico entre entrenamiento y procesamiento, y para que cualquier incompatibilidad de versión o hash se detecte antes de predecir.
- [X] T042 [US3] Revisar y ajustar `vision_pipeline/src/vision_pipeline/flujos/flujo_procesamiento.py` y `clasificacion/inferencia.py` para garantizar campos de trazabilidad completos en todos los estados (`reconocido`, `indeterminado`, `invalido`) y en cada ventana de stream.
- [X] T043 [US3] Revisar y ajustar `vision_pipeline/src/vision_pipeline/flujos/informes.py` y `flujos/flujo_entrenamiento.py` para que cada ejecución registre exclusiones, bloqueos operativos, cobertura, configuración efectiva y limitaciones de validación ausente de forma trazable a FR/SC, y refleje en la sección de evaluación las métricas no bloqueantes y observaciones de refinamiento definidas en T028.
- [ ] T044 [US3] Ejecutar y corregir inconsistencias detectadas en `vision_pipeline/tests/test_clasificacion_*.py` para mantener la regresión 006 sin cambios incompatibles de comportamiento.

**Checkpoint**: Ambos flujos comparten preparación, las particiones no filtran datos y los resultados son auditables de extremo a extremo.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Validación integral, documentación y compuertas de calidad finales.

- [X] T045 [P] Completar `vision_pipeline/tests/test_flujos_cli.py` con compatibilidad de todos los comandos heredados `python -m vision_pipeline.clasificacion.cli {auditar,particionar,entrenar,exportar,evaluar,inferir,probar-video,multiplicadores}` y nuevos subcomandos de la CLI principal.
- [X] T046 [P] Revisar y completar documentación en español en `CONFIG_ENTRENAMIENTO.md`, `vision_pipeline/README.md` y `ejecuciones-modelo/PLANTILLA_INFORME.md`, incluyendo todas las rutas, campos, valores permitidos, comandos, ubicación de informes y procedimiento de capturas.
- [X] T047 Ejecutar `python -m compileall -q src tests` desde `vision_pipeline/` y corregir cualquier error de compilación.
- [ ] T048 Ejecutar la suite completa `pytest` desde `vision_pipeline/` con el entorno aislado Python 3.11 que incluye `.[clasificacion,dev]`; documentar si alguna prueba se omite por falta de dependencias y corregir fallos.
- [ ] T049 Ejecutar los escenarios de `specs/007-flujos-entrenamiento-procesamiento/quickstart.md` con datos sintéticos y directorios temporales, verificando paquete, informe, gráficos, capturas, procesamiento de video, stream por archivo, errores y ausencia de contaminación de Git.
- [ ] T050 Verificar con `git status --ignored` que no se versionan videos, frames, keypoints, pesos, `.tflite`, datasets, ejecuciones reales ni capturas personales, y que solo se agregan plantillas/configuración/código/documentación.
- [ ] T051 Ejecutar el benchmark de inferencia del flujo de procesamiento (`vision_pipeline/benchmarks/benchmark_pipeline.py` o benchmark específico documentado), documentar en `vision_pipeline/benchmarks/README.md` el entorno de referencia y las condiciones de medición (hardware, versiones Python/TensorFlow, secuencias, repeticiones) y registrar latencia desde el último keyframe y tasa de procesamiento para verificar SC-007 (≥95 % < 1 s) y la Constitución IV.
- [X] T052 [P] Revisar y actualizar los diagramas UML de componentes, despliegue y secuencias de `specs/007-flujos-entrenamiento-procesamiento/plan.md` y la matriz de trazabilidad de validación respecto a la implementación final, conforme a la Constitución V.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: Sin dependencias; puede iniciar de inmediato.
- **Foundational (Phase 2)**: Depende de Setup y bloquea las historias de usuario.
- **User Story 1 (Phase 3, P1)**: Depende de Phase 2; es el MVP y no depende de US2/US3.
- **User Story 2 (Phase 4, P1)**: Depende de Phase 2; para pruebas de integración con paquete real entrenado requiere el artefacto de US1, pero puede desarrollarse con paquetes sintéticos válidos.
- **User Story 3 (Phase 5, P2)**: Depende de Phase 2 y se verifica sobre implementaciones de US1/US2.
- **Polish (Phase 6)**: Depende de todas las historias y del núcleo.

### User Story Dependencies

- **US1 (P1)**: Independiente tras Phase 2; entrega flujo de entrenamiento completo con informe y gráficos.
- **US2 (P1)**: Independiente tras Phase 2 con paquete de prueba; integra con paquete de US1 para validación final.
- **US3 (P2)**: Transversal de verificación; requiere los artefactos funcionales de US1 y US2.

### Within Each User Story

- Las pruebas se escriben y deben fallar antes de la implementación correspondiente.
- Entidades/configuración antes de servicios; servicios antes de CLI; integración al final.
- Respetar el orden de tareas cuando exista dependencia de archivo.

### Parallel Opportunities

- T002, T003, T004 y T005 son paralelizables en Phase 1.
- T006, T007, T008 y T009 son paralelizables en Phase 2; T015, T016 y T017 también entre sí tras T010–T014 según archivo.
- T018, T019, T020 y T021 son paralelizables en US1; T024 es paralelizable con T022/T023/T025/T026.
- T029, T030 y T031 son paralelizables en US2; T036 es paralelizable con T032–T035.
- T037, T038, T039 y T040 son paralelizables en US3.
- T045, T046, T051 y T052 son paralelizables en Polish.

---

## Parallel Example: User Story 1

```bash
# Pruebas de US1 en paralelo:
Task: "T018 test_flujos_aumentacion.py"
Task: "T019 test_flujos_entrenamiento.py (ampliar)"
Task: "T020 test_flujos_informes.py"
Task: "T021 pruebas flujo-entrenamiento en test_flujos_cli.py"

# Implementaciones en archivos distintos:
Task: "T022 aumentacion.py"
Task: "T024 graficos.py"
Task: "T027 CONFIG_ENTRENAMIENTO.md"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Completar Phase 1: Setup.
2. Completar Phase 2: Foundational (bloqueante).
3. Completar Phase 3: User Story 1.
4. **STOP and VALIDATE**: ejecutar `flujo-entrenamiento` con datos sintéticos y verificar paquete, informe, gráficos, capturas y no bloqueo por exactitud.
5. Continuar con US2 y US3.

### Incremental Delivery

1. Setup + Foundational → núcleo compartido estable.
2. US1 → flujo de entrenamiento con informe y gráficos (MVP).
3. US2 → flujo de procesamiento con video y stream.
4. US3 → trazabilidad y consistencia verificadas entre ambos.
5. Polish → suite completa, quickstart y verificación de privacidad/Git.

---

## Notes

- `[P]` indica archivos distintos sin dependencias pendientes.
- `[US1]`, `[US2]`, `[US3]` conservan trazabilidad con `spec.md`.
- La exactitud y métricas de entrenamiento se reportan y grafican como línea base para refinamiento iterativo; no son bloqueantes para la aceptación.
- Las pruebas deben preferir datos sintéticos o autorizados fuera de Git y usar directorios temporales o ignorados.

## Phase 7: Convergence

- [ ] T053 Ejecutar el benchmark de inferencia en el entorno de referencia y registrar latencia P95, porcentaje de secuencias bajo 1 s, tasa de procesamiento, hardware, versiones, datos y repeticiones según SC-007 y la Constitución IV (partial, CRITICAL).
- [ ] T054 Preparar un entorno Python 3.11 con `.[clasificacion,dev]`, ejecutar la suite completa y las pruebas de regresión 006, corregir fallos y conservar evidencia reproducible de los resultados según la Constitución III/IV (partial, CRITICAL).
- [X] T055 Completar pruebas de procesamiento para paquetes ausentes/corruptos/incompatibles, estrategia y normalización registradas, trazabilidad de todos los estados y ventanas de stream de 1 s, incluyendo ventanas incompletas, conforme a FR-012–018 y SC-005/006/009/010 (partial, HIGH).
- [X] T056 Añadir una prueba de éxito de `flujo-entrenamiento` por CLI con configuración y salidas temporales, comprobando código de salida, paquete, configuración efectiva e informe conforme a US1/AC1 y SC-001/011 (partial, HIGH).
- [ ] T057 Ejecutar los escenarios de quickstart de entrenamiento, video y stream con datos sintéticos y directorios temporales; comprobar informe, paquete, errores, trazabilidad y ausencia de salidas parciales conforme a US1/AC1, US2/AC1 y SC-001/005/006/011 (partial, HIGH).


## Phase 8: Convergence

- [X] T058 Añadir pruebas con paquete de flujo válido para comprobar que el procesamiento reconstruye exactamente filtros, hash de preprocesamiento, estrategia y normalización registrados, y rechaza hash/versiones incompatibles antes de invocar el clasificador según FR-014/015 y SC-005 (partial, HIGH).


## Phase 9: Convergence

- [X] T059 Añadir una prueba de revisión de diez resultados de procesamiento que verifique en cada uno glosa o motivo de indeterminación, origen, versión del modelo y configuración aplicada conforme a SC-009 (partial, HIGH).


## Phase 10: Convergence

- [X] T060 Añadir una prueba de integración que obtenga diez resultados a través de `procesar_stream` con captura y preparación sintéticas, incluyendo resultados reconocidos e indeterminados, y compruebe glosa o motivo, origen, versión del modelo y configuración aplicada en cada ventana según SC-009 (partial, HIGH).

