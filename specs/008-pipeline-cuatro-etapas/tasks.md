# Tasks: Pipeline local en cuatro etapas aisladas

## Phase 1: Contratos, base y seguridad

- [X] T001 [P] Añadir pruebas de esquema y validación del manifest, campos `{path, kind, sha256}` obligatorios, invariantes `finished_at`/`error` por estado (incluido `incompleto`), escritura atómica e interrupción en `vision_pipeline/tests/test_etapas_manifests.py`.
- [X] T002 [P] Añadir pruebas de configuración de etapas, perfiles CPU/GPU, comandos CLI e inclusión en `.gitignore` de `dataset_augmented/`, `dataset_augmented_*/` y `.venv-*/` en `vision_pipeline/tests/test_etapas_cli.py`.
- [X] T003 Añadir pruebas de seguridad de reemplazo restringido, preservación de la salida previa ante fallo o interrupción y rechazo de ejecuciones concurrentes sobre la misma salida en `vision_pipeline/tests/test_etapas_manifests.py` (depende de T001 por compartir archivo).
- [X] T004 [P] Añadir pruebas de validación de manifest y contratos de etapa anterior (estado incompleto, versión incompatible, hashes obligatorios y estructura de entradas/salidas) en `vision_pipeline/tests/test_etapas_contratos.py`.
- [X] T005 [P] Añadir pruebas y verificación de instalación aislada por extra y lock, y ausencia de dependencias exclusivas cruzadas en `vision_pipeline/tests/test_etapas_entornos.py`.
- [X] T006 Implementar manifest JSON 1.0 con entradas/salidas `{path, kind, sha256}`, validación de invariantes por estado (incluido `incompleto`), escritura atómica y bloqueo exclusivo por salida en `vision_pipeline/src/vision_pipeline/etapas/manifests.py`, `vision_pipeline/src/vision_pipeline/etapas/bloqueo.py` y `specs/008-pipeline-cuatro-etapas/contracts/manifest.schema.json`.
- [X] T007 Definir configuración de las cuatro etapas y perfiles CPU/GPU en `vision_pipeline/config/etapas.json` y su validación en `vision_pipeline/src/vision_pipeline/etapas/configuracion.py`.
- [X] T008 Actualizar `.gitignore` para `dataset_augmented/`, `dataset_augmented_*/` y `.venv-*/`.
- [X] T009 Reorganizar `vision_pipeline/pyproject.toml`: mover dependencias exclusivas de `[project].dependencies` a extras aislados por etapa, definir la estrategia de locks por perfil y dejar `clasificacion` como extra legado no usado por 008.

## Phase 2: US1 Preprocesamiento y extracción

- [X] T010 [US1] Añadir pruebas de reemplazo transaccional de `dataset_out`, estrategia única, manifest, errores, casos límite (dataset vacío/corrupto, muestra sin keypoints suficientes, dependencia opcional ausente), rechazo de concurrencia sobre `dataset_out` y rendimiento (latencia p95 contra línea base p95 con regresión máxima del 20 %; latencia media y tasa como métricas informativas) en `vision_pipeline/tests/test_etapa_preprocesamiento.py`.
- [X] T011 [US1] Añadir extra `preprocesamiento`, archivo de requisitos y lock en `vision_pipeline/pyproject.toml`, `vision_pipeline/requirements/preprocesamiento.in` y `vision_pipeline/requirements/preprocesamiento.lock`.
- [X] T012 [US1] Implementar ejecución única de estrategia, generación en temporal, validación, sustitución final de `dataset_out`, bloqueo exclusivo y registro de `rendimiento` en `vision_pipeline/src/vision_pipeline/etapas/preprocesamiento.py`.

## Phase 3: US2 Aumentación, gráficos y splits

- [X] T013 [US2] Añadir pruebas de aumentación solo en entrenamiento, original único en validación/prueba, gráficos por muestra/variante, no fuga entre splits, fallos con manifest `fallido`/`incompleto`, rechazo de concurrencia sobre `dataset_augmented`, transformación fuera de rango y gráfico sin puntos visibles en `vision_pipeline/tests/test_etapa_aumentacion.py`.
- [X] T014 [US2] Añadir extra, archivo de requisitos y lock de aumentación en `vision_pipeline/pyproject.toml`, `vision_pipeline/requirements/aumentacion.in` y `vision_pipeline/requirements/aumentacion.lock`.
- [X] T015 [P] [US2] Implementar aumentación reutilizando `flujos/aumentacion.py`: original para todas las muestras, variantes aumentadas solo para el split de entrenamiento y bloqueo exclusivo de `dataset_augmented` en `vision_pipeline/src/vision_pipeline/etapas/aumentacion.py`.
- [X] T016 [P] [US2] Generar gráficos cartesianos por muestra y variante en `vision_pipeline/src/vision_pipeline/etapas/graficos.py`.
- [X] T017 [P] [US2] Implementar particiones agrupadas por origen reutilizando `clasificacion/particiones.py`, con salida estructural y manifest que identifiquen los splits en `vision_pipeline/src/vision_pipeline/etapas/particiones.py`.

## Phase 4: US3 Entrenamiento y perfiles CPU/GPU

- [X] T018 [US3] Añadir pruebas de configuración, artefactos, informe, exportación fallida sin paquete parcial, rechazo de concurrencia sobre la salida de entrenamiento y casos límite (split sin ejemplos de una clase, clases insuficientes, falta de dependencia opcional o memoria con error accionable) en `vision_pipeline/tests/test_etapa_entrenamiento.py`.
- [X] T019 [US3] Añadir pruebas de resolución e instalación con locks de perfiles CPU/GPU, rechazo de extras combinados, plataforma/hardware no compatible y trazabilidad de versiones en `vision_pipeline/tests/test_etapas_entrenamiento_perfiles.py`.
- [X] T020 [US3] Definir extras mutuamente excluyentes `entrenamiento-cpu` (`tensorflow>=2.22,<2.23`) y `entrenamiento-gpu` (`tensorflow-cuda13[and-cuda]>=2.22.1,<2.23; sys_platform == 'linux'`) con `requirements/entrenamiento-cpu.in`, `requirements/entrenamiento-cpu.lock`, `requirements/entrenamiento-gpu.in` y `requirements/entrenamiento-gpu.lock`, fijando Keras y NumPy compatibles; documentar `clasificacion` como legado.
- [X] T021 [US3] Conectar dataset aumentado, parámetros epochs/learning rate, bloqueo exclusivo de la salida de entrenamiento y manifiesto con el entrenador existente en `vision_pipeline/src/vision_pipeline/etapas/entrenamiento.py`.
- [X] T022 [US3] Implementar selección y validación del perfil `cpu`/`gpu` y registro de perfil y versiones efectivas en `configuration` y `dependencies` del manifest en `vision_pipeline/src/vision_pipeline/etapas/entrenamiento.py` y `config/etapas.json`.
- [X] T023 [US3] Implementar corrección o workaround de exportación TFLite para Windows y los perfiles CPU/GPU, o documentar y acotar la limitación en la especificación; validar que no se publique paquete parcial y que el paquete cargue con runtime TFLite ligero.

## Phase 5: US4 Inferencia independiente

- [ ] T024 [US4] Añadir pruebas de compatibilidad de paquete y video externo, validación del manifest de entrenamiento, ejecución en entorno limpio con runtime TFLite ligero, fallos con manifest `fallido`/`incompleto`, rechazo de concurrencia sobre la salida de inferencia, video corrupto o incompatible y rendimiento (latencia p95 contra línea base p95 con regresión máxima del 20 %; latencia media y tasa como métricas informativas) en `vision_pipeline/tests/test_etapa_inferencia.py`.
- [X] T025 [US4] Añadir perfil de inferencia con runtime TFLite ligero sin TensorFlow/Keras de entrenamiento en `vision_pipeline/pyproject.toml`, `vision_pipeline/requirements/inferencia.in` y `vision_pipeline/requirements/inferencia.lock`.
- [X] T026 [US4] Conectar inferencia de video externo, manifest, bloqueo exclusivo y registro de `rendimiento` en `vision_pipeline/src/vision_pipeline/etapas/inferencia.py`.

## Phase 6: Integración, E2E, documentación y UML

- [ ] T027 [P] Añadir prueba E2E entrenamiento→transferencia con verificación de hashes→inferencia en entorno limpio con video sintético en `vision_pipeline/tests/test_etapas_e2e.py`.
- [X] T028 Registrar comandos de etapas en `vision_pipeline/src/vision_pipeline/cli.py` y `vision_pipeline/src/vision_pipeline/etapas/__init__.py`.
- [X] T029 Documentar entornos, perfiles CPU/GPU, archivos lock, mapeo canónico etapa↔comando↔`stage`, ejecución manual, reanudación/reemplazo transaccional, transferencia de artefactos con hashes, manifests y exportables en `vision_pipeline/README.md`.
- [X] T030 Mantener actualizados los diagramas UML de componentes, despliegue y flujos (incluidos bloqueo y rendimiento) en `specs/008-pipeline-cuatro-etapas/diagrams/` ante cambios de interfaz.
- [ ] T031 Ejecutar pruebas definidas y documentar resultados, mediciones de rendimiento de preprocesamiento e inferencia (sin exigir rendimiento a aumentación/entrenamiento) y bloqueos de exportación/inferencia en `specs/008-pipeline-cuatro-etapas/quickstart.md`.

## Dependencias

`T001` precede a `T003` por compartir `test_etapas_manifests.py`; `T001`, `T002`, `T004` y `T005` pueden avanzar en paralelo y preceden a `T006`–`T009`. Estas bases preceden a las cuatro historias. En cada fase las pruebas se definen antes de la implementación: `T010` antes de `T011`–`T012`, `T013` antes de `T014`–`T017`, `T018`–`T019` antes de `T020`–`T023` y `T024` antes de `T025`–`T026`. Orden de etapas: US1 → US2 → US3 → US4. `T015`–`T017` pueden avanzar en paralelo tras `T013` sobre archivos distintos (`aumentacion.py`, `graficos.py`, `particiones.py`). `T027` precede a `T028`; `T029`–`T031` integran y documentan las cuatro etapas.

## Estrategia

MVP: US1 y manifests. Luego US2, que genera el contrato de entrada del entrenamiento; US3 y US4 dependen de ese contrato. Pruebas sintéticas, de contratos, de concurrencia y de rendimiento (solo preprocesamiento e inferencia) preceden a las implementaciones según la constitución. Los diagramas UML de diseño ya están en `specs/008-pipeline-cuatro-etapas/diagrams/`.

## Phase 7: Convergence

- [ ] T032 Validar la conversión TFLite real en los perfiles CPU y GPU, modos puntos y regiones, carga del artefacto con `ai-edge-litert` y ausencia de paquete parcial ante fallo, registrando resultados reproducibles per FR-008 y US3/AC2 (partial).
- [ ] T033 Ampliar `vision_pipeline/tests/test_etapa_inferencia.py` para ejecutar LiteRT real con un paquete compatible y comprobar manifests de entrenamiento inválido/incompleto, video corrupto, salida transaccional y registro de rendimiento per FR-009, FR-010 y US4/AC1–2 (partial).
- [ ] T034 Crear `vision_pipeline/tests/test_etapas_e2e.py` que entrene con datos sintéticos, transfiera el paquete y manifest con verificación SHA-256 y ejecute inferencia en un entorno limpio con un video sintético per SC-006 y US4/Independent Test (missing).
- [ ] T035 Ejecutar mediciones de preprocesamiento e inferencia contra la línea base bajo condiciones documentadas y registrar latencia media/p95, tasa, equipo, sistema operativo, carga y resultado de la regla p95 ≤ línea base × 1.20 en `specs/008-pipeline-cuatro-etapas/quickstart.md` per FR-014 y plan: rendimiento (partial).

## Phase 8: Convergence

- [ ] T036 Verificar SC-001 y FR-002 instalando los locks en entornos limpios para preprocesamiento, aumentación, entrenamiento CPU e inferencia (y entrenamiento GPU en Linux); ejecutar el arranque de CLI de cada etapa y comprobar que los entornos no incorporan dependencias exclusivas de otras etapas, con resultados reproducibles documentados en `specs/008-pipeline-cuatro-etapas/quickstart.md` per SC-001, FR-002 y plan: aislamiento de entornos (partial).
