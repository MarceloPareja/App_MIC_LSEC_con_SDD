# Tasks: Clasificador de glosas individuales

**Input**: [plan.md](./plan.md), [spec.md](./spec.md), [research.md](./research.md), [data-model.md](./data-model.md), [contrato de entrada y salida](./contracts/entrada-salida.md), [contrato de evaluación](./contracts/evaluacion.md), [quickstart.md](./quickstart.md)

**Organización**: Implementación incremental de las dos historias. Las rutas son relativas a la raíz del repositorio. Las pruebas se escriben antes del código correspondiente y se comprueba que fallen por el comportamiento ausente.

## Fase 1 — Preparación

- [X] T001 Añadir el entorno de entrenamiento Python 3.11 y las dependencias fijadas de TensorFlow/Keras y pruebas en vision_pipeline/pyproject.toml.
- [X] T002 [P] Crear la configuración de semillas, umbrales, modo de entrada, lista ordenada de puntos y mapa de equivalencias revisadas en vision_pipeline/config/clasificacion.json.
- [X] T003 [P] Crear el paquete vision_pipeline/src/vision_pipeline/clasificacion/__init__.py y documentar su API pública inicial.

## Fase 2 — Base compartida

**Objetivo**: fijar los contratos internos usados por preparación, inferencia y entrenamiento. Completar antes de las historias.

### Pruebas primero

- [X] T004 [P] Definir pruebas de esquemas 1.0/1.1, correspondencia FrameRecord/keypoints y configuración Holistic en vision_pipeline/tests/test_clasificacion_datos.py. Comparar tensores preparados equivalentes con formatos sintéticos y una muestra autorizada local cuando esté disponible.
- [X] T005 [P] Definir pruebas del orden de 450 valores, diez pasos, lateralidad, máscaras, encuadre y una mano ausente en vision_pipeline/tests/test_clasificacion_preparacion.py.

### Implementación

- [X] T006 Definir modelos de muestra, secuencia, paquete y resultado en vision_pipeline/src/vision_pipeline/clasificacion/datos.py. Los grupos son pose, face, left_hand y right_hand. Los estados son reconocido, indeterminado e inválido.
- [X] T007 [P] Implementar adaptadores de index.csv, keypoints 1.0, metadatos 1.0/1.1 y FrameRecord 1.0 en vision_pipeline/src/vision_pipeline/clasificacion/importacion.py. Validar Holistic y dimensiones. Resolver salidas dentro de dataset_out y originales dentro de raíces autorizadas configurables; rechazar escapes.
- [X] T008 Implementar selección temporal reproducible, normalización por hombros y máscaras en vision_pipeline/src/vision_pipeline/clasificacion/preparacion.py. Usar 48 puntos para manos y brazos y 42 para cara y torso, cinco valores por punto. Calcular cobertura por grupo, enmascarar ausentes y rechazar índices duplicados y valores no finitos.
- [X] T009 Verificar las pruebas de datos y preparación y la regresión del pipeline en vision_pipeline/tests/test_clasificacion_datos.py y vision_pipeline/tests/test_clasificacion_preparacion.py.

**Punto de control**: contratos y tensores comunes disponibles. T007 y T008 requieren los modelos de T006.

## Fase 3 — Historia 1 — Identificar una seña individual (P1)

**Objetivo**: recibir una secuencia delimitada, ejecutar un paquete TFLite y devolver glosa, confianza, cobertura y estado trazable.

**Prueba independiente**: cargar un paquete de prueba con vocabulario conocido y comprobar reconocimiento, abstención y entrada inválida. La inferencia local debe coincidir con las salidas de referencia del modelo.

### Pruebas primero

- [X] T010 [P] [US1] Definir pruebas de estados, umbrales, versión y hash del paquete en vision_pipeline/tests/test_clasificacion_inferencia.py con un intérprete simulado.
- [X] T011 [P] [US1] Definir pruebas de recortes de keyframes sin esqueletos, alineación con keypoints, máscaras, imágenes ausentes o renderizadas y ambas firmas TFLite en vision_pipeline/tests/test_clasificacion_regiones.py.
- [X] T012 [P] [US1] Definir pruebas de formas, vocabulario variable y estados para puntos y regiones en vision_pipeline/tests/test_clasificacion_contrato.py.
- [X] T013 [P] [US1] Definir una prueba de Interpreter con paquete sintético y vector de referencia en vision_pipeline/tests/test_clasificacion_interprete.py.

### Implementación

- [X] T014 [US1] Implementar recortes de manos y cara a partir de keyframes sin renderizar, con preprocesamiento versionado, relleno, escala de grises y máscara en vision_pipeline/src/vision_pipeline/clasificacion/regiones.py.
- [X] T015 [US1] Implementar en vision_pipeline/src/vision_pipeline/clasificacion/inferencia.py la carga y ejecución del intérprete TFLite para las firmas de puntos y regiones. Invocar la validación del paquete de T017 antes de cargar el intérprete. Validar nombres, tipos y formas de los tensores recibidos.
- [X] T016 [US1] Completar la decisión de estado y cobertura en vision_pipeline/src/vision_pipeline/clasificacion/inferencia.py. Conservar secuencia_id y version_modelo, devolver glosa nula ante evidencia insuficiente o confianza baja.
- [X] T017 [US1] Implementar en vision_pipeline/src/vision_pipeline/clasificacion/inferencia.py la validación del paquete antes de cargar el intérprete. Comprobar hash, versión, vocabulario y compatibilidad del contrato; informar errores recuperables.
- [X] T018 [US1] Exponer la interfaz local para secuencias del pipeline MediaPipe en vision_pipeline/src/vision_pipeline/clasificacion/importacion.py. Comunicar errores recuperables sin conectar la app.
- [X] T019 [US1] Exponer la inferencia de secuencias por CLI en vision_pipeline/src/vision_pipeline/clasificacion/cli.py y verificar el contrato con las pruebas de esta historia.

**Punto de control**: inferencia verificable con un paquete de prueba. La paridad del modelo entrenado se verifica en US2.

## Fase 4 — Historia 2 — Entrenar y comprobar el clasificador (P2)

**Objetivo**: auditar los dos subconjuntos, entrenar la red, exportar TFLite y evaluar sobre prueba reservada.

**Prueba independiente**: entrenar con datos sintéticos, recargar el paquete y comprobar particiones, métricas y paridad. La aceptación del 80% requiere además datos reales elegibles y revisión humana.

### Pruebas primero

- [X] T020 [P] [US2] Definir pruebas de hashes, unión única por sample_id con el manifiesto léxico, etiquetas originales y limpias, procedencia de carpetas y conflictos en vision_pipeline/tests/test_clasificacion_auditoria.py.
- [X] T021 [P] [US2] Definir pruebas de partición por video y hash en vision_pipeline/tests/test_clasificacion_particiones.py. Cubrir copias, recodificaciones con origen verificable, conflictos entre clases, mínimo de tres grupos y ausencia de fugas.
- [X] T022 [P] [US2] Definir pruebas de red 7/3, multiplicadores iniciales y salida softmax en vision_pipeline/tests/test_clasificacion_red.py.
- [X] T023 [P] [US2] Definir pruebas de conversión y paridad Keras/TFLite para ambas firmas en vision_pipeline/tests/test_clasificacion_tflite.py.
- [X] T024 [P] [US2] Definir pruebas de accuracy, precision, recall, F1, soporte y matriz con indeterminados en vision_pipeline/tests/test_clasificacion_evaluacion.py.

### Implementación

- [X] T025 [US2] Implementar auditoría en vision_pipeline/src/vision_pipeline/clasificacion/auditoria.py. Verificar raíces y hashes de originales, unir el manifiesto léxico por sample_id y contrastar etiquetas. Registrar procedencia de frutas, revisión humana y uniform válido. Regenerar o excluir con motivo.
- [X] T026 [US2] Implementar particiones en vision_pipeline/src/vision_pipeline/clasificacion/particiones.py. Agrupar globalmente variantes, hashes y recodificaciones con origen verificable. Resolver o excluir conflictos, exigir tres grupos y aplicar el redondeo del contrato. Registrar limitaciones y semilla.
- [X] T027 [US2] Implementar LSTM ReLU con compuertas sigmoidales, ramas 7/3, multiplicadores entrenables y capas ReLU, dropout y softmax en vision_pipeline/src/vision_pipeline/clasificacion/red.py. Incorporar el codificador convolucional opcional por regiones.
- [X] T028 [US2] Implementar entrenamiento en vision_pipeline/src/vision_pipeline/clasificacion/entrenamiento.py. Fijar semillas y seleccionar confianza y mínimos de cobertura solo en validación, maximizando F1 macro con indeterminados y desempate por cobertura de predicciones. Congelar valores antes de prueba.
- [X] T029 [US2] Implementar exportación float32 de puntos y de regiones en paquetes distintos en vision_pipeline/src/vision_pipeline/clasificacion/exportacion.py. Guardar firmas, vocabulario, orden de puntos, umbrales, multiplicadores y hash.
- [X] T030 [US2] Verificar conversión, operadores y paridad de ambas firmas en vision_pipeline/tests/test_clasificacion_tflite.py mediante el intérprete local.
- [X] T031 [US2] Implementar métricas e informe en vision_pipeline/src/vision_pipeline/clasificacion/evaluacion.py. Contar indeterminados como errores, registrar cobertura, exclusiones y soporte, y declarar la limitación de separar solo por video.
- [X] T032 [US2] Añadir comandos de auditoría, partición, entrenamiento, exportación, evaluación y consulta de multiplicadores en vision_pipeline/src/vision_pipeline/clasificacion/cli.py después de T019 y T025 a T031.
- [X] T033 [US2] Ejecutar el flujo sintético y contrastar un vector exportado con la inferencia local en vision_pipeline/tests/test_clasificacion_interprete.py.
- [X] T034 [US2] Registrar la revisión humana y ejecutar evaluación reservada en vision_pipeline/src/vision_pipeline/clasificacion/evaluacion.py. Verificar 80%, cobertura y diez resultados trazables según SC-005.

**Punto de control**: informe reproducible con evidencia de particiones y revisión. Las variantes de entrenamiento pueden ampliarse dentro de su partición. WER y oraciones quedan fuera del alcance.

## Fase 5 — Verificación transversal

- [X] T035 [P] Medir p50/p95 y tasa del pipeline Holistic, preparación e inferencia por separado. Para SC-004 medir con reloj monotónico desde la disponibilidad del último keyframe y sus keypoints hasta la emisión del resultado. Ampliar vision_pipeline/benchmarks/benchmark_pipeline.py y vision_pipeline/tests/test_clasificacion_rendimiento.py. Registrar proporción menor de un segundo, equipo, configuración y calentamiento.
- [X] T036 [P] Actualizar la guía de instalación y ejecución en vision_pipeline/README.md y specs/006-clasificador-glosas/quickstart.md con comandos verificados y límites de privacidad.
- [X] T037 Compilar los módulos y pruebas Python con compileall y ejecutar regresión según specs/006-clasificador-glosas/quickstart.md antes de integrar. Corregir fallos y repetir las comprobaciones. Registrar resultados, entorno y limitaciones sin incluir videos ni datos personales en Git.
- [X] T038 Revisar diagramas y trazabilidad de componentes, despliegue y secuencia en specs/006-clasificador-glosas/plan.md frente al código entregado.

## Dependencias y orden

Implementar T017 antes de T015. T015 utiliza la validación del paquete de T017 antes de cargar el intérprete TFLite.

Fase 1 → Fase 2 → US1 y US2 → Fase 5.

US1 necesita los contratos compartidos. US2 puede iniciar auditoría, pruebas y red tras la base. T030 requiere T029. La prueba del intérprete con el modelo entrenado requiere US1 y la exportación de US2. T034 requiere revisión humana y una partición válida. T037 se ejecuta al finalizar las historias.

## Oportunidades de trabajo paralelo

- Preparación: T002 y T003.
- Base: T004 y T005. T007 y T008 pueden avanzar tras T006.
- US1: T010 a T013 preparan pruebas en archivos distintos. T014 y T015 pueden avanzar tras las pruebas y la base.
- US2: T020 a T024 preparan pruebas en archivos distintos. T025 y T027 pueden avanzar tras las pruebas. T026 depende de T025.
- Verificación: T035 y T036 pueden avanzar en paralelo una vez integradas las historias.

## Estrategia de entrega

El MVP comprende las fases 1 y 2 y US1 con un paquete de prueba. Validar los estados y el contrato local de MediaPipe antes de integrar US2. Después entrenar, exportar y comprobar el modelo real con las particiones congeladas. La meta del 80% permanece pendiente hasta contar con evidencia válida.

## Notas

Las marcas [P] señalan tareas que pueden ejecutarse en paralelo cuando se cumplen sus prerrequisitos. No ejecutar simultáneamente cambios sobre el mismo archivo. Los datos personales y modelos entrenados se almacenan fuera del control de versiones.

## Evidencia de ejecución (2026-12-23)

- `..\.venv\Scripts\python.exe -m compileall -q src tests`: correcto, sin errores de compilación.
- `pytest` sobre los 12 archivos `tests/test_clasificacion_*.py` (79 funciones de prueba, incluida la integración sintética de la CLI completa): correcto, código de salida 0.
- Regresión completa de `vision_pipeline/tests/test_*.py` (pipeline existente + clasificador): correcta, código de salida 0.
- Flujo sintético fuera de Git: auditoría (9 muestras elegibles, 3 clases) → partición con semilla 42 → entrenamiento → exportación TFLite → evaluación reservada con 3 resultados trazables y sin bloqueos → inferencia → 10 multiplicadores. El flujo termina correctamente; la exactitud obtenida con datos sintéticos no se usa como evidencia de SC-002.
- Entorno usado: Python 3.13.17, NumPy 2.5.4, Pydantic 2.14.3, pytest 9.2.0, TensorFlow 2.21.0 y Keras 3.15.1. El extra `clasificacion` de `pyproject.toml` deja fijado el entorno objetivo Python 3.11 con TensorFlow 2.16.1 y Keras 3.3.3; ese entorno aislado no se ejecutó localmente en esta sesión.

### Límites de aceptación

- SC-002 (≥80% de exactitud con indeterminadas como errores) permanece **pendiente**: requiere datos reales autorizados, al menos tres videos independientes por glosa, partición congelada y revisión humana registrada en `revision_humana.json`. Las pruebas y el flujo sintético solo acreditan la implementación.
- La medición definitiva de SC-004 con un paquete TFLite real y una secuencia real autorizada en el equipo de referencia queda pendiente; el benchmark y sus pruebas de reloj, percentiles y tasa <1 s están implementados.
- La separación por video/hash no demuestra generalización entre intérpretes; no se versionan videos, keypoints reales, pesos entrenados ni paquetes.

## Phase 6: Convergence

- [X] T039 Corregir `vision_pipeline/benchmarks/benchmark_pipeline.py` para cargar la secuencia con `cargar_secuencia_suelta` de `vision_pipeline.clasificacion.importacion` (el símbolo importado `_cargar_secuencia_suelta` no existe en `clasificacion.cli`), quitar `--source` de los comandos documentados o admitirlo en el script, y añadir una prueba que ejecute el modo `--paquete --secuencia` y verifique la emisión de `benchmark_clasificacion.json` para SC-004 per SC-004 (partial).
- [X] T040 Endurecer `construir_informe` en `vision_pipeline/src/vision_pipeline/clasificacion/evaluacion.py` para exigir revisión humana con `muestra_por_clase` positivo por clase y desacuerdos registrados y resueltos o excluidos, bloqueando `aceptable`/`cumple_sc002` si falta evidencia; actualizar `test_clasificacion_evaluacion.py`, que hoy acepta `{"realizada": true}` como suficiente per FR-014 (partial).
- [X] T041 Validar en `evaluar_paquete`/`construir_informe` y en `cmd_evaluar` que el manifiesto de particiones está congelado y cumple `verificar_particiones` (semilla, `hash_asignaciones`, sin fugas y con grupos independientes por clase en las tres particiones) antes de declarar `aceptable`; añadir bloqueos y pruebas con particiones inválidas o sin congelar per FR-013 (partial).
- [X] T042 Usar en la inferencia de regiones la configuración `paquete.regiones` (tamaño, margen, conversión de color y preprocesamiento) en lugar de la configuración local, y validar su compatibilidad al cargar el paquete; retirar la conversión a gris fija o hacerla dependiente de `modo_color`, con pruebas de paridad ante configuración local distinta per FR-005 (partial).
- [X] T043 Propagar a `casos` y a `resultados_trazables` del informe el video de origen de cada muestra (`video_path`, `video_sha256`, `subset`, `variante` u `origen_id` disponibles en `inventario.json`) y añadir una prueba de que cada resultado emitido permite identificar el video de origen per SC-005 (partial).
- [X] T044 Justificar y documentar `vision_pipeline/src/vision_pipeline/clasificacion/video_externo.py`, el comando `probar-video`, sus pruebas y su sección en quickstart/README dentro de plan.md (rutas, diagramas UML, flujo y privacidad), o retirarlos si contradicen la restricción del plan de no procesar videos completos per plan:source paths / Constitution V (unrequested).
- [X] T045 Rechazar en el modo regiones las imágenes de `FrameRecord` sin procedencia verificable dentro de la raíz de salidas autorizada, validando `cuadro.imagen` en `adaptar_frame_record`/`recortar_regiones` y añadiendo pruebas de rutas ajenas al dataset per FR-005 (partial).
- [X] T046 Exigir en el modelo `Resultado` de `datos.py` un `motivo` no vacío cuando `estado` es `indeterminado` o `invalido`, y actualizar las pruebas de contrato para cubrir la validación per US1/AC3 (partial).

## Phase 7: Convergence

- [X] T047 Validar en `verificar_particiones` que ningún hash ni origen no vacío se comparta entre grupos distintos (incluidas fugas entre particiones y duplicados dentro de la misma) y rechazar en `particionar_inventario` los inventarios cuyos grupos distintos compartan hash u origen antes de contar videos independientes; añadir pruebas en `test_clasificacion_particiones.py` y `test_clasificacion_evaluacion.py` que recalculen `hash_asignaciones` tras inyectar la fuga para comprobar que el informe bloquea `aceptable` per FR-008, SC-003, T041 (partial).
- [X] T048 Verificar en `evaluar_paquete`/`construir_informe` y en `cmd_evaluar` que las muestras evaluadas pertenecen a la partición reservada `prueba` del manifiesto congelado (usando `grupos[].sample_ids`/`variantes`), que ninguna proviene de entrenamiento o validación, que las clases del manifiesto coinciden con el vocabulario del paquete y que todos los grupos de prueba de las clases evaluadas están representados; bloquear `aceptable`/`cumple_sc002` si `--particion` no es `prueba` o falta cobertura de prueba, y añadir pruebas con resultados de entrenamiento, identificadores inventados y grupos de prueba omitidos per FR-013, contracts/evaluacion.md (partial).
- [X] T049 Validar en `cmd_entrenar`/`_preparar_conjuntos` el manifiesto `particiones.json` antes de preparar conjuntos: exigir `congelado: true`, esquema, semilla, `hash_asignaciones` recomputado, `verificar_particiones` sin errores y coherencia entre `particiones` y `grupos`; rechazar la ejecución con error recuperable si el manifiesto falta o es inválido, y añadir pruebas que cubran el rechazo en la preparación de conjuntos/CLI per FR-008, FR-011, FR-013 (partial).
