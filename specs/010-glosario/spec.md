# Feature Specification: Generador de oraciones coherentes desde glosas LSEC

**Feature Branch**: `feature/010-glosario`

**Created**: 2026-12-28

**Status**: Draft

**Input**: User description: "Desarrollar el generador de oraciones a través de palabras tras la interpretación del modelo entrenado, basado en las glosas del dataset `dataset_podado.rar` (309 glosas de `lsec_lexical_level_1.0.0` + 16 glosas de `LSecFruits_subset`, 324 glosas canónicas únicas) y en los JSON de respuesta del modelo entrenado (`002-modelo-lstm` y `vision_pipeline`), usando el ciclo Spec Kit y `speckit-metricas` para obtener oraciones coherentes en español."

## Clarifications

### Session 2026-12-28

- Q: ¿Qué enfoque debe usar el motor de generación de oraciones coherentes? → A: Motor lingüístico determinista offline basado en un diccionario léxico-gramatical de las 324 glosas del dataset + reglas de ordenamiento sintáctico LSEC→español, conjugación, artículos/preposiciones y ventana temporal, con interfaz desacoplada para conectar opcionalmente un refinador LLM en el futuro.
- Q: ¿Dónde se ubicará el módulo y qué formatos JSON de entrada debe soportar? → A: Paquete Python independiente `generador_oraciones/` en la raíz del repositorio con adaptadores para ambos contratos JSON del modelo (`002-modelo-lstm` y `vision_pipeline`), CLI propia y salida JSON compatible con RQF 3 y el contrato de la aplicación móvil (`inference-api.md`).
- Q: ¿Cómo se gestionará el ciclo Spec Kit y `speckit-metricas`? → A: Ciclo SDD completo en la rama `feature/010-glosario` (`especificar` → `planificar` → `tareas`/PTS → `analizar` → `implementar` TDD → `recolectar` métricas), proponiendo los multiplicadores COCOMO II en un resumen para aprobación antes de registrarlos.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Generar una oración coherente desde respuestas JSON del modelo (Priority: P1)

Como consumidor del backend de traducción LSEC, quiero entregar una secuencia ordenada de respuestas JSON producidas por el modelo entrenado (sea desde `002-modelo-lstm` o desde `vision_pipeline`) y recibir una oración coherente en español con su confianza agregada y trazabilidad en JSON.

**Why this priority**: Es el núcleo funcional de RQF 3 y de la restricción constitucional del módulo de glosario; sin esta capacidad las señas interpretadas quedan como glosas sueltas sin sintaxis natural del español.

**Independent Test**: Entregar una lista de 1 a 4 respuestas JSON del modelo (por ejemplo `comprar` + `cinco` + `manzana` o `el_ano_pasado` + `hermano` + `comprar` + `casa`) y verificar que el generador devuelve una oración en español bien formada, con puntuación, concordancia básica y el esquema JSON válido de salida.

**Acceptance Scenarios**:

1. **Given** una secuencia ordenada de respuestas JSON válidas de `002-modelo-lstm` (`predicted.name`, `probability`) con las glosas `comprar`, `cinco`, `manzana`, **When** se invoca el generador, **Then** produce una oración coherente en español (p. ej. `"Comprar cinco manzanas."` o `"Quiero comprar cinco manzanas."`), con `estado: "ok"`, confianza agregada en `[0, 1]` y trazabilidad de las glosas consumidas.
2. **Given** una secuencia ordenada de respuestas JSON válidas de `vision_pipeline` (`estado`, `glosa`, `confianza`) con marcas temporales (`el_ano_pasado`, `hermano`, `comprar`, `casa`), **When** se invoca el generador, **Then** aplica el tiempo verbal y los artículos correspondientes (`"El año pasado, el hermano compró la casa."` o equivalente gramaticalmente correcto) y respeta el orden temporal de entrada.
3. **Given** una respuesta JSON individual con una expresión idiomática o frase hecha del dataset (`esta_bien`, `por_supuesto`, `no_preocuparse`, `ah_claro`), **When** se invoca el generador, **Then** produce la expresión natural en español con capitalización y signos de puntuación adecuados sin añadir palabras artificiales.
4. **Given** glosas compuestas o codificadas del dataset (`actuar_agente`, `madre_padre`, `audicion_persona`, `barato_1h_mas`, `no_debe`, `nueces_mantequilla`, `tomate_de_arbol`), **When** se invoca el generador, **Then** expande cada glosa a su forma léxica natural en español antes de componer la oración.

---

### User Story 2 - Gestionar diccionario completo de las 324 glosas y adaptadores de entrada (Priority: P1)

Como desarrollador del pipeline LSEC, quiero que el diccionario léxico-gramatical cubra el 100 % de las 324 glosas del dataset (`lsec_lexical_level_1.0.0` + `LSecFruits_subset`), normalizando tildes, mayúsculas y separadores, y acepte automáticamente los distintos formatos JSON del modelo (objeto único, lista, lote `resultados.json` y JSONL en streaming).

**Why this priority**: Si una glosa entrenada en el modelo no existe en el diccionario o si el adaptador falla ante el formato de uno de los dos pipelines del proyecto, la integración falla en tiempo de ejecución.

**Independent Test**: Ejecutar la validación del diccionario contra la lista consolidada de las 324 glosas del dataset y ejecutar pruebas de adaptación sobre los formatos JSON de `002-modelo-lstm`, `vision_pipeline` individual, lote `resultados.json` y JSONL.

**Acceptance Scenarios**:

1. **Given** el archivo versionado del diccionario de glosas, **When** se ejecuta `validar-diccionario`, **Then** confirma cobertura del 100 % de las 324 glosas canónicas del dataset (309 léxicas + 16 frutas con 1 solapamiento `limon`/`LIMÓN`), sin duplicados ni metadatos gramaticales inválidos.
2. **Given** variantes de escritura de una misma glosa (`LIMÓN`, `limon`, `TOMATE_DE_ÁRBOL`, `tomate_de_arbol`, `ACTUAR+AGENTE`, `actuar_agente`, `AH,CLARO`, `ah_claro`), **When** el adaptador las normaliza, **Then** todas resuelven a la entrada canónica correcta del diccionario.
3. **Given** un archivo JSONL de ventanas de stream o un lote `resultados.json` de `vision_pipeline` que incluye respuestas `indeterminado` o de baja confianza, **When** se adapta la secuencia, **Then** las entradas no confirmadas se registran en advertencias sin romper la generación y las confirmadas conservan su orden temporal.

---

### User Story 3 - Controlar ventana de composición, cambio de contexto, reintentos y contrato móvil (Priority: P2)

Como integrador de la aplicación móvil `TraductorLSEC`, quiero que el generador aplique un límite configurable de 4 palabras/frases por oración (RQF 3 flujo alterno 2.2), reinicie la ventana al detectar un cambio de contexto, reintente ante errores recuperables (RQF 3 flujo alterno 2.1) y pueda emitir la respuesta en formato compatible con `inference-api.md` (`/v1/translate`).

**Why this priority**: Alinea el generador con los flujos alternos documentados en `plan sistema/Requisitos.md` y permite conectarlo directamente al cliente móvil Android sin reescrituras de contrato.

**Independent Test**: Alimentar un flujo de 6 glosas consecutivas y otro con un cambio abrupto de contexto/pausa temporal o error transitorio en el refinador, verificando el cierre/reinicio de ventana en 4 glosas, el reintento con la misma carga y la conformidad del sobre JSON con `inference-api.md`.

**Acceptance Scenarios**:

1. **Given** una sesión de acumulación en streaming con límite por defecto de 4 glosas, **When** llegan 4 glosas válidas del mismo contexto, **Then** la ventana emite la oración completa y se reinicia limpia para la siguiente oración.
2. **Given** una ventana con glosas acumuladas (p. ej. compras de frutas) y la llegada de una glosa con salto temporal mayor al umbral o un marcador de reinicio/cambio de contexto, **When** se procesa la nueva glosa, **Then** se cierra/emite la oración previa (o se reinicia según configuración) y la nueva glosa inicia una oración nueva sin mezclar contextos.
3. **Given** un fallo recuperable en una etapa de composición o refinamiento opcional, **When** el generador reintenta con la misma carga de glosas, **Then** completa la generación si el reintento tiene éxito o degrada de forma determinista sin perder las glosas recibidas y reportando una advertencia clara.
4. **Given** una oración generada, **When** se solicita el formato de salida `movil`, **Then** devuelve un JSON compatible con `specs/001-app-movil-lsec/contracts/inference-api.md` (`request_id`, `status`, `outcome`, `translation.text`, `translation.confidence`, `target_language: "es"`, `warnings`, `timing`).

---

### User Story 4 - Refinador opcional desacoplado, CLI y verificación de rendimiento (Priority: P3)

Como desarrollador y evaluador de calidad, quiero disponer de una CLI reproducible para generar oraciones, validar el diccionario y medir latencia (media y p95) y tasa de procesamiento, además de una interfaz desacoplada (`RefinadorOracion`) para incorporar en el futuro un refinador LLM sin modificar el núcleo.

**Why this priority**: Cumple los principios constitucionales IV (rendimiento documentado) y I (límites claros entre componentes) y facilita pruebas reproducibles y demostraciones locales.

**Independent Test**: Ejecutar la CLI con un fixture sintético de JSONs de inferencia, verificar el reporte de latencia p95 y comprobar mediante un doble de prueba (`RefinadorPrueba`) que un refinador externo se conecta sin alterar `motor.py` ni `sintaxis.py`.

**Acceptance Scenarios**:

1. **Given** un archivo JSON/JSONL de respuestas del modelo, **When** se ejecuta `python -m generador_oraciones generar --entrada <archivo>`, **Then** imprime o guarda el JSON de la oración generada con código de salida 0.
2. **Given** un conjunto de 100 secuencias de prueba representativas, **When** se ejecuta `python -m generador_oraciones evaluar-rendimiento`, **Then** reporta latencia media, latencia p95, tasa de oraciones por segundo y condiciones del entorno de evaluación.
3. **Given** una implementación personalizada del protocolo `RefinadorOracion`, **When** se inyecta en `GeneradorOraciones`, **Then** refina la oración propuesta y, si falla con un error recuperable, el motor reintenta y luego hace respaldo automático a la oración determinista offline.

---

### Edge Cases

- **Lista vacía o todas las entradas con `estado: "indeterminado"` / confianza bajo umbral**: el generador no inventa texto; devuelve `estado: "indeterminado"`, `oracion: ""`, `motivo: "sin_glosas_validas"` o `"confianza_baja"` y conserva las advertencias.
- **Glosa desconocida (fuera de las 324 del dataset)**: no aborta la oración completa; normaliza el texto legible (`mi_glosa` → `mi glosa`), emite la advertencia `GLOSA_DESCONOCIDA` y degrada la confianza o la marca en metadatos de trazabilidad.
- **Glosas repetidas consecutivamente por ventanas solapadas del stream** (`manzana`, `manzana`, `manzana`): se colapsan en una sola ocurrencia consecutiva (salvo glosas donde la repetición es intrínseca, como `encendido_encendido` del dataset) registrando la deduplicación.
- **Confianza baja en alguna glosa por encima del mínimo de descarte pero debajo del umbral de alta confianza**: compone la oración pero marca `outcome: "low_confidence"` y agrega la advertencia `LOW_CONFIDENCE` (alineado con `inference-api.md`).
- **JSON malformado, esquema desconocido o probabilidad fuera de `[0, 1]`**: rechaza la entrada con un error recuperable claro en español sin producir una oración corrupta.
- **Glosas de una sola letra o ruidosas del dataset** (p. ej. `d`, `engorgar`, `incluirinvolucrar`, `todos_los_anos_hs`, `escuchar_1h_rumble`, `nivel_a_arriba`): tienen entrada explícita en el diccionario con forma léxica limpia para evitar salidas rotas o artefactos del etiquetado original.
- **Entradas con `top3` o `probabilidades` cuando la primera predicción es dudosa**: se preservan en trazabilidad y se permite desempate opcional o reporte de alternativas sin inventar palabras fuera del modelo.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: El sistema MUST incluir un diccionario léxico-gramatical versionado (`diccionario_glosas.json`) que cubra el 100 % de las 324 glosas canónicas únicas del dataset `dataset_podado.rar` (309 de `lsec_lexical_level_1.0.0` y 16 de `LSecFruits_subset`, consolidando el solapamiento `limon`/`LIMÓN`).
- **FR-002**: Cada entrada del diccionario MUST declarar al menos: `id` canónico, `etiqueta_dataset` original, `subconjuntos`, `forma_espanol`, `categoria_gramatical`, rasgos morfológicos aplicables (`genero`, `numero`, `subcategoria`, `tiempo_sugerido`, `persona_defecto`), `campo_semantico` y `aliases` de normalización.
- **FR-003**: El sistema MUST normalizar identificadores de glosa independientemente de mayúsculas, tildes, espacios, guiones, comas, paréntesis o signos `+` (p. ej. `LIMÓN` → `limon`, `ACTUAR+AGENTE` → `actuar_agente`, `TOMATE_DE_ÁRBOL` → `tomate_de_arbol`, `BARATO+(1h)MÁS` → `barato_1h_mas`).
- **FR-004**: El sistema MUST proveer adaptadores de entrada que consuman automáticamente: (a) JSON de predicción de `002-modelo-lstm` (`prediction.schema.json`), (b) JSON de resultado individual o JSONL de `vision_pipeline` (`estado`, `glosa`, `confianza`, `probabilidades`), (c) lotes `resultados.json` de `etapas/inferencia.py` (`resultados[].inferencia`) y (d) el formato canónico simplificado de secuencia de glosas.
- **FR-005**: El sistema MUST ordenar las glosas por marca temporal (`timestamp_ms` / `inicio_s` / `indice_ventana`) cuando esté presente o preservar el orden secuencial recibido, y deduplicar repeticiones consecutivas idénticas producidas por ventanas adyacentes.
- **FR-006**: El sistema MUST filtrar o marcar entradas no confirmadas (`estado != "reconocido"`) y entradas cuya confianza sea menor al umbral mínimo configurado (`umbral_descarte`), y marcar `low_confidence` cuando la confianza agregada quede debajo de `umbral_confianza`.
- **FR-007**: El motor morfosintáctico determinista MUST transformar una secuencia de 1 a 4 glosas en una oración coherente en español aplicando: expansión de compuestos del dataset, detección de tiempo verbal (presente/pasado/futuro según marcadores temporales como `el_ano_pasado`, `hace_mucho_tiempo`, `la_proxima_semana`), negación (`no`, `ninguno`, `nada`, `no_debe`), interrogación (`por_que`, `cuantos`), reordenamiento sintáctico hacia SVO español, concordancia de género/número en artículos, adjetivos y cuantificadores, contracciones (`al`, `del`), capitalización y puntuación final.
- **FR-008**: El sistema MUST funcionar 100 % offline sin llamadas de red obligatorias, y MUST exponer un protocolo desacoplado (`RefinadorOracion`) con una implementación nula por defecto para enchufar refinadores futuros (p. ej. LLM local o remoto) sin modificar el núcleo.
- **FR-009**: El sistema MUST implementar una ventana de composición (`VentanaOracion`) con límite configurable de **4 palabras/frases** por defecto (RQF 3 flujo alterno 2.2) que emita la oración al completarse y reinicie el acumulador automáticamente ante cambio de contexto (salto temporal superior al umbral, cambio de dominio semántico configurado o señal explícita de reinicio).
- **FR-010**: El sistema MUST implementar reintento automático configurable (por defecto 1 reintento) sobre la misma carga de glosas ante errores transitorios/recuperables del refinador o de la etapa de composición (RQF 3 flujo alterno 2.1), con respaldo determinista seguro si los reintentos se agotan.
- **FR-011**: El sistema MUST emitir la salida en formato JSON validable por esquema (`oracion-salida.schema.json`) con identificador de solicitud, estado, oración generada, confianza agregada, glosas fuente trazables, reglas aplicadas, advertencias y métricas de latencia.
- **FR-012**: El sistema MUST ofrecer un serializador compatible con el contrato de la aplicación móvil (`specs/001-app-movil-lsec/contracts/inference-api.md`) para respuestas `200 OK` (`request_id`, `status`, `outcome`, `translation`, `model`, `timing`, `warnings`).
- **FR-013**: El sistema MUST exponer una CLI (`python -m generador_oraciones`) con comandos `generar`, `validar-diccionario`, `listar-glosas` y `evaluar-rendimiento`.
- **FR-014**: Todo el código nuevo (módulos, clases, funciones, variables, comentarios) y la documentación MUST estar redactados en español conforme al Principio II de la constitución.
- **FR-015**: El comando `evaluar-rendimiento` MUST medir y reportar latencia media (ms), latencia p95 (ms), tasa de procesamiento (oraciones/s) y condiciones del entorno de ejecución (equipo, SO, Python, tamaño de carga) conforme al Principio IV de la constitución.

### Key Entities

- **EntradaDiccionario**: Definición léxico-gramatical de una glosa del dataset (identificador canónico, etiqueta original, subconjunto, forma en español, categoría gramatical, rasgos morfológicos, campo semántico y alias).
- **GlosaDetectada**: Unidad normalizada extraída de un JSON de respuesta del modelo (glosa canónica, confianza, estado, orden/marca temporal, origen del formato y alternativas `top3`).
- **VentanaOracion**: Acumulador temporal con estado que agrupa hasta N glosas (por defecto 4), detecta cambios de contexto y dispara la composición y el reinicio.
- **OracionGenerada**: Resultado estructurado en JSON con la oración en español, estado de dominio, confianza agregada, glosas usadas y descartadas, reglas aplicadas, advertencias y tiempo de procesamiento en milisegundos.
- **RefinadorOracion**: Contrato extensible (interfaz/protocolo) para refinar una oración candidata sin acoplar el motor determinista a servicios externos.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: El diccionario léxico-gramatical cubre el **100 % (324/324)** de las glosas únicas del dataset `dataset_podado.rar` sin entradas duplicadas y valida contra `diccionario-glosas.schema.json`.
- **SC-002**: El **100 %** de los formatos JSON de entrada soportados (`002-modelo-lstm`, `vision_pipeline` individual/JSONL, lote `resultados.json` y formato canónico) se adapta sin pérdida de orden ni de confianza en pruebas automatizadas de contrato.
- **SC-003**: En una batería de evaluación de al menos **40 escenarios representativos** (glosas individuales, pares, secuencias de 3–4 glosas, frutas, compras, tiempos pasado/futuro, negaciones, preguntas y compuestos), el **100 %** produce oraciones en español válidas sin artefactos crudos (`_`, `+`, `(1h)`), con capitalización y puntuación correctas y esquema JSON conforme.
- **SC-004**: El rendimiento del generador determinista alcanza una latencia **p95 menor a 20 ms por oración** en CPU local (margen amplio frente al presupuesto de 10 s de extremo a extremo de `001-app-movil-lsec`), con reporte reproducible de condiciones de evaluación.
- **SC-005**: La ventana de composición respeta en el **100 %** de los casos el límite de 4 glosas, el reinicio por cambio de contexto y la política de reintento/respaldo ante errores recuperables.
- **SC-006**: Las pruebas automatizadas se escriben antes de la implementación (TDD), pasan al **100 %** y no rompen las pruebas de regresión existentes en el repositorio.
- **SC-007**: El ciclo SDD completo de `010-glosario` queda trazado con diagramas UML y métricas completas en `metricas/` (`factores-cocomo.csv`, `puntos-tarea.csv`, `metricas/sesiones/`, `metricas/salidas/`).

## Assumptions

- Las 324 glosas extraídas directamente del archivo `dataset_podado.rar` compartido en Google Drive constituyen el vocabulario oficial de entrenamiento del modelo para esta iteración.
- El generador opera sobre las salidas JSON de inferencia ya producidas por los modelos (`002-modelo-lstm` o `vision_pipeline`); no reentrena modelos neuronales ni procesa archivos de video directamente.
- No se introducen llamadas a APIs externas ni credenciales; el refinador opcional queda definido como contrato extensible para futuras iteraciones.
- La integración directa con código Kotlin de Android o el despliegue de un servidor HTTP en producción quedan fuera del alcance de esta iteración; el formato JSON compatible con `inference-api.md` prepara dicha integración.
