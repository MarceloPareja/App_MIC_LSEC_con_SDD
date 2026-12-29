# Idea Research: Modelo de doble flujo (CNN sobre frames + LSTM sobre keypoints)

- **Slug**: modelo-doble-stream
- **Created**: 2026-12-28
- **Evidence confidence (overall)**: medium

## Users & Demand

- La solicitud proviene directamente del responsable del proyecto con el objetivo de combinar las fortalezas de los dos enfoques actuales del repositorio (`vision_pipeline` y `002-modelo-lstm`) en una arquitectura de doble flujo — [source: `.specify/assessments/modelo-doble-stream/intake.md`] (confidence: high).
- No existe evidencia observada de demanda de usuarios finales ni reportes de error en producción que indiquen que los modelos actuales fallan por falta de fusión visual+keypoints; la app móvil aún usa un *placeholder* de inferencia local — [source: `android/app/src/main/java/com/traductorLSEC/ml/LocalModelProcessor.kt:19-30` | ASSUMPTION sobre necesidad de usuario final] (confidence: low).
- No se encontraron artefactos de evaluación real (`metrics.json` o informes de corrida entrenada sobre `dataset_augmented`) en el repositorio que cuantifiquen el desempeño actual de `vision_pipeline` o `002-modelo-lstm` frente a las metas de exactitud (≥80 % en spec 006; macro-F1 ≥0.70 en spec 005) — [source: inspección de `vision_pipeline/out/` y `002-modelo-lstm/artifacts/`] (confidence: high).

## Prior Art

### Precedentes internos

- **`vision_pipeline` (`clasificador_glosas`, spec `006-clasificador-glosas`)**: ya implementa un clasificador multimodal en `modo="regiones"` que procesa 90 keypoints Holistic normalizados por hombros con dos ramas LSTM (7 unidades manos/brazos + 3 cara/torso) y los fusiona por suma residual con un `CodificadorRegiones` CNN sobre recortes `32×32` en escala de grises de mano izquierda, mano derecha y cara (~10.1 K parámetros base + `17 × C`), exportable a TFLite `float32` con operadores integrados (`TFLITE_BUILTINS`, sin Flex) — [source: `vision_pipeline/src/vision_pipeline/clasificacion/red.py:55-227`, `vision_pipeline/src/vision_pipeline/clasificacion/exportacion.py:57-90`] (confidence: high).
- **`002-modelo-lstm` (`lstm_cnn_lsec`, spec `005-modelo-lstm`)**: modelo híbrido `ConvLSTM2D → CNN → Dense → softmax` (~408.9 K parámetros base + `129 × C`) que procesa secuencias de 15 frames `128×128` con 4 canales (imagen en escala de grises + 3 mapas de calor gaussianos de `pose`, `left_hand`, `right_hand`). Recientemente fue adaptado para consumir `dataset_augmented/` y cualquier variante, manteniendo ejecución independiente, pero no exporta a TFLite/ONNX — [source: `002-modelo-lstm/src/modelo_lstm/model.py:8-72`, `002-modelo-lstm/README.md:64-83`] (confidence: high).
- **Auditoría `006-auditoria-ensemble-boosting`**: documentó que `002-modelo-lstm` usa dos ramas concatenadas dentro de un único grafo (no un ensamble de boosting) y señaló la ausencia de experimentos de ablación que comparen arquitecturas multi-rama frente a modelos de rama única — [source: `specs/006-auditoria-ensemble-boosting/audit-002-vs-vision-pipeline.md:1-101`] (confidence: high).
- **Evaluación previa `two-pipelines`**: recomendó (`go`) priorizar la paridad de preprocesamiento entre entrenamiento y app móvil antes de cambiar la arquitectura de la red, dejando explícitamente fuera de alcance el rediseño del modelo neuronal en esa iteración — [source: `.specify/assessments/two-pipelines/decision.md:27-31`] (confidence: high).

### Precedentes externos (literatura ISLR)

- Las arquitecturas de doble flujo (*Dual-Stream*) que combinan una rama de apariencia RGB/CNN con una rama de esqueleto/keypoints son un patrón consolidado en reconocimiento aislado de lenguaje de señas (ISLR), ya que la rama visual captura formas finas de mano, textura y expresiones faciales, mientras la rama de keypoints aporta invarianza geométrica y trayectoria temporal — [source: búsqueda bibliográfica web sobre dual-stream ISLR] (confidence: high).
- El diagrama de referencia aportado ilustra el patrón *dual-stream* con fusión por concatenación ($A_j^i \oplus P_j^i$) y clasificación posterior mediante atención/MLP + Softmax — [source: `.specify/assessments/modelo-doble-stream/intake.md`] (confidence: high).
- En datasets pequeños de ISLR, la literatura reporta que combinar extractores visuales densos (CNN/3D-CNN) con redes recurrentes (LSTM) incrementa fuertemente el riesgo de **sobreajuste**; suele recomendarse usar backbones ligeros preentrenados y congelados (p. ej., MobileNetV2/ResNet-18), regularización agresiva o incluso modelos basados solo en keypoints como línea base competitiva — [source: búsqueda bibliográfica web sobre dual-stream CNN-LSTM en datasets pequeños] (confidence: medium).

## Market & Context

- **Alternativas disponibles hoy sin construir un tercer modelo**:
  1. Entrenar y evaluar `vision_pipeline` en `modo="puntos"` (ultra-ligero, ~10 K parámetros, TFLite puro) y en `modo="regiones"` (ya incluye CNN sobre manos y cara).
  2. Entrenar y evaluar `002-modelo-lstm` sobre `dataset_augmented/` (ya compatible con todas las variantes y splits) usando GPU.
  — [source: `vision_pipeline/src/vision_pipeline/clasificacion/red.py`, `002-modelo-lstm/configs/train.json`] (confidence: high).
- **Costo de no hacer nada**: el proyecto sigue dividido entre dos extremos arquitectónicos —un clasificador muy compacto de 10 unidades LSTM que podría quedarse corto en capacidad para 320 clases, y un `ConvLSTM2D` pesado que no es portable a TFLite ni viable en tiempo real en CPU— — [source: comparación directa del código de ambos modelos | ASSUMPTION sobre límite de capacidad de 10 unidades en 320 clases hasta medirlo] (confidence: medium).

## Data & Constraints

- **Volumen real del dataset (`dataset_augmented/`)**: contiene **320 clases** con **421 muestras originales de entrenamiento** (~1.32 videos originales por clase en promedio, expandidos a 1,684 variantes mediante ×4 con `espejado_horizontal` y `rotacion_ligera`), **153 muestras de validación** y **324 de prueba** (total: 2,161 variantes) — [source: `dataset_augmented/manifest.json:77-86` y ejecución `--dry-run` de `002-modelo-lstm`] (confidence: high).
- **Riesgo semántico en aumentación**: `dataset_augmented/` aplica `espejado_horizontal`; la literatura de lenguaje de señas advierte que el espejado horizontal puede alterar el significado de señas asimétricas dependientes de la mano dominante — [source: `dataset_augmented/manifest.json:56-65`, literatura ISLR] (confidence: medium).
- **Restricciones de rendimiento y cómputo**:
  - `002-modelo-lstm` tarda ~1.1–1.3 s/muestra en CPU a `64×64` (10 frames) y ~4× más a `128×128`, requiriendo GPU para entrenamiento e inferencia; además exige `TF_ENABLE_ONEDNN_OPTS=0` en Windows por una degradación ~30× en `ConvLSTM2D` — [source: `002-modelo-lstm/README.md:64-74`] (confidence: high).
  - `vision_pipeline` fija como objetivo de latencia `< 1000 ms` extremo a extremo en ≥95 % de las secuencias (SC-004) y ejecución local con `ai-edge-litert` / `tflite-runtime` — [source: `vision_pipeline/src/vision_pipeline/clasificacion/rendimiento.py:24-25`, `specs/006-clasificador-glosas/spec.md:94`] (confidence: high).
- **Restricciones constitucionales y de plataforma**:
  - Arquitectura cliente-servidor/MVC, código y documentación en español, pruebas antes de implementación, trazabilidad UML y privacidad (sin versionar videos ni pesos) — [source: `.specify/memory/constitution.md:11-39`] (confidence: high).
  - La app Android (`TraductorLSEC`, `compileSdk 34`, JVM 17) espera un modelo TFLite ligero (`lsec_model_light.tflite`) cargado con `org.tensorflow.lite.Interpreter` — [source: `android/app/src/main/java/com/traductorLSEC/ml/LocalModelProcessor.kt:9-27`] (confidence: high).

## Evidence Against the Idea

- **Alto riesgo de sobreajuste por escasez de videos por clase**: con 320 clases y ~1.32 videos originales por clase en entrenamiento (`dataset_augmented`), añadir una rama CNN completa sobre frames junto a una rama LSTM multiplica los parámetros frente a las muestras independientes disponibles, elevando el riesgo de memorizar fondos/intérpretes en lugar de generalizar la seña — [source: `dataset_augmented/manifest.json:77-86`, literatura ISLR sobre datasets pequeños] (confidence: high).
- **Solapamiento directo con `modo="regiones"` ya implementado**: `vision_pipeline` ya cuenta con una arquitectura dual-entrada (LSTM sobre 90 keypoints + CNN `CodificadorRegiones` sobre recortes de manos y cara) validada, con contrato TFLite y pruebas; construir un nuevo modelo sin haber medido antes si `modo="regiones"` falla en exactitud podría duplicar esfuerzo — [source: `vision_pipeline/src/vision_pipeline/clasificacion/red.py:182-201`] (confidence: high).
- **Falta de líneas base medidas**: no hay métricas reales registradas de los modelos existentes sobre `dataset_augmented`; sin una línea base cuantitativa (exactitud, macro-F1, latencia), no es posible comprobar si la mayor complejidad de un modelo dual-stream aporta ganancia real — [source: inspección de `vision_pipeline/out/` y `002-modelo-lstm/artifacts/`] (confidence: high).
- **Impacto en latencia y portabilidad móvil**: procesar frames completos por CNN además de keypoints por LSTM incrementa memoria, FLOPs y tiempo de inferencia en CPU/móvil, poniendo en riesgo el presupuesto de `< 1 s` (SC-004) y la exportación a TFLite ligero sin operadores Flex para Android — [source: `002-modelo-lstm/README.md:64-74`, `vision_pipeline/src/vision_pipeline/clasificacion/exportacion.py:57-90`] (confidence: high).
- **Complejidad de mantenimiento**: el repositorio ya mantiene dos implementaciones de clasificación separadas (`vision_pipeline.clasificacion` y `002-modelo-lstm`); añadir una tercera sin retirar o consolidar las anteriores multiplica el costo de mantenimiento y pruebas de regresión — [source: `AGENTS.md`, `specs/006-auditoria-ensemble-boosting/audit-002-vs-vision-pipeline.md`] (confidence: medium).

## Gaps & Open Questions

- [NEEDS CLARIFICATION: ¿Cuáles son la exactitud, macro-F1 y latencia reales obtenidas hoy por `vision_pipeline` (`puntos` y `regiones`) y por `002-modelo-lstm` sobre `dataset_augmented`?]
- [NEEDS CLARIFICATION: ¿El modelo de doble flujo apunta a ejecutarse en backend con GPU, en CPU local, o exportado a TFLite dentro de la app Android `TraductorLSEC`?]
- [NEEDS CLARIFICATION: ¿Se busca reemplazar/evolucionar uno de los modelos actuales (`vision_pipeline` o `002-modelo-lstm`) o crear un paquete experimental separado para comparación?]
- [NEEDS CLARIFICATION: ¿La rama CNN debe procesar el frame completo (como `002-modelo-lstm`), recortes de manos y cara (como `vision_pipeline` `regiones`), o características de un backbone preentrenado?]
- [NEEDS CLARIFICATION: ¿Debe mantenerse el contrato de rechazo (`indeterminado` por cobertura/confianza) de `vision_pipeline`, el glosario + BLEU de `002-modelo-lstm`, o ambos?]
- [NEEDS CLARIFICATION: ¿Con 320 clases y ~1.32 videos originales/clase en entrenamiento, el objetivo inicial es entrenar sobre todas las clases o sobre un subconjunto con mayor soporte por clase (p. ej. ≥3 videos como en FR-013 de spec 006)?]

## Sources

- Código y contratos internos del repositorio:
  - `.specify/assessments/modelo-doble-stream/intake.md`
  - `.specify/assessments/two-pipelines/decision.md`
  - `.specify/memory/constitution.md`
  - `vision_pipeline/src/vision_pipeline/clasificacion/red.py`
  - `vision_pipeline/src/vision_pipeline/clasificacion/exportacion.py`
  - `vision_pipeline/src/vision_pipeline/clasificacion/rendimiento.py`
  - `002-modelo-lstm/src/modelo_lstm/model.py`
  - `002-modelo-lstm/README.md`
  - `dataset_augmented/manifest.json`
  - `specs/005-modelo-lstm/spec.md`
  - `specs/006-clasificador-glosas/spec.md`
  - `specs/006-auditoria-ensemble-boosting/audit-002-vs-vision-pipeline.md`
  - `android/app/src/main/java/com/traductorLSEC/ml/LocalModelProcessor.kt`
- Búsqueda bibliográfica web (`search_web`, sin fetch directo a hosts externos no autorizados):
  - Literatura sobre arquitecturas Dual-Stream (RGB/Swin/CNN + Pose/Keypoints) para ISLR (`arxiv.org`, `mdpi.com`, `thecvf.com`; policy: resumen vía motor de búsqueda).
  - Literatura sobre Dual-Stream CNN-LSTM en datasets pequeños y mitigación de sobreajuste (`mdpi.com`, `nih.gov`; policy: resumen vía motor de búsqueda).
