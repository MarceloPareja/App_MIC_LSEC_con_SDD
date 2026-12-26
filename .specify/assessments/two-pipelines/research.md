# Idea Research: Dos pipelines de MediaPipe separados para entrenamiento y app

- **Slug**: two-pipelines
- **Created**: 2026-12-26
- **Evidence confidence (overall)**: medium

## Users & Demand

- El clasificador actual declara dos usuarios directos: la persona responsable del modelo que entrena y comprueba el clasificador con videos etiquetados, y el consumidor de inferencia que entrega secuencias delimitadas de una sola seña. No hay entrevistas, tickets ni métricas de uso de esos usuarios en el repositorio. — [source: `specs/006-clasificador-glosas/spec.md` (User Stories 1 y 2)] (confidence: medium)
- La app móvil es un cliente de captura y envío de video a un backend de inferencia; la especificación de la app pide capturar seña ante la cámara y enviarla, sin describir un pipeline MediaPipe en el dispositivo ni la decisión de filtrado/normalización que propone esta idea. — [source: `specs/001-app-movil-lsec/spec.md`] (confidence: high)
- No hay evidencia en el repositorio de que usuarios hayan pedido controlar muestreo de frames, aumento de datos o normalización desde una interfaz. La necesidad concreta detrás de "altamente manipulable" no está documentada. — [source: repositorio revisado; sin tickets ni entrevistas] (confidence: low)
- ASSUMPTION: la motivación probable es mejorar la exactitud del clasificador y la consistencia entre entrenamiento e inferencia en vivo, pero el intake no registra el disparador. — [ASSUMPTION] (confidence: low)

## Prior Art

- El pipeline existente ya soporta fuentes de archivo y cámara (`source.type` = `file`/`camera`), cola acotada con descarte del frame más viejo en vivo, recorte/letterbox, copia de análisis 256×256, detección MediaPipe Holistic, filtros (`gaussian → saturation → grayscale → focus`), render de esqueleto y salida video + JSONL + keyframes + métricas. La app aún no consume este pipeline. — [source: `vision_pipeline/README.md` (Arquitectura y configuración), `vision_pipeline/src/vision_pipeline/capture.py`, `vision_pipeline/src/vision_pipeline/pipeline.py`] (confidence: high)
- El clasificador de glosas ya implementa una preparación determinista: selección de 10 pasos temporales a partir de 10–15 cuadros, normalización centrada en hombros con escala por distancia interhombros, máscara de cobertura y tensor `float32 [10, 450]`. — [source: `vision_pipeline/src/vision_pipeline/clasificacion/preparacion.py`, `vision_pipeline/tests/test_clasificacion_preparacion.py`] (confidence: high)
- El pipeline de dataset ya genera cuatro variantes de muestreo por video (`uniform`, `motion`, `quality`, `histogram`), pero son estrategias de extracción de keyframes, no aumento de datos configurable por el usuario; el contrato de evaluación solo permite usar variantes adicionales como aumentos de entrenamiento y exige congelar validación/prueba con `uniform`. — [source: `vision_pipeline/config/dataset.json`, `specs/006-clasificador-glosas/contracts/evaluacion.md`, `specs/006-clasificador-glosas/quickstart.md`] (confidence: high)
- Existe la herramienta `probar-video` (`video_externo.py`), que reutiliza el pipeline MediaPipe y el muestreo del dataset para obtener keyframes de un video externo y luego aplica inferencia sobre secuencias delimitadas; se declara herramienta manual fuera del núcleo del modelo y de la evaluación. — [source: `specs/006-clasificador-glosas/quickstart.md` (§ Video externo hasta inferencia), `vision_pipeline/src/vision_pipeline/clasificacion/video_externo.py`] (confidence: high)
- La investigación del clasificador ya anticipa que "las entradas en vivo usan FrameRecord" y que el pipeline en vivo puede renderizar su salida, por lo que debe conservarse una copia anterior al renderizado; también exige versionar el preprocesamiento fotométrico para evitar diferencias entre entrenamiento e inferencia. — [source: `specs/006-clasificador-glosas/research.md` (§ Compatibilidad del pipeline)] (confidence: high)
- Las especificaciones previas dejaron la captura en vivo y el acople con la app fuera de alcance: el pipeline de dataset/encuadre solo acepta archivos pregrabados y el clasificador no se conecta con la app ni con un backend. — [source: `specs/004-filtro-mediapipe/spec.md` (§ Assumptions), `specs/005-encuadre-video/spec.md` (§ Assumptions), `specs/006-clasificador-glosas/spec.md` (§ Assumptions)] (confidence: high)
- En el código Android versionado no hay dependencia de MediaPipe; el módulo `android/app/build.gradle.kts` incluye TensorFlow Lite 2.14.0 y CameraX, y `LocalModelProcessor.kt` ejecuta un intérprete TFLite con un `ByteBuffer` de entrada y salida `FloatArray(10)`. La app actual es mínima y no contiene aún un pipeline de extracción de keypoints. — [source: `android/app/build.gradle.kts`, `android/app/src/main/java/com/traductorLSEC/ml/LocalModelProcessor.kt`] (confidence: high)

## Market & Context

- ASSUMPTION: en reconocimiento de lengua de señas es práctica común separar el preprocesamiento de entrenamiento (muestreo, aumento, normalización) del de inferencia en tiempo real, y compartir la misma normalización para evitar desajuste de dominio; no se consultaron fuentes externas en esta investigación. — [ASSUMPTION] (confidence: low)
- Alternativa actual: mantener un solo pipeline reutilizado por dataset, `probar-video` y la app. La investigación previa ya recomienda versionar el preprocesamiento y tratar las variantes de muestreo como aumentos de entrenamiento, lo que cubre parcialmente la necesidad sin una segunda arquitectura. — [source: `specs/006-clasificador-glosas/research.md`, `specs/006-clasificador-glosas/contracts/evaluacion.md`] (confidence: medium)
- Coste de no hacer nada: no hay evidencia medida en el repositorio; se desconoce si la falta de un pipeline de entrenamiento configurable limita la exactitud o si el pipeline de app en dispositivo es un requisito real. — [source: sin datos; intake sin disparador] (confidence: low)

## Data & Constraints

- Corpus de trabajo declarado: 1.218 videos (`lsec_lexical_level_1.0.0`: 1.142 y `LSecFruits_subset`: 76); `lsec_sentence_level_1.0.0` y `FrasesFrutas` quedan fuera de alcance en las specs 004/006. — [source: `specs/004-filtro-mediapipe/spec.md` (FR/Assumptions), `specs/006-clasificador-glosas/plan.md` (Scale/Scope)] (confidence: high)
- Contrato del clasificador: secuencias de 10–15 keyframes Holistic, `float32 [1, 10, 450]`; 48 puntos de manos/brazos y 42 de cara/torso, 5 valores por punto; modos `puntos` y `regiones`. — [source: `vision_pipeline/config/clasificacion.json`, `specs/006-clasificador-glosas/research.md`] (confidence: high)
- Meta de rendimiento del clasificador: al menos 95 % de secuencias válidas respondidas en menos de 1 s desde que MediaPipe entrega el último keyframe, en entorno de referencia; aplica al prototipo local, no a la app. — [source: `specs/006-clasificador-glosas/spec.md` (SC-004)] (confidence: medium)
- Restricción de artefacto TFLite: evitar operadores Flex o personalizados en el paquete base; el entorno de entrenamiento/exportación exige Python 3.11 aislado con TensorFlow 2.16.1, Keras 3.3.3 y NumPy 1.26. — [source: `specs/006-clasificador-glosas/plan.md`, `specs/006-clasificador-glosas/research.md`] (confidence: high)
- Privacidad: videos, frames, keypoints reales, modelos y datos personales quedan fuera de Git; las pruebas usan datos sintéticos o muestras autorizadas locales. — [source: `.specify/memory/constitution.md` (Restricciones del sistema), `AGENTS.md`] (confidence: high)
- La app Android no declara MediaPipe entre sus dependencias actuales; cualquier pipeline de app en dispositivo añadiría una dependencia y empaquetado nuevos no presentes hoy. — [source: `android/app/build.gradle.kts`] (confidence: high)

## Evidence Against the Idea

- Duplicación y deriva: el repositorio ya reutiliza un único pipeline MediaPipe y una única preparación (normalización por hombros, selección temporal, versionado de preprocesamiento) entre dataset, `probar-video` e inferencia. Dos pipelines separados duplicarían esa lógica y aumentarían el riesgo de que entrenamiento e inferencia diverjan, justo lo que la investigación previa pide evitar. — [source: `specs/006-clasificador-glosas/research.md` (§ Compatibilidad del pipeline), `vision_pipeline/src/vision_pipeline/clasificacion/preparacion.py`] (confidence: medium)
- La mayor parte de la capacidad de "entrenamiento configurable" ya existe en piezas: cuatro variantes de muestreo por video, selección de 10 pasos y normalización por hombros; lo que falta es exposición/configurabilidad y aumento de datos, no necesariamente un pipeline nuevo. — [source: `vision_pipeline/config/dataset.json`, `vision_pipeline/src/vision_pipeline/clasificacion/preparacion.py`, `specs/006-clasificador-glosas/quickstart.md`] (confidence: high)
- El pipeline de app con "solo keypoints, filtros y normalización" ya está cubierto en gran parte por el pipeline existente, que soporta cámara y archivo; la brecha real es la integración con la app Android, no la existencia de un segundo pipeline. — [source: `vision_pipeline/README.md` (§ Arquitectura), `vision_pipeline/src/vision_pipeline/capture.py`] (confidence: medium)
- Las especificaciones 004, 005 y 006 excluyen explícitamente la captura en vivo y la integración con la app; añadir dos pipelines amplía el alcance fuera de lo ya planificado y sin evaluación de demanda registrada. — [source: `specs/004-filtro-mediapipe/spec.md`, `specs/005-encuadre-video/spec.md`, `specs/006-clasificador-glosas/spec.md`, `specs/006-clasificador-glosas/plan.md`] (confidence: high)
- Riesgo de fuga de datos si el aumento configurable se aplica antes de particionar o fuera de entrenamiento: el contrato de evaluación exige variantes agrupadas con su video original y `uniform` congelado para validación/prueba. — [source: `specs/006-clasificador-glosas/contracts/evaluacion.md`] (confidence: high)
- La app Android versionada es mínima: no hay código de captura MediaPipe en el dispositivo ni dependencia MediaPipe; construir un pipeline de inferencia en la app implicaría infraestructura nueva y no está claro que el modelo TFLite actual (`LocalModelProcessor`) pueda consumir la salida propuesta sin cambios de contrato. — [source: `android/app/build.gradle.kts`, `android/app/src/main/java/com/traductorLSEC/ml/LocalModelProcessor.kt`, `specs/006-clasificador-glosas/contracts/entrada-salida.md`] (confidence: medium)

## Gaps & Open Questions

- [NEEDS CLARIFICATION: ¿Quién es el usuario que configura muestreo, aumento y normalización y qué interfaz necesita (CLI, archivo de configuración, panel)?]
- [NEEDS CLARIFICATION: ¿Qué técnicas de aumento de datos y normalización concretas se requieren además de las ya existentes, y con qué justificación basada en datos?]
- [NEEDS CLARIFICATION: ¿El pipeline de la app debe ejecutarse en Android (MediaPipe Tasks en dispositivo) o en el backend Python, y qué implicaciones de tamaño, latencia y privacidad se aceptan?]
- [NEEDS CLARIFICATION: ¿Qué requisitos de video grabado y stream en vivo (resolución, FPS, duración, delimitación de la seña, orientación, espejado) debe cumplir la app?]
- [NEEDS CLARIFICATION: ¿Cómo se garantiza que ambos pipelines compartan exactamente la misma versión de normalización, filtros y preprocesamiento fotométrico, y cómo se versiona y valida esa paridad?]
- [NEEDS CLARIFICATION: ¿La propuesta reemplaza o complementa el pipeline existente y `probar-video`? ¿Se permite refactorizar a módulos compartidos en lugar de duplicar?]
- [NEEDS CLARIFICATION: ¿Cómo se mantiene la regla de particiones y evaluación (variantes agrupadas por video, sin fugas) al exponer aumento de datos configurable?]
- [NEEDS CLARIFICATION: ¿Existe demanda validada o un caso de uso medible que justifique dos pipelines frente a extender el pipeline único actual?]

## Sources

- `vision_pipeline/README.md` (repo local; sin URL)
- `vision_pipeline/src/vision_pipeline/capture.py` (repo local; sin URL)
- `vision_pipeline/src/vision_pipeline/pipeline.py` (repo local; sin URL)
- `vision_pipeline/src/vision_pipeline/clasificacion/preparacion.py` (repo local; sin URL)
- `vision_pipeline/src/vision_pipeline/clasificacion/video_externo.py` (repo local; sin URL)
- `vision_pipeline/config/dataset.json` (repo local; sin URL)
- `vision_pipeline/config/clasificacion.json` (repo local; sin URL)
- `specs/001-app-movil-lsec/spec.md` (repo local; sin URL)
- `specs/004-filtro-mediapipe/spec.md` (repo local; sin URL)
- `specs/005-encuadre-video/spec.md` (repo local; sin URL)
- `specs/006-clasificador-glosas/spec.md`, `plan.md`, `research.md`, `quickstart.md`, `contracts/evaluacion.md`, `contracts/entrada-salida.md` (repo local; sin URL)
- `android/app/build.gradle.kts`, `android/app/src/main/java/com/traductorLSEC/ml/LocalModelProcessor.kt` (repo local; sin URL)
- `.specify/memory/constitution.md`, `AGENTS.md` (repo local; sin URL)

_No se consultaron URLs externas en esta investigación; todas las fuentes son artefactos del repositorio local._
