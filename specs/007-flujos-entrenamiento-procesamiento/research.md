# Research: Flujos separados de entrenamiento y procesamiento

**Feature**: `007-flujos-entrenamiento-procesamiento` | **Date**: 2026-12-26

Este documento resuelve las incógnitas técnicas del plan antes del diseño detallado. No se necesita `NEEDS CLARIFICATION`: las decisiones de la persona usuaria están en `spec.md` y los requisitos de gráficos/informes/documentación se incorporan al alcance.

## Decisión 1 — Separar orquestadores sobre un núcleo común

- **Decisión**: Crear `vision_pipeline.flujos` con `flujo_entrenamiento.py` y `flujo_procesamiento.py` como orquestadores independientes, compartiendo `configuracion.py` y `comun.py`. Reutilizar `DatasetBuilder`, filtros existentes, MediaPipe, `preparar_secuencia`, red LSTM, exportación TFLite, evaluación y partes reutilizables de `video_externo.py`.
- **Rationale**: Cumple FR-001 (dos flujos identificables con definición versionada compartida) sin duplicar filtros, extracción de keypoints ni normalización. Evita divergencia entre entrenamiento y procesamiento, que es el riesgo principal señalado en la evaluación de la idea.
- **Alternativas consideradas**: (a) Duplicar el pipeline en dos paquetes: rechazado por mantenimiento y riesgo de paridad; (b) extender solo los comandos actuales con banderas: rechazado porque mezcla responsabilidades y no deja explícita la estrategia registrada en entrenamiento.

## Decisión 2 — Configuración dedicada por flujo y compatibilidad con JSON existentes

- **Decisión**: Agregar `vision_pipeline/config/flujo_entrenamiento.json` y `vision_pipeline/config/flujo_procesamiento.json`. El flujo de entrenamiento referencia `config/dataset.json` para filtros/encuadre/MediaPipe y `config/clasificacion.json` para red/umbrales, y sobrescribe muestreo, aumentación, epochs, splits, semilla y rutas de salida. La configuración efectiva resultante se guarda en el paquete y en la ejecución.
- **Rationale**: Permite cambiar el flujo de entrenamiento editando un archivo documentado (`CONFIG_ENTRENAMIENTO.md`) sin tocar código y sin romper las pruebas y comandos de las especificaciones 004–006. La precedencia explícita evita ambigüedad entre archivos.
- **Alternativas consideradas**: (a) Incrustar todo en `clasificacion.json`: rompe la separación conceptual y mezcla parámetros del flujo con los de la red; (b) configuración solo por argumentos CLI: no deja una configuración reproducible versionable de forma sencilla.

## Decisión 3 — Particiones parametrizadas con mínimo de dos videos

- **Decisión**: Extender `particiones.py` para aceptar configuración de particiones con `minimo_videos: 2`, regla `heredada` (equivalente a 006 para N ≥ 3, adaptada a N = 2) o `proporciones` configurables con validación de suma 1. Para N = 2, asignar 1 video a entrenamiento, 0 a validación y 1 a prueba, dejando la ausencia de validación declarada en el manifiesto y el informe. Para N ≥ 3 con regla heredada, conservar la fórmula 006; con proporciones, garantizar al menos entrenamiento y prueba y asignar el resto de forma determinista con la semilla. Las glosas con 1 video se excluyen con motivo. Emitir manifiesto versionado `clasificacion.particiones/1.1` y aceptar manifiestos `1.0` heredados.
- **Rationale**: Cumple FR-022 y SC-004: parametriza la regla anterior, reduce el mínimo a 2 y conserva la exclusión de glosas de un solo video. Agrupar por video original y hash antes de aumentar garantiza que ninguna variante o copia cruce particiones.
- **Alternativas consideradas**: (a) Mantener mínimo 3 fijo: incumple la aclaración de la persona usuaria; (b) splits arbitrarios sin validaciones de no fuga: arriesga métricas inválidas y contradice FR-008.

## Decisión 4 — Aumentación determinista sobre secuencias de keypoints

- **Decisión**: Implementar `flujos/aumentacion.py` con un catálogo geométrico aplicado sobre copias de `Secuencia`/`Cuadro`/`Punto` antes de `preparar_secuencia`, nunca sobre imágenes de frames ni sobre validación/prueba. Catálogo inicial:
  - `espejado_horizontal`: invierte x y normaliza nombres/etiquetas de lados izquierdo/derecho.
  - `rotacion_ligera`: rotación en el plano con ángulo absoluto menor a 15° alrededor del centro de hombros.
  - `traslacion`: desplazamiento firmado en X e Y de hasta 15 px sobre la imagen procesada.
  - `escala`: factor entre 0,85 y 1,15 (hasta ±15 %).
  - Quedan pospuestas para iteraciones posteriores `rotacion_perspectiva` y `rotacion_articulaciones` por decisión de la persona usuaria; no forman parte del catálogo inicial ni de la validación de esta iteración.
  Para `k` técnicas configuradas generar una copia por cada subconjunto no vacío en orden declarado (hasta `2^k−1` copias), con sub-semilla derivada de `semilla + identidad de muestra + subconjunto + parámetros`. Registrar técnicas, parámetros y semilla aplicados; mantener agrupación por video original.
- **Rationale**: Cumple FR-006 y FR-023. Aplicar sobre keypoints es económico, reproducible y coherente con la entrada del modelo (puntos normalizados); permite probar límites y mapear cada copia a la muestra original.
- **Alternativas consideradas**: (a) Aumentar imágenes antes de MediaPipe: descarta la decisión de la persona usuaria y multiplica el costo de inferencia; (b) aumentar directamente el tensor normalizado: dificulta interpretar píxeles y el intercambio de manos; (c) mostrar un solo aumento aleatorio por epoch: no cumple las copias por técnica y combinación acordadas.

## Decisión 5 — Paquete de modelo con configuración de flujo versionada

- **Decisión**: Extender `exportacion.py` y los metadatos del paquete con un bloque `flujo_entrenamiento` que contiene: `esquema`, `version_esquema`, `estrategia_muestreo`, `filtros` efectivos con parámetros, subconjunto de configuración de dataset relevante (crop/mask/mirror/landmarks/sampling), versión de normalización, `aumentacion`, `epocas`, `splits` (regla, proporciones, mínimo, semilla, hash de particiones) y `version_modelo`. El bloque entra al cálculo de `hash_paquete`. El flujo de procesamiento exige y valida este bloque; los comandos heredados `inferir`/`evaluar` siguen aceptando paquetes 1.0 sin bloque para no romper la especificación 006.
- **Rationale**: Cumple FR-014 y FR-015: procesamiento no puede usar una estrategia distinta de la entrenada y rechaza paquetes sin información de flujo. Incrustarlo en el paquete evita desincronización con archivos externos.
- **Alternativas consideradas**: (a) Leer de nuevo `dataset.json` en procesamiento: si el archivo cambia, el flujo usaría filtros/muestreo distintos al entrenamiento; (b) guardar un sidecar aparte: se pierde si solo se copia el paquete y no queda cubierto por el hash.

## Decisión 6 — Gráficos con scikit-learn/matplotlib e informes Markdown ignorados

- **Decisión**: Agregar `scikit-learn` y `matplotlib` al extra `clasificacion` de `pyproject.toml`. Generar gráficos con backend `Agg` en `flujos/graficos.py`: matriz de confusión con `ConfusionMatrixDisplay`, curvas precisión-recall/ROC por clase con `PrecisionRecallDisplay`/`RocCurveDisplay` cuando el paquete/evaluación exponga probabilidades, barras comparativas por clase con `sklearn.metrics.precision_recall_fscore_support` y matplotlib, e historial de entrenamiento. Escribir cada ejecución en `ejecuciones-modelo/<AAAAMMDD-HHMMSS>-<version>-<hash8>/` con `informe.md`, `configuracion_efectiva.json`, `metricas_evaluacion.json`, `graficos/*.png` y `capturas/README.md`; el informe incluye secciones y marcadores Markdown para capturas. Versionar solo `ejecuciones-modelo/PLANTILLA_INFORME.md`; ignorar el resto en `.gitignore`.
- **Rationale**: Cumple el requisito de visualizaciones con scikit-learn de preferencia, deja espacio explícito para capturas y evita versionar resultados de ejecuciones o datos sensibles. Mantener matplotlib fuera de la ruta de inferencia evita penalizar SC-007.
- **Alternativas consideradas**: (a) Solo JSON: no cumple representaciones visuales; (b) generar gráficos dentro del modelo o inferencia: agrega latencia innecesaria; (c) versionar informes con rutas/resultados reales: riesgo de privacidad y ruido en Git.

## Decisión 7 — Procesamiento de video grabado y stream con ventanas de 1 s

- **Decisión**: `flujo_procesamiento.py` acepta `--video` (archivo con `--inicio`/`--fin` opcionales) o `--stream` (archivo, URL RTSP/HTTP o índice de cámara). Para video grabado usa la estrategia registrada en el paquete sobre el segmento delimitado. Para stream, captura con OpenCV y agrupa cuadros en ventanas de 1 s; cada ventana completa se escribe temporalmente en un directorio de trabajo ignorado y pasa por la misma extracción/muestreo del paquete. Cada ventana produce una línea de resultado JSON (reconocido o indeterminado con motivo); una ventana incompleta o sin frames suficientes no confirma glosa. La detección automática de inicio/fin de seña queda fuera de esta iteración.
- **Rationale**: Cumple FR-012, FR-014 y FR-018 con el pipeline existente basado en archivos/video, sin requerir `LIVE_STREAM` de MediaPipe (limitación ya documentada). Permite delimitar por 1 s según la aclaración de la persona usuaria y reportar resultados trazables por ventana.
- **Alternativas consideradas**: (a) Implementar streaming nativo de MediaPipe: fuera de alcance y mayor riesgo; (b) usar una ventana deslizante: no fue pedida y complica la reproducibilidad; (c) exigir segmentos pre-cortados en vivo: incumple FR-012.

## Decisión 8 — Documentación operativa y exposición de CLI

- **Decisión**: Agregar subcomandos a la CLI principal `python -m vision_pipeline`: `flujo-entrenamiento --config config/flujo_entrenamiento.json` y `flujo-procesamiento --config config/flujo_procesamiento.json --paquete <ruta> (--video ... | --stream ...)`. Mantener los comandos `python -m vision_pipeline.clasificacion.cli` existentes. Crear `CONFIG_ENTRENAMIENTO.md` en la raíz con instalación, archivos configurables, precedencia, ejemplos de muestreo/aumentación/splits/epochs, comando de ejecución, estructura de `ejecuciones-modelo/` y cómo insertar capturas; enlazarlo desde `vision_pipeline/README.md`.
- **Rationale**: Cumple FR-019 y el requisito explícito de documentación clara. Los comandos nuevos en la CLI principal reflejan que los flujos pertenecen al pipeline de visión; los comandos heredados preservan regresión.
- **Alternativas consideradas**: (a) Documentar solo en README: el archivo dedicado `CONFIG_ENTRENAMIENTO.md` fue pedido explícitamente; (b) reemplazar los comandos 006: rompería pruebas y flujos existentes.

## Decisión 9 — Exactitud como métrica de refinamiento no bloqueante

- **Decisión**: Tratar los valores de exactitud, precisión, exhaustividad y F1 como métricas informativas de línea base para refinamiento iterativo, no como compuertas de aceptación. Una ejecución con exactitud baja (incluso inferior al 80 % de referencia de SC-003) sigue siendo válida si completó preparación, entrenamiento, exportación, evaluación e informe sin errores de contrato. El informe registra los valores, gráficos, limitaciones y sugerencias de ajuste (filtros, muestreo, aumentación, epochs, splits) para la siguiente iteración. `aceptable`/`cumple_sc002` describen completitud operativa y trazabilidad, no una nota mínima.
- **Rationale**: El propósito del flujo es refinar la clasificación y detección mediante prueba y error; bloquear por exactitud impediría iterar y confundiría un fallo operativo con una oportunidad de mejora del modelo.
- **Alternativas consideradas**: (a) Mantener el 80 % como umbral bloqueante: contradice el propósito de refinamiento y frena experimentos legítimos; (b) eliminar por completo las métricas de exactitud: perdería la evidencia necesaria para comparar iteraciones y documentar avances.

## Riesgos y mitigaciones

- **Costo de aumentación combinatoria**: validar y registrar cantidad de copias; pruebas con k pequeño; el informe muestra el número de copias por técnica/combinación. No se impone un límite arbitrario no solicitado.
- **Clases con N = 2 sin validación independiente**: permitir entrenamiento con validación vacía y usar umbrales por defecto registrados, declarando la limitación en el informe; no calibrar con entrenamiento para evitar fuga.
- **Exactitud baja percibida como fallo**: el informe explica que el valor es línea base para refinamiento y no bloquea la aceptación; la persona responsable ajusta parámetros y repite el entrenamiento.
- **Dependencias de gráficos ausentes**: error accionable que indique instalar el extra `clasificacion`; `graficos: false` puede desactivar solo la generación visual, pero el informe Markdown y la configuración se generan igual.
- **Privacidad**: pruebas con secuencias sintéticas; ejecuciones reales bajo `ejecuciones-modelo/` y `out/` ignorados; sin imágenes, keypoints ni modelos en Git.
