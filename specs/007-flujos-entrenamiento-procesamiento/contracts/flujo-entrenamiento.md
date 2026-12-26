# Contrato del flujo de entrenamiento

**Feature**: `007-flujos-entrenamiento-procesamiento`

## Etapas obligatorias

1. **Entrada**: videos etiquetados de `lexical_level` (`lsec_lexical_level_1.0.0`) y `LSecFruits_subset` desde la raíz autorizada del dataset. Se conserva trazabilidad a video original, etiqueta (`label_clean`, `label_raw`, `label_source`) y hash.
2. **Preparación visual y MediaPipe**: reutilizar `DatasetBuilder` con la configuración de `dataset.json` (cadena `gaussian → saturation → grayscale → focus`, encuadre, máscara, landmarks Holistic, 10–15 keyframes). La misma imagen filtrada se usa para frames y detección. Se construye únicamente la variante de muestreo configurada para cada video.
3. **Muestreo configurable**: `uniform`, `motion`, `quality` o `histogram`; se aplica a cada video y obtiene entre 10 y 15 frames clave. Registrarlo en la configuración efectiva y en el paquete.
4. **Auditoría**: usar `auditar_dataset`; validar etiquetas, hashes, originales y variante `uniform` (o la declarada como base); registrar exclusiones y entradas inválidas.
5. **Particiones**: agrupar por video original y hash antes de contar; mínimo de dos videos independientes por glosa; glosas con un solo video se excluyen con motivo. Para N=2: `entrenamiento=1`, `validacion=0`, `prueba=1`, declarando la ausencia de validación independiente. Regla `heredada` o `proporciones` configurables; semilla reproducible; manifiesto congelado con `hash_asignaciones`.
6. **Preparación de secuencias**: cargar keyframes/keypoints desde el `dataset_out` temporal y aplicar `preparar_secuencia` (normalización por hombros, 10 pasos, 450 valores). Validación y prueba usan solo la variante base.
7. **Aumentación**: antes de normalizar, generar copias de las secuencias de entrenamiento según el catálogo y reglas de `data-model.md`: para cada técnica individual y cada combinación no vacía (hasta `2^k−1` copias), con semilla derivada reproducible. No aumentar validación ni prueba ni modificar el dataset original. Registrar técnicas, parámetros, orden y cantidad de copias.
8. **Entrenamiento del modelo**: crear/entrenar la red configurada con los `epochs`, `lote`, `tasa_aprendizaje`, `modo` y splits configurados, semilla fija y determinismo cuando la plataforma lo permita. Si la validación queda vacía (caso de clases con N=2 y ausencia global de validación), entrenar solo con entrenamiento y usar umbrales por defecto registrados, marcando la limitación; no calibrar umbrales con entrenamiento.
9. **Exportación**: guardar peso/modelo y paquete TFLite con vocabulario, orden de puntos, umbrales congelados, multiplicadores, hash y bloque `flujo_entrenamiento` completo (estrategia de muestreo, filtros, preprocesamiento, normalización, aumentación, epochs, splits, semilla).
10. **Evaluación**: evaluar el paquete en la partición de prueba reservada con `evaluar_paquete`; conservar probabilidades por muestra para gráficos; incluir exactitud, precisión, exhaustividad, F1, soporte por clase, matriz de confusión (con columna `indeterminado`), cobertura, exclusiones, bloqueos, revisión humana y configuración efectiva. Las predicciones indeterminadas cuentan como errores. Los valores de exactitud y demás métricas son informativos y no bloquean la ejecución ni la consideración de cumplimiento de requisitos; el informe los presenta como línea base para refinamiento iterativo del modelo (ajuste de filtros, muestreo, aumentación, epochs o splits).
11. **Informe**: generar ejecución en el directorio de informes (ver `informes-y-graficos.md`).

## Catálogo inicial de aumentación

Aplicado solo sobre secuencias de keypoints (no imágenes de frames):

| Técnica | Parámetros por defecto | Límite |
|---|---|---|
| `espejado_horizontal` | — | Invierte x e intercambia lados/nombres anatómicos izquierdo/derecho |
| `rotacion_ligera` | `angulo_max_grados: 14.0` | Ángulo absoluto `< 15°`, alrededor del centro de hombros |
| `traslacion` | `max_px_x: 15.0`, `max_px_y: 15.0` | Desplazamiento firmado hasta ±15 px en X y Y |
| `escala` | `factor_min: 0.85`, `factor_max: 1.15` | Excursión hasta ±15 % |

> `rotacion_perspectiva` y `rotacion_articulaciones` quedan pospuestas para iteraciones posteriores; en esta versión se rechazan como técnicas desconocidas.

- Técnicas configuradas `k`: se generan `2^k − 1` copias por muestra de entrenamiento, una por subconjunto no vacío en orden configurado. Ejemplo: espejado + rotación = 3 copias (espejado, rotación, espejado+rotación).
- Las copias conservan el grupo de partición del video original y no cruzan particiones; los duplicados exactos se registran sin alterar la agrupación.
- Puntos ausentes/máscara cero permanecen ausentes; las transformaciones deben mantener finitud, rango válido y coherencia de nombres al espejar.

## Particiones y reproducibilidad

- Regla heredada (`regla: "heredada"`): para `N >= 3`, exactamente la regla de 006 (`prueba=1` si N=3; si N>3, entero más cercano a N/4 con mitades hacia arriba; `desarrollo=N−prueba`; `validacion=máx(1, piso(desarrollo/5))`; `entrenamiento=resto`).
- Regla por proporciones (`regla: "proporciones"`): ver `data-model.md`; `N=2` siempre 1/0/1; `N>=3` reserva mínimos y reparte el resto por resto mayor con semilla.
- `N=1`: excluida con `soporte_insuficiente`.
- Repetir con misma configuración, semilla y datos produce mismas particiones, mismos índices de muestreo y mismas copias aumentadas; métricas equivalentes dentro del determinismo de la plataforma.
- Cambiar cualquier valor válido de muestreo, aumentación, epochs o splits no requiere modificar código y queda reflejado en la configuración efectiva y el comportamiento.

## Errores y salidas

- Epochs/lote no entero, cero o negativo; splits inválidos (proporción negativa, suma distinta de 1, entrenamiento o prueba en 0, partición vacía no permitida); estrategia desconocida; técnica desconocida o parámetro fuera de límite; técnica repetida: error accionable antes de entrenar, sin modelo ni informe parcial.
- Video con menos de 10 frames válidos o fallo persistente de MediaPipe: cada fallo transitorio de detección se reintenta hasta 3 veces; si persiste tras agotar los reintentos, se registra como no procesable con motivo, no genera muestra parcial y el lote continúa.
- Fallo de lectura de video o ruta no autorizada: error comprensible, sin paquete parcial.
- Dataset vacío: la ejecución informa conteos en cero y bloqueo, sin error no controlado.
- Exactitud baja o inferior al 80 % de referencia: **no es un error ni un bloqueo**; la ejecución se considera exitosa, el informe reporta la métrica, gráficos y sugerencias de refinamiento para la siguiente iteración.
- Revisión humana pendiente o prueba vacía: bloqueo operativo/de datos que se lista en el informe; no confunde un bloqueo operativo con un resultado de exactitud bajo.
- Los artefactos de entrenamiento se escriben solo bajo las raíces de salida configuradas e ignoradas por Git.
