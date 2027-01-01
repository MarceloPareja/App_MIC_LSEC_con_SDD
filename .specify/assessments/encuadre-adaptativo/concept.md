# Concepto: Encuadre anatómico adaptativo y análisis en 480×480

- **Slug**: encuadre-adaptativo
- **Created**: 2026-12-31
- **Recommended option**: Opción A — Encuadre anatómico dinámico con EMA desde frame 0 y letterboxing simétrico en una dimensión

## Options

### Opción A — Encuadre anatómico dinámico con EMA desde frame 0 y letterboxing simétrico en una dimensión
- **Sketch**: Reemplazar las condiciones actuales de activación de `adaptive_signer` por un encuadre anatómico basado en el tren superior del signante (cabeza como límite superior con margen, cadera detectada o estimada desde hombros como límite inferior, y amplitud horizontal estimada a partir de la distancia máxima de hombros a muñeca). El encuadre se inicializa y aplica con suavizado EMA desde el primer frame para evitar saltos de escala iniciales. Cuando la ventana cuadrada excede el video original, aplica *letterboxing* simétrico en una sola dimensión (horizontal o vertical); en videos verticales, si el *letterbox* vertical excede 30 px del video original (distribuidos 15 px arriba y 15 px abajo) o se exceden ambas dimensiones, se omiten esos márgenes y se usa el mayor lado disponible sin encoger la imagen. Tras encuadrar el video original RGB, se aplican los filtros existentes, se extraen keypoints normalizados al nuevo encuadre con `analysis_size = 480×480` y se regenera `dataset_out`.
- **Appetite**: `small` (días)
- **Trade-offs**: Gana activación real del encuadre (objetivo ≥ 95 % frente al 0 % actual), reduce el relleno negro en `16:9` de 43.8 % a ~11–24 %, unifica la escala visual entre videos `16:9` y móviles `9:16`, protege el muestreo `motion` frente a saltos en el frame 0 y preserva compatibilidad con el contrato `pad: [pad_x, pad_y]`. Sacrifica ~1 hora de cómputo para regenerar `dataset_out` y requiere reentrenar modelos existentes; además, subir a `480×480` tras los filtros no garantiza mejorar por sí solo la cobertura de manos de MediaPipe.
- **Rabbit holes**: Sobre-ajustar factores antropométricos (estimación de cadera y extensión de brazo) para poses atípicas; desestabilizar pruebas de regresión de `005-encuadre-video`; introducir micro-oscilaciones visuales por EMA en clips cortos.

### Opción B — Ajuste mínimo: recorte central 1:1 fijo + análisis en 480×480
- **Sketch**: Desactivar el criterio adaptativo actual y aplicar un recorte cuadrado `1:1` fijo al centro en videos horizontales `16:9` (manteniendo *letterbox* horizontal estándar en `9:16`), subiendo `analysis_size` a `480×480` sin usar referencias anatómicas ni suavizado dinámico.
- **Appetite**: `small` (1–2 días)
- **Trade-offs**: Implementación trivial, cero *jitter* temporal y 0 % de bandas negras en videos `16:9`. Sacrifica la protección contra recorte de manos cuando el signante está descentrado o realiza señas amplias, no recorta el exceso vertical en videos móviles `9:16` (como `short2.mp4`) e incumple la prioridad de no cortar manos.
- **Rabbit holes**: Terminar introduciendo parches o excepciones por subconjunto al descubrir videos donde las manos quedan fuera del recorte central.

### Opción C — No intervenir ahora (mantener `full_frame_fallback` actual)
- **Sketch**: Conservar `dataset_out` sin cambios (`full_frame_fallback` con 43.8 % de franjas negras y `256×256`) y entrenar primero `013-bistream-mobilenet-lstm` sobre el dataset vigente antes de decidir si ajustar el preprocesamiento.
- **Appetite**: `small` (0 días de ingeniería inmediata)
- **Trade-offs**: Evita el costo inmediato de regeneración (~1 hora) y reentrenamiento. Sacrifica resolución útil en manos y rostro para los nuevos modelos visuales, mantiene el encuadre adaptable inoperante en el 100 % del dataset y perpetúa la brecha visual entre entrenamiento `16:9` e inferencia móvil `9:16`.
- **Rabbit holes**: Dedicar ciclos de ajuste de hiperparámetros en modelos visuales cuya limitación real proviene de frames con casi la mitad del área en negro.

## Recommendation

Se recomienda la **Opción A** porque ataca directamente todos los objetivos y métricas de éxito de `problem.md` dentro de un apetito `small`: desbloquea el encuadre adaptable en el ~100 % de los videos de medio cuerpo (pasando de `0/910`), reduce sustancialmente las bandas negras en `16:9` sin cortar manos, evita empeorar planos cerrados en móvil `9:16` gracias al tope de 30 px (15 px arriba / 15 px abajo) y al límite de una sola dimensión de *letterbox*, elimina el salto inicial con EMA desde el frame 0 y mantiene compatibilidad con `framing.schema.json` y los modelos consumidores actuales.

## Out of Scope (for the recommended option)

- Modificar la arquitectura, normalización o lógica de entrenamiento de `002-modelo-lstm` o `013-bistream-mobilenet-lstm`.
- Cambiar el conjunto o el orden de los filtros visuales respecto a MediaPipe (MediaPipe sigue operando después de los filtros).
- Reemplazar MediaPipe Holistic o resolver pérdidas de detección de palma por *motion blur* extremo / vista de canto.
- Implementar el encuadre en vivo dentro de la app Android (`android/`).
- Versionar `framing.schema.json` para padding asimétrico de 4 lados (se mantiene padding simétrico `[pad_x, pad_y]`).

## Assumptions to Validate

- La estimación antropométrica de cadera desde hombros y la extensión máxima de hombros a muñecas mantienen visibles cabeza y manos en ≥ 95 % de los cuadros tanto en `dataset/` (`16:9`) como en grabaciones móviles (`9:16`).
- Inicializar el EMA en el frame 0 elimina saltos bruscos de escala sin elevar la mediana de tiempo de procesamiento por encima de +15 % (`SC-006`).
- Los modelos consumidores (`002-modelo-lstm`, `013-bistream-mobilenet-lstm`) mantienen o mejoran su macro-F1 / accuracy al reentrenar con el `dataset_out` regenerado.
