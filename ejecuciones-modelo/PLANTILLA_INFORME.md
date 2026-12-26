# Plantilla de informe de entrenamiento

> Copiar esta estructura como `informe.md` dentro de `ejecuciones-modelo/<AAAAMMDD-HHMMSS>-<version_modelo>-<hash8>/`.
> Las carpetas de ejecución generadas están ignoradas por Git; solo esta plantilla y `.gitkeep` se versionan.

# Ejecución de entrenamiento — {{ version_modelo }}

- **Identificador**: `{{ id_ejecucion }}`
- **Fecha/hora**: `{{ fecha }}`
- **Versión del modelo**: `{{ version_modelo }}`
- **Hash del paquete**: `{{ hash_paquete }}`
- **Resultado**: `{{ exitosa | bloqueada | fallida }}`
- **Configuración efectiva**: [configuracion_efectiva.json](configuracion_efectiva.json)
- **Métricas de evaluación**: [metricas_evaluacion.json](metricas_evaluacion.json)

## 1. Resumen de configuración

- Estrategia de muestreo y parámetros efectivos.
- Filtros aplicados en orden (nombre y parámetros).
- Técnicas de aumentación, parámetros, orden y copias por muestra (`2^k−1`), solo en entrenamiento.
- `epochs`, lote, tasa de aprendizaje, modo, semilla y versión de normalización.
- Regla de particiones, proporciones, mínimo de videos y hash de asignaciones.

## 2. Dataset y particiones

- Subconjuntos procesados y conteos por clase y partición.
- Glosas excluidas con motivo y ausencia de validación declarada cuando corresponda.

## 3. Resultados de entrenamiento

- Epochs ejecutados, historial resumido y umbrales congelados.
- Calibración con validación o umbrales por defecto cuando la validación está ausente.

## 4. Evaluación de prueba

> Los valores de exactitud, precisión, exhaustividad y F1 son **línea base para refinamiento iterativo** y no bloquean la aceptación de requisitos.

- Exactitud, métricas macro/ponderadas, métricas por clase y matriz de confusión.
- Indeterminados contados como errores, cobertura de predicciones y bloqueos operativos.

## 5. Gráficos

- `graficos/matriz_confusion.png`
- `graficos/metricas_por_clase.png`
- `graficos/curvas_precision_recall.png`
- `graficos/curvas_roc.png` (cuando aplique)
- `graficos/historial_entrenamiento.png`
- `graficos/distribucion_confianza.png`

## 6. Capturas de la ejecución

<!-- Insertar captura: 01-comando-entrenamiento.png — comando ejecutado -->
<!-- Insertar captura: 02-salida-entrenamiento.png — salida de consola/entrenamiento -->
<!-- Insertar captura: 03-graficos.png — verificación de gráficos generados -->

## 7. Trazabilidad y limitaciones

- Comandos y configuración usados.
- La evaluación por video no garantiza generalización entre intérpretes.
- WER y secuencias de oraciones quedan fuera de esta iteración.
