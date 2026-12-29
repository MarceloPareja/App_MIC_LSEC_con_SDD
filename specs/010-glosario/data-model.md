# Modelo de datos: Generador de oraciones LSEC (`010-glosario`)

**Feature**: `010-glosario` | **Fecha**: 2026-12-28

## 1. Entidades principales

### `EntradaDiccionario`
Define la representación léxico-gramatical de una glosa del dataset en `diccionario_glosas.json`.

| Campo | Tipo | Obligatorio | Descripción / Invariantes |
|---|---|---|---|
| `id` | `str` | sí | Identificador canónico en minúsculas ASCII (`^[a-z0-9]+(_[a-z0-9]+)*$`), único en el diccionario |
| `etiqueta_dataset` | `str` | sí | Etiqueta original del manifest o carpeta (`ACTUAR+AGENTE`, `TOMATE_DE_ÁRBOL`, etc.) |
| `subconjuntos` | `list[Literal["lexical_level", "fruits_subset"]]` | sí | Subconjuntos de `dataset_podado.rar` donde aparece la glosa (≥1) |
| `forma_espanol` | `str` | sí | Forma léxica limpia en español (sin `_`, `+`, `(1h)` ni erratas) |
| `categoria_gramatical` | `enum` | sí | `verbo`, `sustantivo`, `adjetivo`, `adverbio`, `numeral`, `cuantificador`, `negacion`, `interrogativo`, `temporal`, `frase_hecha`, `conector`, `pronombre`, `letra` |
| `genero` | `Literal["m", "f", "invariable"] \| None` | no | Género gramatical (obligatorio en sustantivos y adjetivos variables) |
| `numero` | `Literal["sg", "pl", "invariable"] \| None` | no | Número inherente (`pl` en `padres`, `ojos`, `drogas`, `palomitas`, `cascaras`, `fuegos_artificiales`, `cuatro_dolares`) |
| `subcategoria` | `str \| None` | no | Rasgo sintáctico (`persona`, `lugar`, `fruta`, `alimento`, `transitivo`, `intransitivo`, `reflexivo`, `modal`, `pasado`, `futuro`, `frecuencia`, `estado`, `exclamacion`, etc.) |
| `campo_semantico` | `str` | sí | Dominio temático (`frutas`, `alimentos`, `compras`, `personas`, `lugares`, `tiempo`, `emociones`, `acciones`, `comunicacion`, `educacion`, `salud`, `deportes`, `tecnologia`, `hogar`, `general`, etc.) |
| `plural_irregular` | `str \| None` | no | Plural explícito cuando no sigue regla regular |
| `aliases` | `list[str]` | sí | Variantes normalizadas y etiquetas alternativas que resuelven a este `id` |

### `GlosaDetectada`
Entrada normalizada procedente de cualquiera de los adaptadores JSON del modelo.

| Campo | Tipo | Obligatorio | Descripción / Invariantes |
|---|---|---|---|
| `glosa_original` | `str \| None` | no | Texto tal como llegó en el JSON de inferencia |
| `glosa_canonica` | `str \| None` | no | Identificador normalizado (presente si `estado == "reconocido"`) |
| `confianza` | `float \| None` | no | Probabilidad en `[0.0, 1.0]` |
| `estado` | `Literal["reconocido", "indeterminado", "invalido", "omitida", "error"]` | sí | Estado reportado por el modelo |
| `orden` | `int` | sí | Posición entera ≥ 0 tras ordenar por marca temporal o llegada |
| `timestamp_ms` | `float \| None` | no | Marca temporal en milisegundos (si viene en stream o entrada) |
| `formato_origen` | `Literal["modelo_lstm_002", "vision_pipeline", "vision_pipeline_lote", "canonico"]` | sí | Contrato JSON desde el cual se adaptó |
| `muestra_id` | `str \| None` | no | `sample_id` o `secuencia_id` de trazabilidad |
| `motivo_modelo` | `str \| None` | no | Motivo de indeterminación/error del modelo |
| `alternativas` | `list[AlternativaGlosa]` | sí | Hasta 3 candidatos alternativos (`glosa`, `probabilidad`) |
| `version_modelo` | `str \| None` | no | Identificador del modelo que generó la predicción |

### `ConfiguracionGenerador`

| Campo | Tipo | Defecto | Descripción |
|---|---|---|---|
| `max_glosas_ventana` | `int` | `4` | Máximo de palabras/frases por oración (RQF 3, `1..12`) |
| `umbral_descarte` | `float` | `0.35` | Confianza mínima para aceptar una glosa (`0.0..1.0`) |
| `umbral_confianza` | `float` | `0.60` | Confianza agregada mínima para `outcome = "ok"` (debajo → `low_confidence`) |
| `umbral_pausa_contexto_ms` | `float` | `5000.0` | Salto temporal que dispara cierre/reinicio de contexto |
| `deduplicar_consecutivas` | `bool` | `true` | Colapsa repeticiones consecutivas de la misma glosa |
| `max_reintentos` | `int` | `1` | Reintentos automáticos con la misma carga ante error recuperable |
| `reiniciar_por_cambio_contexto` | `bool` | `true` | Reinicia la ventana ante señal o salto de contexto |

### `OracionGenerada`

| Campo | Tipo | Descripción |
|---|---|---|
| `schema_version` | `"1.0"` | Versión del contrato de salida |
| `solicitud_id` | `str` | Identificador único `ora_<timestamp>_<hex>` |
| `estado` | `Literal["ok", "low_confidence", "indeterminado"]` | Resultado de dominio |
| `oracion` | `str` | Oración coherente generada en español (vacía si `indeterminado`) |
| `confianza` | `float` | Confianza agregada `[0.0, 1.0]` (promedio ponderado/mínimo penalizado de las glosas usadas) |
| `idioma_origen` | `"ecs"` | Código ISO 639-3 de LSEC |
| `idioma_destino` | `"es"` | Código de español |
| `glosas_usadas` | `list[TrazaGlosa]` | Glosas efectivamente incorporadas con su categoría y forma española |
| `glosas_descartadas` | `list[TrazaDescarte]` | Glosas omitidas por indeterminación, baja confianza o duplicado consecutivo |
| `reglas_aplicadas` | `list[str]` | Lista auditable de transformaciones aplicadas (p. ej. `expansion_compuesto`, `tiempo_pasado`, `plural_cuantificador`, `orden_svo`, `contraccion_al`) |
| `refinador_usado` | `str` | Nombre del refinador (`ninguno` si determinista puro) |
| `reintentos_realizados` | `int` | Número de reintentos ejecutados (`>= 0`) |
| `motivo` | `str \| None` | Motivo cuando `estado != "ok"` |
| `advertencias` | `list[str]` | Códigos no fatales (`LOW_CONFIDENCE`, `GLOSA_DESCONOCIDA`, `GLOSA_DESCARTADA`, `DUPLICADO_COLAPSADO`, `LIMITE_VENTANA_ALCANZADO`, `CAMBIO_CONTEXTO`, `RESPALDO_DETERMINISTA`) |
| `latencia_ms` | `float` | Duración exacta de generación en milisegundos |

## 2. Transiciones de estado de `VentanaOracion`

```text
[VACIA]
  ├─ agregar(glosa válida) ──────────────────────────────► [ACUMULANDO (1..3 glosas)]
  └─ agregar(glosa indeterminada/descartada) ────────────► [VACIA] (registra descarte)

[ACUMULANDO]
  ├─ agregar(misma glosa consecutiva) ───────────────────► [ACUMULANDO] (colapsa duplicado)
  ├─ agregar(glosa válida, total < max_glosas_ventana) ──► [ACUMULANDO]
  ├─ agregar(glosa válida, total == max_glosas_ventana) ─► emite OracionGenerada ─► [VACIA]
  ├─ agregar(salto temporal > umbral o cambio contexto) ─► emite OracionGenerada previa ─► [ACUMULANDO (nueva glosa)]
  ├─ cerrar() / finalizar() ─────────────────────────────► emite OracionGenerada ─► [VACIA]
  └─ reiniciar() ────────────────────────────────────────► [VACIA]
```
