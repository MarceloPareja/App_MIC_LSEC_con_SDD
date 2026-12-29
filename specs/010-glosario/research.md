# Investigación técnica y lingüística: Generador de oraciones LSEC (`010-glosario`)

**Feature**: `010-glosario` | **Fecha**: 2026-12-28

## 1. Inventario real del dataset (`dataset_podado.rar`)

A partir de la inspección directa del archivo `dataset_podado.rar` compartido en Google Drive (`955` entradas, `8.94 GB`), se confirmaron exactamente dos subconjuntos con etiquetas de señas:

| Subconjunto | Fuente dentro del archivo | Videos | Glosas únicas |
|---|---|---:|---:|
| `lexical_level` | `dataset/lsec_lexical_level_1.0.0/lexical_level/manifests/lexical_level_manifest.csv` | 834 | 309 |
| `fruits_subset` | `dataset/LSecFruits_subset/raw/<FRUTA>/*.mp4` | 76 | 16 |
| **Total consolidado** | Solapamiento único: `limon` (`LIMÓN`) presente en ambos | **910** | **324** |

### 1.1 Glosas de frutas (`LSecFruits_subset`, 16 glosas)

`BADEA`, `CAPULÍ`, `CAÑA`, `CIRUELA`, `COCO`, `GUABA`, `LIMÓN`, `MANGO`, `NARANJILLA`, `ORITO`, `SANDÍA`, `TAXO`, `TOMATE_DE_ÁRBOL`, `TORONJA`, `TUNA`, `UVILLA`.

### 1.2 Hallazgos lingüísticos relevantes en las 309 glosas de `lexical_level`

1. **Glosas compuestas con `+` o marcadores `(1h)` / `-HS`**:
   - `ACTUAR+AGENTE` (`actuar_agente`) → `"actor"`
   - `ALGUIEN+UNO` (`alguien_uno`) → `"alguien"`
   - `AUDICIÓN+PERSONA` (`audicion_persona`) → `"persona oyente"`
   - `AUDIOLOGÍA+AGENTE` (`audiologia_agente`) → `"audiólogo"`
   - `AUTO+AGENTE` (`auto_agente`) → `"conductor"`
   - `BARATO+(1h)MÁS` (`barato_1h_mas`) → `"más barato"`
   - `CADA UNO+UNO` (`cada_uno_uno`) → `"cada uno"`
   - `CARA+MISMO` (`cara_mismo`) → `"igual"` / `"parecido"`
   - `CHICA+AMIGA` (`chica_amiga`) → `"amiga"`
   - `ESCUCHAR+(1h)RUMBLE` (`escuchar_1h_rumble`) → `"escuchar un estruendo"`
   - `ESCUCHAR+RUIDO` (`escuchar_ruido`) → `"escuchar ruido"`
   - `INTERPRET+AGENTE` (`interpret_agente`) → `"intérprete"`
   - `MADRE+PADRE` (`madre_padre`) → `"padres"`
   - `NO+DEBE` (`no_debe`) → `"no debe"`
   - `NUECES+MANTEQUILLA` (`nueces_mantequilla`) → `"mantequilla de maní"`
   - `NIVEL A-ARRIBA` (`nivel_a_arriba`) → `"subir de nivel"`
   - `TODOS LOS AÑOS-HS` (`todos_los_anos_hs`) → `"todos los años"`
2. **Anomalías tipográficas del dataset que requieren normalización limpia**:
   - `ENGORGAR` (`engorgar`) → `"engordar"` (verbo)
   - `INCLUIRINVOLUCRAR` (`incluirinvolucrar`) → `"incluir"` (verbo)
   - `ENCENDIDO ENCENDIDO` (`encendido_encendido`) → `"encendido"` (adjetivo; no colapsar por error de token interno)
   - `D` (`d`) → `"D"` (deletreo / letra)
   - `AH,CLARO` (`ah_claro`) → `"¡Ah, claro!"` (interjección / frase hecha)
3. **Expresiones temporales y marcadores discursivos**:
   - Pasado: `el_ano_pasado`, `hace_mucho_tiempo` → orientan la conjugación verbal al pretérito perfecto simple (`compró`, `caminó`, `escuchó`, `decidió`).
   - Futuro: `la_proxima_semana` → orienta la conjugación al futuro perifrástico o simple (`va a comprar` / `comprará`).
   - Habitual / presente: `siempre`, `todos_los_anos_hs`, `con_poca_frecuencia`, `despues_de_la_escuela`, `noche`, `finalmente`.
4. **Expresiones interrogativas y negativas**:
   - Interrogativas: `por_que` (`¿Por qué ...?`), `cuantos` (`¿Cuántos ...?`).
   - Negativas: `no`, `ninguno`, `nada`, `no_bueno`, `no_debe`, `no_preocuparse`, `no_saber_nada`.
5. **Cuantificadores y numerales**:
   - `cinco`, `ciento`, `doscientos`, `mil`, `cuatro_dolares`, `muchos`, `alguno`, `cada`, `cualquier`, `un_poco`.
   - Cuando preceden a un sustantivo contable singular (`cinco` + `manzana`, `muchos` + `gato`), disparan pluralización regular/irregular en español (`cinco manzanas`, `muchos gatos`) y omiten artículo indeterminado redundante.

## 2. Reconciliación de contratos JSON del proyecto

### D1. Adaptación multi-contrato de entrada

En el repositorio coexisten dos contratos JSON de salida de inferencia:

1. **`002-modelo-lstm`** (`specs/005-modelo-lstm/contracts/prediction.schema.json`):
   - Campos clave: `schema_version`, `sample_id`, `predicted: {index, name, value}`, `probability`, `top3: [{index, name, probability}]`, `model`, `glossary`.
2. **`vision_pipeline`** (`specs/006-clasificador-glosas/contracts/entrada-salida.md`, `specs/007-flujos-entrenamiento-procesamiento/contracts/flujo-procesamiento.md` y `etapas/inferencia.py`):
   - Individual / JSONL de stream: `secuencia_id`, `estado` (`reconocido`|`indeterminado`|`invalido`|`omitida`|`error`), `glosa`, `confianza`, `probabilidades`, `cobertura`, `motivo`, `version_modelo`, `indice_ventana`, `inicio_s`, `fin_s`.
   - Lote `resultados.json`: `{"total": N, "resultados": [{"sample_id": ..., "inferencia": {"estado": ..., "glosa": ..., "confianza": ...}}]}`.
3. **Formato canónico simple**: `{"glosa": "manzana", "confianza": 0.9, "timestamp_ms": 1000}` o lista de ellos.

**Decisión**: Crear una capa `adaptadores.py` con autodetección estricta (validando rangos `0 <= confianza <= 1` y tipos) que convierta cualquier formato soportado a una lista ordenada de `GlosaDetectada`, preservando metadatos de origen y alternativas `top3`.

### D2. Enfoque del motor de generación de oraciones

- **Elegido**: Motor lingüístico determinista offline basado en:
  1. Diccionario léxico-gramatical versionado de las 324 glosas (`diccionario_glosas.json`).
  2. Planificador sintáctico por constituyentes (`Tiempo/Discurso`, `Interrogación`, `Negación`, `Sujeto`, `Verbo/Auxiliar`, `Objeto/Cuantificador`, `Atributo/Predicativo`, `Lugar/Complemento`).
  3. Realizador morfológico en español (artículos `el/la/los/las`, pluralización, concordancia de género/número en adjetivos, contracciones `a+el→al`, `de+el→del`, conjugación regular e irregular de los verbos del diccionario en presente, pretérito y futuro, pronombres reflexivos y puntuación).
  4. Protocolo `RefinadorOracion` desacoplado (`RefinadorNulo` por defecto) para enchufar un LLM local/remoto en futuras iteraciones con política de reintento y respaldo determinista.
- **Alternativas descartadas**:
  - Dependencia obligatoria de API LLM externa: viola operación offline, reproducibilidad determinista y presupuesto de latencia/costo.
  - Plantillas rígidas por tema: dejaría fuera la mayoría de las 324 glosas del dataset `lexical_level`.

### D3. Ventana de composición y control de contexto (RQF 3)

- `plan sistema/Requisitos.md` (RQF 3, flujo alterno 2.2) establece un límite de **4 palabras/frases** para la composición y reinicio ante cambio de contexto.
- **Decisión**: `VentanaOracion` mantiene un acumulador con `max_glosas = 4` (configurable), `umbral_pausa_ms = 5000` (salto temporal que separa oraciones), detección de cambio de contexto por marcador explícito o incompatibilidad de dominio/nueva cláusula completa, y deduplicación de repeticiones consecutivas idénticas.
- Flujo alterno 2.1 (reintento con la misma carga ante error): implementado en `GeneradorOraciones` con `max_reintentos = 1` (configurable) sobre fallos recuperables (`ErrorRecuperableGeneracion`) antes de degradar de forma segura al resultado determinista o informar error estructurado.

### D4. Salida compatible con la app móvil (`001-app-movil-lsec`)

- `specs/001-app-movil-lsec/contracts/inference-api.md` define el sobre `200 OK` de `POST /v1/translate` (`request_id`, `status: "completed"`, `outcome: "ok" | "low_confidence"`, `translation: {text, confidence, source_language: "ecs", target_language: "es"}`, `model`, `timing`, `warnings`).
- **Decisión**: Ofrecer tanto el contrato canónico rico (`oracion-salida.schema.json`) con toda la trazabilidad lingüística como la proyección directa `a_respuesta_movil()` conforme a `inference-api.md`.
