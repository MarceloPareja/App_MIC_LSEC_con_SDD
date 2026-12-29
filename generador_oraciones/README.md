# `generador_oraciones` — Generador de oraciones coherentes LSEC (`010-glosario`)

Paquete Python **100 % offline** que convierte las respuestas JSON producidas por los modelos entrenados de Lengua de Señas Ecuatoriana (LSEC) en oraciones coherentes en español, basado en las **324 glosas canónicas** del dataset `dataset_podado.rar` (`309` de `lsec_lexical_level_1.0.0` + `16` de `LSecFruits_subset`, consolidando `limon`/`LIMÓN`).

## Características principales

- **Diccionario léxico-gramatical completo (324/324 glosas)**: incluye normalización de tildes, mayúsculas, compuestos con `+`, marcadores `(1h)` y `-HS`, expansión limpia en español, género, número, plurales irregulares y campo semántico.
- **Adaptadores multi-contrato**: consume automáticamente:
  - `002-modelo-lstm` (`prediction.schema.json`: objeto individual o lista).
  - `vision_pipeline` (`Resultado` individual o stream JSONL con `estado`, `glosa`, `confianza`, `inicio_s`).
  - Lotes `resultados.json` de `etapas/inferencia.py` (`resultados[].inferencia`).
  - Formato canónico simple (`{"glosa": ..., "confianza": ..., "timestamp_ms": ...}`).
- **Motor morfosintáctico determinista**: reordenamiento LSEC→español (SVO), tiempos verbales (presente, pretérito, futuro según marcadores temporales), conjugación regular/irregular/reflexiva, concordancia de género/número en artículos, cuantificadores y adjetivos, contracciones (`al`, `del`), negación e interrogación.
- **Ventana de composición (RQF 3)**: límite configurable de **4 palabras/frases**, deduplicación consecutiva, reinicio por cambio de contexto/pausa temporal y reintento automático con respaldo determinista ante fallos recuperables.
- **Interfaz extensible**: protocolo `RefinadorOracion` (`RefinadorNulo` por defecto) para conectar un refinador LLM futuro sin modificar el núcleo.
- **Salida dual**: JSON canónico (`specs/010-glosario/contracts/oracion-salida.schema.json`) y sobre compatible con la aplicación móvil (`specs/001-app-movil-lsec/contracts/inference-api.md`).

## Instalación

```powershell
cd generador_oraciones
pip install -e ".[dev]"
```

## Uso rápido (CLI)

```powershell
# Validar integridad del diccionario de 324 glosas
python -m generador_oraciones validar-diccionario

# Generar oración desde glosas directas
python -m generador_oraciones generar --glosas comprar,cinco,manzana
python -m generador_oraciones generar --glosas el_ano_pasado,hermano,comprar,casa

# Generar desde respuestas JSON o JSONL del modelo (formato canónico o móvil)
python -m generador_oraciones generar --entrada predicciones.json
python -m generador_oraciones generar --entrada stream.jsonl --modo-ventana --formato movil

# Listar frutas del dataset
python -m generador_oraciones listar-glosas --subconjunto fruits_subset

# Medir latencia media, p95 y tasa de procesamiento (Principio IV)
python -m generador_oraciones evaluar-rendimiento --repeticiones 200
```

## Pruebas y verificación

```powershell
python -m compileall -q src tests
pytest -v
```

## Trazabilidad SDD

- Especificación: `specs/010-glosario/spec.md`
- Plan y contratos: `specs/010-glosario/plan.md`, `specs/010-glosario/contracts/`
- Diagramas UML: `specs/010-glosario/diagrams/`
- Tareas y PTS: `specs/010-glosario/tasks.md`, `specs/010-glosario/puntos-tarea.csv`
