# Contrato de CLI: `generador_oraciones` (`010-glosario`)

**Punto de entrada**: `python -m generador_oraciones <subcomando> [opciones]` (o `generador-oraciones` tras `pip install -e .`).

## Subcomandos

### 1. `generar`
Genera una o más oraciones coherentes en español a partir de respuestas JSON/JSONL del modelo entrenado.

```text
python -m generador_oraciones generar
  (--entrada <ruta.json|ruta.jsonl> | --glosas <g1,g2,...>)
  [--salida <ruta.json>]
  [--formato {canonico,movil}]           # defecto: canonico
  [--max-glosas <int>]                   # defecto: 4
  [--umbral-confianza <float>]           # defecto: 0.60
  [--umbral-descarte <float>]            # defecto: 0.35
  [--modo-ventana]                       # procesa secuencias largas emitiendo una oración por ventana
  [--diccionario <ruta.json>]            # opcional; por defecto usa el diccionario embebido de 324 glosas
```

- **Salida stdout / `--salida`**: JSON conforme a `oracion-salida.schema.json` (o sobre `inference-api.md` si `--formato movil`; lista de objetos si `--modo-ventana` emite múltiples oraciones).
- **Códigos de salida**: `0` éxito (incluye `estado: "low_confidence"` o `"indeterminado"` si la entrada era estructuralmente válida); `2` error de validación/formato de entrada o archivo ausente.

### 2. `validar-diccionario`
Valida el diccionario léxico-gramatical contra `diccionario-glosas.schema.json`, unicidad de `id`, integridad de alias y cobertura opcional contra un manifiesto de glosas.

```text
python -m generador_oraciones validar-diccionario
  [--diccionario <ruta.json>]
  [--manifiesto-glosas <ruta.json|ruta.csv>]
```

- **Salida**: JSON resumen (`valido`, `total_glosas`, `subconjuntos`, `errores`).
- **Códigos de salida**: `0` si es válido; `1` si presenta errores o glosas faltantes.

### 3. `listar-glosas`
Lista las glosas registradas en el diccionario con filtro opcional por subconjunto, categoría gramatical o campo semántico.

```text
python -m generador_oraciones listar-glosas
  [--subconjunto {lexical_level,fruits_subset}]
  [--categoria <categoria>]
  [--campo <campo_semantico>]
  [--formato {texto,json}]               # defecto: texto
```

### 4. `evaluar-rendimiento`
Ejecuta una batería reproducible de secuencias representativas y mide latencia media, p95, tasa de oraciones por segundo y condiciones del entorno (Principio IV).

```text
python -m generador_oraciones evaluar-rendimiento
  [--repeticiones <int>]                 # defecto: 100
  [--salida <ruta.json>]
```

- **Salida**: JSON con `total_oraciones`, `latencia_ms_media`, `latencia_ms_p95`, `latencia_ms_max`, `tasa_oraciones_s`, `cumple_objetivo_p95_20ms`, y `condiciones` (`equipo`, `sistema_operativo`, `python`, `descripcion_carga`).
