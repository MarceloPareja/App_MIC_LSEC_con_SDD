# Data Model: Hallazgos y matriz de conformidad de la auditoría

**Feature**: `006-auditoria-ensemble-boosting` | **Fecha**: 2026-12-26

## Relaciones

```text
AuditReport
 ├── InventoriedModel (0..N)
 ├── ComparisonRow (0..N)
 ├── ConformanceCriterion (0..N)
 │    └── EvidenceRef (1..N)
 ├── Finding (0..N)
 └── Verdict (1)
```

## Entidades

### `InventoriedModel`

| Campo | Tipo | Obligatorio | Validación |
|---|---|---|---|
| `nombre` | `str` | Sí | No vacío |
| `componente` | `Literal["002-modelo-lstm","vision_pipeline"]` | Sí | — |
| `clasificacion` | `Literal["neural_entrenado","preentrenado_externo","contrato_datos"]` | Sí | — |
| `archivo` | `str` | Sí | Ruta existente |
| `proposito` | `str` | Sí | No vacío |

### `ConformanceCriterion`

| Campo | Tipo | Obligatorio | Validación |
|---|---|---|---|
| `id` | `str` | Sí | `C-001`… |
| `categoria` | `Literal["boosting","paralelo_lstm_cnn_softmax","correspondencia_propuesta"]` | Sí | — |
| `criterio` | `str` | Sí | No vacío |
| `estado` | `Literal["cumple","parcial","no_cumple"]` | Sí | — |
| `evidencia` | `list[EvidenceRef]` | Sí | ≥1 |
| `observacion` | `str` | Sí | No vacío |

### `EvidenceRef`

| Campo | Tipo | Validación |
|---|---|---|
| `archivo` | `str` | Ruta relativa existente |
| `linea` | `int \| null` | `>= 1` si existe |
| `detalle` | `str` | No vacío |

### `Finding` y `Verdict`

- `Finding`: `id`, `descripcion`, `severidad` (`alta|media|baja`), `remediacion`.
- `Verdict`: `boosting_implementado` (`bool`), `resumen`, `siguiente_paso`.

## Reglas de validación

- Todo criterio de la matriz referencia al menos una evidencia.
- El veredicto `boosting_implementado` solo puede ser `true` si todos los criterios de boosting
  están en `cumple`.
- Los hallazgos con severidad alta requieren remediación no vacía.
