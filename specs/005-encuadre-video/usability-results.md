# Resultados de usabilidad y encuadre (005)

## Alcance y limitaciones

Esta evaluación se ejecutó con secuencias sintéticas deterministas de landmarks (sin personas
reales ni videos personales) y con el protocolo de anotación descrito en
`specs/005-encuadre-video/quickstart.md` §6. Los resultados de abajo son una verificación
automatizada de geometría y transiciones; **no sustituyen** la revisión ciega con revisores
humanos ni la evaluación de usabilidad con al menos diez personas.

- **SC-005 (personas evaluadoras)**: no ejecutado. Se necesitan al menos 10 personas que procesen
  clips autorizados 16:9 y 9:16 y confirmen en la primera revisión que el signante y el área de
  señas están bien encuadrados sin asistencia. Estado: **pendiente** (0/10 personas; no se
  confirma el 90 %).
- **SC-002 / SC-004 (revisión ciega humana)**: pendiente sobre clips autorizados anotados por dos
  anotadores y revisores ciegos. Los números siguientes provienen de la secuencia sintética y de
  una heurística de salto (`max(delta centro, delta lado) > 10 % del lado menor de la fuente`),
  no de adjudicación humana.

## Evaluación sintética reproducible

Se usaron dos orientaciones (fuente 1280×720 y 720×1280), 30 cuadros por escenario, salida
640×640, `crop.adaptive_margin = 0.15`, `crop.adaptive_smoothing = 0.25` y los mismos landmarks
sintéticos de pose y ambas manos convertidos a coordenadas normalizadas de salida. Escenarios:
`centro_estable`, `desplazamiento_lateral`, `mano_cerca_borde` y `sin_landmarks`.

### SC-002: visibilidad de pose y ambas manos

| Orientación | Escenario | Cuadros elegibles | Cuadros visibles | % |
|---|---|---:|---:|---:|
| 16:9 | centro_estable | 30 | 30 | 100,00 |
| 16:9 | desplazamiento_lateral | 30 | 30 | 100,00 |
| 16:9 | mano_cerca_borde | 30 | 30 | 100,00 |
| 16:9 | sin_landmarks | 0 | 0 | n/a |
| 9:16 | centro_estable | 30 | 30 | 100,00 |
| 9:16 | desplazamiento_lateral | 30 | 30 | 100,00 |
| 9:16 | mano_cerca_borde | 30 | 30 | 100,00 |
| 9:16 | sin_landmarks | 0 | 0 | n/a |
| **Agregado** | | **180** | **180** | **100,00** |

En `sin_landmarks` todos los cuadros usaron `full_frame_fallback` (30/30 en cada orientación).

### SC-004: transiciones de riesgo y estabilidad

Transición de riesgo sintética: una mano cae dentro del margen de seguridad
(`adaptive_margin × max(ancho, alto)`) o fuera del `crop_rect` vigente.

| Orientación | Transiciones de riesgo | Sin salto brusco (heurística) | % sin salto | Casos near_edge | Riesgo con pose/manos visibles |
|---|---:|---:|---:|---:|---:|
| 16:9 | 75 | 73 | 97,33 | 75 | 75/75 (100,00 %) |
| 9:16 | 29 | 29 | 100,00 | 29 | 29/29 (100,00 %) |
| **Agregado** | **104** | **102** | **98,08** | **104** | **104/104 (100,00 %)** |

Desglose de saltos heurísticos: 2 transiciones en 16:9 (1 en `centro_estable` y 1 en
`desplazamiento_lateral`), ambas asociadas al paso entre `adaptive_signer` y
`full_frame_fallback`; 0 en 9:16. El criterio sintético de no salto brusco supera el 95 %, pero
la confirmación de SC-004 requiere la revisión ciega humana con adjudicación de desacuerdos.

## Pendiente para cerrar T024

1. Reclutar al menos 10 personas evaluadoras y registrar cuántas aceptan el encuadre en el primer
   intento para 16:9 y 9:16 (SC-005).
2. Anotar clips autorizados por dos anotadores (cabeza, torso, brazos y ambas manos) y adjudicar
   discrepancias.
3. Etiquetar transiciones `near_edge` con el margen configurado y someterlas a al menos dos
   revisores ciegos por transición, con tercer revisor para desacuerdos (SC-004).
4. Sustituir las cifras sintéticas de este documento por los numeradores, denominadores y
   porcentajes reales por orientación y en agregado.
