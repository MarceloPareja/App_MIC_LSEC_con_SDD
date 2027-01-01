# Plan de Implementación: Encuadre Anatómico Adaptativo y Análisis en 480×480

**Branch**: `015-encuadre-adaptativo` | **Date**: 2026-12-31 | **Spec**: [spec.md](file:///c:/Users/marpa/Documents/App_MIC_LSEC_con_SDD/specs/015-encuadre-adaptativo/spec.md)

**Input**: Especificación funcional de [spec.md](file:///c:/Users/marpa/Documents/App_MIC_LSEC_con_SDD/specs/015-encuadre-adaptativo/spec.md), basada en la decisión aprobada `.specify/assessments/encuadre-adaptativo/decision.md` (Opción A) y aclaraciones de la sesión `2026-12-31`.

## Summary

Reemplazar el criterio restrictivo de activación de `adaptive_signer` en `vision_pipeline` por un encuadre anatómico basado en referencias del tren superior (requisito mínimo: ambos hombros visibles; cabeza, cadera y alcance de brazo detectados o estimados proporcionalmente), con desplazamiento dentro de bordes y relleno negro (*letterboxing*) simétrico en una sola dimensión (sin tope de 30 px en `16:9`; con tope de 30 px —15 px arriba / 15 px abajo— y regla de mayor lado disponible en `9:16` para evitar relleno en 4 lados). Inicializar el suavizado exponencial (EMA) desde el cuadro 0 (o primer cuadro válido `k > 0`) mediante una detección semilla inicial por video y detecciones adicionales cuando se observe movimiento fuera del recorte, aplicar los filtros visuales sobre el RGB encuadrado a `640×640`, ejecutar la extracción de puntos clave a resolución de análisis `480×480` con normalización coherente al nuevo encuadre, preservar al 100 % los contratos vigentes (`framing.schema.json` y `metadata.schema.json`) y regenerar `dataset_out/`.

## Technical Context

**Language/Version**: Python 3.11–3.13 (`vision_pipeline/`)  
**Primary Dependencies**: OpenCV (`cv2`), NumPy, MediaPipe Tasks (`HolisticLandmarker`), Pydantic v2, `jsonschema` (pruebas de contratos)  
**Storage**: Sistema de archivos local (`../dataset/` entrada de solo lectura; `../dataset_out/` salida regenerada con `processed.mp4`, `frames/*.png`, `keypoints.json`, `metadata.json`, `index.csv`, `summary.json`, fuera de Git)  
**Testing**: `pytest` (`vision_pipeline/tests/`), compilación estática `python -m compileall -q src tests`  
**Target Platform**: Windows / Linux local CPU para preprocesamiento offline del conjunto de datos  
**Project Type**: Paquete Python + CLI (`vision_pipeline`) dentro de monorepo LSEC  
**Performance Goals**: Mediana de procesamiento ≤ `4.43 s/video` (≤ +15 % respecto a la línea base de `3.85 s/video`, `SC-005`)  
**Constraints**:
- Lienzo de salida fijo en `640×640` (`FR-010`) y análisis de puntos clave en `480×480` (`FR-010`).
- Contrato `framing.schema.json` inmutable (`additionalProperties: false`, `pad: [pad_x, pad_y]` simétrico, `pad_x == 0 or pad_y == 0`).
- Privacidad: videos, frames, keypoints y `dataset_out/` nunca versionados en Git.
- Código, identificadores nuevos, comentarios y documentación en español (Constitución II).

**Scale/Scope**: 910 videos únicos `16:9` en `dataset/` (~60–65 min de regeneración completa) + videos móviles `9:16` de referencia en `test_videos/`; 4 módulos fuente principales y 4–5 archivos de pruebas en `vision_pipeline/`.

## Constitution Check

*GATE: Evaluado antes de Fase 0 y re-evaluado tras Fase 1.*

| Principio / Regla | Estado Pre-Fase 0 | Estado Post-Fase 1 | Evidencia / Mitigación |
|-------------------|-------------------|---------------------|------------------------|
| **I. Arquitectura cliente-servidor y MVC** | PASS | PASS | Alcance acotado al pipeline offline `vision_pipeline/`; preserva separación de responsabilidades y contratos consumidos por modelos y futuro backend sin tocar `android/`. |
| **II. Código y documentación en español** | PASS | PASS | Todos los artefactos de diseño (`research.md`, `data-model.md`, `contracts/`, `quickstart.md`) y los nuevos símbolos/pruebas se redactan en español. |
| **III. Pruebas antes de implementación** | PASS | PASS | `FR-014` y `quickstart.md` fijan pruebas unitarias, de integración y de contrato antes de modificar lógica productiva y antes de regenerar `dataset_out/`. |
| **IV. Calidad, regresión y rendimiento** | PASS | PASS | Se ejecuta suite completa `pytest`, `compileall` y medición documentada de mediana de tiempo por video (`SC-005 <= 4.43 s/video`). |
| **V. Diseño trazable con UML** | PASS | PASS | `data-model.md` incluye diagramas UML/Mermaid de estados y secuencia trazables a `FR-001..FR-014` y `SC-001..SC-006`. |
| **Restricciones de privacidad** | PASS | PASS | Pruebas automatizadas usan frames/landmarks sintéticos; validaciones con video real solo en `dataset/` y `test_videos/` (ignorados en `.gitignore`). |

*Resultado del Gate*: **APROBADO sin violaciones ni excepciones.**

## Project Structure

### Documentation (this feature)

```text
specs/015-encuadre-adaptativo/
├── spec.md                              # Especificación funcional (con aclaraciones 2026-12-31)
├── plan.md                              # Este archivo (/speckit-plan)
├── research.md                          # Decisiones técnicas y análisis de alternativas (Fase 0)
├── data-model.md                        # Entidades, invariantes y diagramas UML de estados/secuencia (Fase 1)
├── quickstart.md                        # Guía ejecutable de validación y regeneración (Fase 1)
├── checklists/
│   └── requirements.md                  # Checklist de calidad de especificación (16/16)
├── contracts/
│   └── framing-compatibility.md         # Contrato de compatibilidad con framing.schema.json y config (Fase 1)
└── tasks.md                             # Pendiente (/speckit-tasks)
```

### Source Code (repository root)

```text
vision_pipeline/
├── config/
│   └── dataset.json                     # Actualizar landmarks.analysis_size -> [480, 480] (mantener output_size [640, 640])
├── src/vision_pipeline/
│   ├── config.py                        # Añadir crop.vertical_pad_max_px: int = 30 con validación
│   ├── geometry.py                      # Encuadre anatómico del tren superior, desplazamiento, single-axis y regla 30 px / mayor lado
│   └── dataset/
│       ├── conditioning.py              # Inicialización EMA directa en cuadro 0 / k > 0, retención en fallo intermedio, encuadrar_semilla()
│       └── analyzer.py                  # Detección semilla inicial y detecciones adicionales por movimiento externo + análisis en 480x480 post-filtros
└── tests/
    ├── test_geometry.py                 # Pruebas anatómicas 16:9, 9:16 (30 px, mayor lado), sin relleno bidimensional
    ├── test_dataset_conditioning.py     # Pruebas EMA desde cuadro 0, transición k > 0, retención en fallo intermedio
    ├── test_dataset_analyzer.py         # Pruebas de detección semilla en cuadro 0, orden encuadre->filtros->480x480, normalización
    ├── test_dataset_contracts.py        # Regresión de framing.schema.json y metadata.schema.json + invariante single-axis
    └── test_config.py                   # Validación de crop.vertical_pad_max_px y config/dataset.json (640x640 / 480x480)
```

**Structure Decision**: Se mantiene la estructura existente del paquete `vision_pipeline/` sin crear nuevos paquetes ni duplicar módulos, concentrando la geometría pura en `geometry.py`, la gestión de estado EMA y encuadre en `dataset/conditioning.py`, la orquestación de detección semilla y análisis `480×480` en `dataset/analyzer.py`, y la configuración en `config.py` + `config/dataset.json`.

## Complexity Tracking

Durante la convergencia se añadió una detección semilla adicional cuando la vista
reducida registra movimiento fuera del recorte anterior. Permite recuperar manos
que salen bruscamente del encuadre. La detección normal continúa sobre el cuadro
filtrado a 480×480. Su coste depende del movimiento de la escena y requiere
medición con videos representativos. El suavizador y las referencias de máscara
se reproyectan al recorte actual antes de utilizarse.

La detección adicional se limita a cuadros con cambios externos al recorte. Se debe verificar su coste frente al objetivo SC-005 en escenas representativas.
