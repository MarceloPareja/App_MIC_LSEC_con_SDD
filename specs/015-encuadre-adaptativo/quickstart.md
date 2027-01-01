# Guía de Validación Rápida: Encuadre Anatómico Adaptativo y Análisis en 480×480

**Feature**: `015-encuadre-adaptativo`  
**Spec**: [spec.md](file:///c:/Users/marpa/Documents/App_MIC_LSEC_con_SDD/specs/015-encuadre-adaptativo/spec.md) | **Contratos**: [framing-compatibility.md](file:///c:/Users/marpa/Documents/App_MIC_LSEC_con_SDD/specs/015-encuadre-adaptativo/contracts/framing-compatibility.md)

## Prerrequisitos

- Entorno virtual de `vision_pipeline/` activo (Python 3.11–3.13 con dependencias `[dev]`, OpenCV y MediaPipe instalados).
- Ejecutar los comandos desde `vision_pipeline/` (las rutas de `config/dataset.json` son relativas a ese directorio).
- Para pruebas con videos reales: `../dataset/` (videos `16:9`) y `../test_videos/` (videos móviles `9:16`, fuera de Git).

## 1. Validación de compilación y pruebas automatizadas (Unitarias y Contratos)

```powershell
cd vision_pipeline
.\.venv\Scripts\Activate.ps1
python -m compileall -q src tests
pytest tests/test_geometry.py tests/test_dataset_conditioning.py tests/test_dataset_analyzer.py tests/test_dataset_contracts.py tests/test_config.py
```

**Resultados esperados:**
- Compilación sin errores.
- Pruebas de geometría `16:9` (medio cuerpo, unimanual, desplazamiento + relleno en un eje), `9:16` (recorte vertical, tope de 30 px, plano cerrado con mayor lado y sin relleno 4-lados), inicialización EMA desde cuadro 0, transición en cuadro `k > 0`, retención ante fallo intermedio y validación de esquemas JSON pasan al 100 %.

## 2. Suite completa de no regresión

```powershell
pytest
```

**Resultado esperado:** Sin regresiones en pruebas existentes del pipeline, muestreo, filtros, contratos y clasificador.

## 3. Validación sobre videos de referencia (`16:9` y móviles `9:16`)

Validar con `validate-config` y pruebas sobre muestra controlada (sin modificar `dataset/`):

```powershell
python -m vision_pipeline validate-config --config config/dataset.json
python -m vision_pipeline build-dataset --config config/dataset.json --max-videos 10 --output-root ../out/validacion_015 --force
```

**Verificaciones clave:**
- En los `metadata.json` generados en `../out/validacion_015`:
  - `preprocess.framing.method == "adaptive_signer"` en ≥ 95 % de las muestras.
  - `transforms[0].mode == "adaptive_signer"` en videos con persona visible desde el cuadro 0 (sin salto inicial de escala).
  - En todos los `transforms[]`: `pad[0] == 0` o `pad[1] == 0` (nunca relleno en ambos ejes) y `output_size == [640, 640]`.
  - Mediana de área de relleno negro en `16:9` ≤ 25 %.
- Validar videos móviles `9:16` en `../test_videos/` comprobando relleno exclusivo en una sola dimensión y porcentaje ≤ 43.8 % incluso en planos cerrados.

## 4. Regeneración del conjunto de datos completo y auditoría de métricas (SC-001 a SC-006)

```powershell
python scripts/regenerar_encuadre.py --config config/dataset.json --workers 4 --force
python -m vision_pipeline inspect-dataset --root ../dataset_out
python scripts/auditar_encuadre.py ../dataset_out
```

**Criterios de aceptación finales:**
- **SC-001**: ≥ 95 % de las 910 muestras válidas con `method == "adaptive_signer"`.
- **SC-002**: Mediana de área de relleno negro en `16:9` ≤ 25 %.
- **SC-003**: 100 % de muestras `9:16` con relleno en ≤ 1 dimensión y ≤ 43.8 % en planos cerrados.
- **SC-004**: 0 % de saltos iniciales de escala en cuadro 0 para videos con persona detectable.
- **SC-005**: Mediana de duración por video ≤ `4.43 s/video` (≤ +15 % sobre `3.85 s/video`).
- **SC-006**: 100 % de conformidad con `framing.schema.json` y `metadata.schema.json`, y carga sin errores en los flujos de `002-modelo-lstm` / `vision_pipeline.clasificacion`.

## Validación de la fase 10

En Windows con Python 3.11.9, la suite completa pasó con 495 pruebas. Se usó
un directorio temporal de dependencias `vision_pipeline/.venv-convergencia-deps`
con NumPy 1.26.4 y OpenCV 4.10.0.84 sobre el entorno de clasificación con
TensorFlow 2.16.1. El entorno original tenía NumPy 2.4.6 y fallaba al importar
TensorFlow.

Se analizaron en memoria cuatro videos de `test_videos/` con el entorno de
preprocesamiento y los modelos locales. Dos eran de 720×1280 y ambos tuvieron
relleno máximo de 43,75 % en un solo eje. El video 1920×1080 también activó
el encuadre adaptativo. El video 484×360 utilizó el encuadre histórico.
La mediana de los cuatro tiempos fue 3,654 s. Esta muestra no acredita el
tiempo de regeneración de las 910 muestras para la nueva detección puntual.
Se conservó `dataset_out/` sin regenerarlo.

## Medición de latencia y tasa de procesamiento

Desde `vision_pipeline/`, con el entorno de preprocesamiento y los modelos locales

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
.\.venv-preprocesamiento\Scripts\python.exe scripts/medir_encuadre.py --config config/dataset.json --videos ../test_videos
```

La medición incluye lectura, encuadre, filtros y detección, y excluye la
exportación del conjunto. La latencia de inferencia mide cada llamada a
MediaPipe, incluidas las semillas. En Windows 10, Intel64 Family 6 Model 198,
24 núcleos lógicos, Python 3.11.9, OpenCV 4.14.0, MediaPipe 1.5.0 y NumPy
2.4.6, cuatro videos y 131 cuadros dieron 2,824 s/video de mediana,
10,723 cuadros/s, 17,342 ms de latencia mediana y 55,184 inferencias/s
(134 llamadas). Los resultados corresponden a una muestra local y no sustituyen
la medición de regeneración completa.

Tras corregir la alineación de máscaras se repitió la misma medición.
Los cuatro videos y 131 cuadros dieron 2,931 s/video de mediana,
10,268 cuadros/s, 18,007 ms de latencia mediana y 52,507 inferencias/s
(134 llamadas). Se usaron las mismas condiciones indicadas arriba.

## Regeneración y auditoría de convergencia

Se regeneraron 910 muestras con la estrategia `motion`, cuatro procesos y
límites de hilos nativos. Se conservó la salida anterior en
`dataset_out.respaldo_015`. La salida parcial del primer intento quedó en
`dataset_out.parcial_015` y se puede descartar tras revisar los resultados.

| Criterio | Resultado |
| --- | --- |
| SC-001 | 910/910 con `adaptive_signer` como método final. |
| SC-002 | 15,9375 % de relleno mediano en 910 videos 16:9. Se calculó la mediana de las transformaciones por video y luego la mediana del conjunto. |
| SC-003 | No hubo videos 9:16 en el lote. Las pruebas geométricas cubren ese formato. Ninguna de las 24 721 transformaciones del lote rellenó ambos ejes. |
| SC-004 | 909 transformaciones iniciales fueron adaptativas. La restante usó reserva porque MediaPipe no devolvió puntos en el cuadro 0. Las pruebas cubren la inicialización y la transición al primer cuadro válido. |
| SC-005 | Mediana de análisis de 3,0656 s/video. El campo `metrics.elapsed_ms` mide el análisis, incluida la detección, y excluye la escritura de artefactos. La concurrencia y el entorno pueden afectar la comparación con la línea base. |
| SC-006 | `inspect-dataset` validó 910 variantes sin errores. El consumidor LSTM cargó 910 muestras y compactó 13 650 cuadros. El clasificador auditó 910 muestras y declaró 902 elegibles y 8 excluidas por equivalencias de etiquetas sin revisar. |

Para auditar `motion` con el clasificador, se usó una copia de
`config/clasificacion.json` con `particiones.variante_base` igual a `motion`.
La configuración predeterminada espera `uniform`. La suite completa pasó con
497 pruebas y 17 advertencias en Python 3.11.9 con el entorno de dependencias
descrito en la fase 10. La contención visual de cabeza y manos no se verificó
manualmente en las 910 muestras.

## Regeneración completa (4 variantes) y auditoría de fase 12

Se actualizó `scripts/regenerar_encuadre.py` para respetar `config.sampling.strategies`
(`uniform`, `motion`, `quality`, `histogram`) sin fijar `motion`, y `builder.py` para
medir la latencia completa por muestra incluida la exportación (`processed.mp4` y las
4 variantes). Se regeneraron las 910 muestras (`3 640` variantes, `0` fallidas) en
Windows 10 (24 núcleos lógicos, 4 procesos con límites de hilos nativos, Python 3.11.9,
OpenCV 4.14.0, MediaPipe 1.5.0) en `890,742 s` de reloj total (`61,3 muestras/min`).

| Criterio | Resultado (Fase 12 — 4 variantes) |
| --- | --- |
| SC-001 | `910/910` (`100,0 %`) con `adaptive_signer` como método final (`3 640` variantes totales). |
| SC-002 | `18,125 %` de relleno mediano en los 910 videos `16:9` (objetivo `≤ 25 %`, base `43,8 %`). |
| SC-003 | `0` rellenos en dos ejes sobre `24 721` transformaciones; videos `9:16` validados en `test_videos/` (`short1.mp4`: `43,75 %`, `short2.mp4`: `41,56 %`). |
| SC-004 | `909/910` inician con `adaptive_signer` en cuadro 0; `vb_000188` usa respaldo en cuadro 0 e inicializa directamente en el primer cuadro detectable (`k = 4`, `FR-008`). |
| SC-005 | Mediana de tiempo **completo** por muestra (análisis + muestreo + exportación de `processed.mp4` y 4 variantes): **`3,7743 s/video`** (`p95 = 5,5396 s/video`); mediana de solo análisis (`metrics.elapsed_ms`): **`3,2793 s/video`**. |
| SC-006 | `inspect-dataset` validó las `3 640` variantes sin errores. El clasificador con su `config/clasificacion.json` predeterminado (`variante_base = uniform`) auditó `3 640` filas (`3 608` elegibles = `902 × 4`, `32` excluidas = `8 × 4` por equivalencias de etiquetas sin revisar, `0` errores de esquema). El consumidor LSTM cargó `910` muestras `uniform` (`13 650` cuadros, imágenes `640×640`) sin errores. |

### Comparabilidad de tiempos con la línea base (`SC-005`)

La línea base original de `3,85 s/video` corresponde a la mediana de `metrics.elapsed_ms`
(solo etapa de análisis/detección) medida en ejecución secuencial (`1` worker) sobre el
conjunto previo con `analysis_size = 256×256`. En la regeneración de fase 12 con
`analysis_size = 480×480` y 4 procesos concurrentes (con límite de hilos nativos), tanto la
mediana de solo análisis (`3,2793 s/video`, `-14,8 %`) como la mediana completa incluida la
exportación de las 4 variantes (`3,7743 s/video`, `-2,0 %`) permanecen por debajo de la
línea base de `3,85 s/video` y del techo de `4,43 s/video` (`+15 %`). Se deja constancia de
que el paralelismo de 4 workers puede introducir contención leve de CPU/E/S respecto a una
ejecución estrictamente secuencial, por lo que los valores completos son conservadores.

### Verificación de contención de cabeza y manos visibles (`T041`)

- **Método:** Comparación automatizada de todos los cuadros clave (`13 650` cuadros en las
  `910` muestras horizontales `16:9`) proyectando las referencias autorizadas de cuadro
  completo (`dataset_out.respaldo_015`, sin recorte) para cabeza (`nose`, ojos, orejas) y
  manos/muñecas (`left_wrist`, `right_wrist`, `left_hand_*`, `right_hand_*` con visibilidad
  suficiente y `out_of_frame = false`) sobre cada `crop_rect` generado por el encuadre
  adaptativo.
- **Hallazgos y corrección:** La primera pasada detectó `0` recortes de cabeza y `3`
  eventos de recorte de mano/muñeca en 2 muestras (`vb_000187` por muñeca baja junto a la
  cadera y `vb_000227` por dedos elevados sobre la cabeza). Tras ajustar las holguras
  verticales superior (`0,75 + margen`) e inferior (`0,45 + 0,5 * margen` con cadera
  detectada / `1,50` estimada) en `geometry.py` y regenerar el lote completo, la auditoría
  final registró **`0/13 650` recortes de cabeza y `0/13 650` recortes de manos/muñecas**.
- **Límites del método:** La verificación depende de la cobertura de puntos de MediaPipe
  Holistic en cuadro completo como referencia autorizada; no evalúa cuadros donde MediaPipe
  no detectó la mano en el video original (p. ej., por desenfoque extremo de movimiento) ni
  sustituye una inspección visual fotograma a fotograma en videos externos nuevos.
