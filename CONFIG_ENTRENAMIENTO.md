# Configuración de entrenamiento y procesamiento

Esta guía documenta los flujos separados de **entrenamiento** y **procesamiento**
del clasificador local de glosas LSEC (`007-flujos-entrenamiento-procesamiento`).
Ambos comparten un núcleo versionado de configuración, preparación y particiones;
el paquete TFLite exportado por el entrenamiento registra el bloque
`flujo_entrenamiento` que el procesamiento aplica sin reentrenar.

## Requisitos e instalación

- **Python 3.11 aislado** para entrenamiento y exportación del clasificador
  (TensorFlow 2.16.1, Keras 3.3.3, NumPy `<2`).
- El extra `clasificacion` incluye `scikit-learn>=1.4,<2` y `matplotlib>=3.8,<4`
  para gráficos e informes.
- Ejecuta desde `vision_pipeline/` con el entorno virtual activado:

```powershell
cd vision_pipeline
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[clasificacion,dev]"
```

Si solo vas a procesar (inferir) en un equipo sin TensorFlow de entrenamiento,
basta el entorno principal (`pip install -e ".[dev]"`), que no importa
scikit-learn ni matplotlib durante la inferencia. Si `informes.graficos` es
`true` y faltan scikit-learn o matplotlib, el flujo de entrenamiento falla con
un error accionable que indica instalar `.[clasificacion]`; también puedes
establecer `informes.graficos: false`.

## Archivos configurables

| Archivo | Qué controla |
|---|---|
| `vision_pipeline/config/flujo_entrenamiento.json` | Estrategia de muestreo, aumentación, entrenamiento, particiones, salidas e informes del flujo. |
| `vision_pipeline/config/dataset.json` | Filtros (`gaussian` → `saturation` → `grayscale` → `focus`), encuadre (`crop`), máscara (`mask`), MediaPipe (`landmarks`) y muestreo base (`sampling`). |
| `vision_pipeline/config/clasificacion.json` | Red neuronal, normalización (por defecto `hombros-v1`), umbrales base, regiones y modo del clasificador. |
| `vision_pipeline/config/flujo_procesamiento.json` | Directorio/formato de salida y ventana de stream (`stream.ventana_s`, por defecto `1.0`). |

La precedencia es: `clasificacion.json` y `dataset.json` como base →
`flujo_entrenamiento.json` sobrescribe semilla, entrenamiento, particiones y
variantes de muestreo → validación estricta de ambos flujos. Los archivos usan
`version: "1.0"` y rechazan campos desconocidos.

## Campos y valores permitidos de `flujo_entrenamiento.json`

### `dataset`

- `config`: ruta a `dataset.json`.
- `raiz`: raíz de videos etiquetados (no puede ser una salida).
- `salida`: directorio de salida del dataset preparado (ignorado por Git).
- `subconjuntos`: lista no vacía sin duplicados, con valores permitidos
  `lexical_level` y `fruits_subset`.

### `muestreo`

- `muestreo.estrategia`: `uniform`, `motion`, `quality` o `histogram`. Debe
  estar permitida en `dataset.json` (`sampling.strategies`).
- La cadena activa de filtros debe ser exactamente
  `gaussian` → `saturation` → `grayscale` → `focus`.

### `aumentacion`

- `tecnicas`: lista sin duplicados del catálogo geométrico disponible:
  - `espejado_horizontal`: intercambia lados izquierdo/derecho y conserva puntos
    ausentes; no admite parámetros.
  - `rotacion_ligera`: `angulo_max_grados` finito, `> 0` y `< 15` (por defecto `14.0`).
  - `traslacion`: `max_px_x` y `max_px_y` finitos, `> 0` y `<= 15` (por defecto `15.0`).
  - `escala`: `0.85 <= factor_min <= 1 <= factor_max <= 1.15` (por defecto `0.85`/`1.15`).
- `parametros`: objeto por técnica con solo los parámetros anteriores.
- `rotacion_perspectiva` y `rotacion_articulaciones` están pospuestas y se
  rechazan como técnicas desconocidas.
- Se generan `2^k − 1` copias por muestra para los subconjuntos no vacíos de
  técnicas en el orden configurado (incluida la combinación de todas). Las
  copias se crean solo sobre keypoints de **entrenamiento**; validación y prueba
  nunca se aumentan. Cada copia conserva `sample_id`, `subset`, `class_label`,
  `variante` y grupo de partición.

### `entrenamiento`

- `config_clasificacion`: ruta a `clasificacion.json`.
- `entrenamiento.epocas` y `entrenamiento.lote`: enteros positivos (no booleanos).
- `tasa_aprendizaje`: número finito `> 0`.
- `modo`: `puntos` o `regiones`.
- `version_modelo`: texto no vacío.

### `particiones`

- `minimo_videos`: entero `>= 2`. Las glosas con menos videos independientes se
  excluyen con motivo `soporte_insuficiente`.
- `semilla`: entero (reproducibilidad de particiones y aumentación).
- `regla`: `heredada` (fórmula de la especificación 006 para `N >= 3`) o
  `proporciones`.
- `proporciones`: obligatorio con `regla: "proporciones"`; claves exactas
  `entrenamiento`, `validacion`, `prueba`; suma `1` (tolerancia `1e-6`);
  `entrenamiento > 0` y `prueba > 0`.
- `variante_base`: `uniform`, `motion`, `quality` o `histogram`; variante usada
  para validación y prueba.
- Para `N = 2` se asigna `entrenamiento = 1`, `validacion = 0`, `prueba = 1` y
  se declara `validacion_ausente` con motivo
  `dos_videos_sin_validacion_independiente`; con proporciones cuya validación es
  `0` se declara `proporcion_validacion_cero`.

### `salida` e `informes`

- `salida.directorio`: raíz de trabajo del entrenamiento (por defecto
  `../out/entrenamiento/007`, ignorada por Git).
- `salida.paquete`: directorio del paquete TFLite exportado.
- `informes.directorio`: raíz de informes (por defecto `../ejecuciones-modelo`,
  ignorada por Git salvo `PLANTILLA_INFORME.md` y `.gitkeep`).
- `informes.graficos`: `true`/`false`. Con `true` exige scikit-learn y
  matplotlib disponibles.

Todas las salidas deben quedar fuera de la raíz de videos originales y dentro de
raíces ignoradas por Git (`out/`, `dataset_out*`, `ejecuciones-modelo/<id>/`,
`.venv*`) o de directorios temporales/base autorizados.

## Ejemplos

Estrategia de muestreo por movimiento y aumentación completa:

```json
"muestreo": { "estrategia": "motion" },
"aumentacion": {
  "tecnicas": ["espejado_horizontal", "rotacion_ligera", "traslacion", "escala"],
  "parametros": {
    "rotacion_ligera": { "angulo_max_grados": 12.0 },
    "traslacion": { "max_px_x": 12.0, "max_px_y": 12.0 },
    "escala": { "factor_min": 0.9, "factor_max": 1.1 }
  }
}
```

Particiones por proporciones y entrenamiento corto de refinamiento:

```json
"particiones": {
  "minimo_videos": 2,
  "semilla": 42,
  "regla": "proporciones",
  "proporciones": { "entrenamiento": 0.7, "validacion": 0.15, "prueba": 0.15 },
  "variante_base": "uniform"
},
"entrenamiento": {
  "config_clasificacion": "config/clasificacion.json",
  "epocas": 10,
  "lote": 8,
  "tasa_aprendizaje": 0.001,
  "modo": "puntos",
  "version_modelo": "glosas-refinamiento-2"
}
```

## Comandos

Validar la configuración antes de ejecutar y luego entrenar:

```powershell
cd vision_pipeline
python -m vision_pipeline flujo-entrenamiento --config config/flujo_entrenamiento.json --help
python -m vision_pipeline flujo-entrenamiento --config config/flujo_entrenamiento.json
```

El comando devuelve un resumen JSON en `stdout`, sale con código distinto de 0
ante errores de contrato o fallos persistentes (y no deja paquete/informe
parcial) y, si los datos son insuficientes, marca la ejecución como `bloqueada`
con `motivo` explícito.

Procesar un video grabado o un stream con el paquete entrenado:

```powershell
python -m vision_pipeline flujo-procesamiento --config config/flujo_procesamiento.json `
  --paquete ../out/entrenamiento/007/paquete --video RUTA_DEL_VIDEO [--inicio 0 --fin 5] `
  [--salida RUTA_JSON]

python -m vision_pipeline flujo-procesamiento --config config/flujo_procesamiento.json `
  --paquete ../out/entrenamiento/007/paquete --stream RUTA_O_INDICE_CAMARA --max-ventanas 5
```

El procesamiento usa exactamente la estrategia de muestreo, filtros,
`hash_preprocesamiento` y versión de normalización registrados en el paquete,
rechaza paquetes sin bloque `flujo_entrenamiento` o con versión desconocida y
devuelve `glosa`, `confianza`, `probabilidades` completas o estado
`indeterminado`/`invalido` con motivo. Los comandos heredados de la CLI del
clasificador (`auditar`, `particionar`, `entrenar`, `exportar`, `evaluar`,
`inferir`, `probar-video`, `multiplicadores`) siguen aceptando paquetes 1.0 sin
bloque de flujo.

## Informes y ubicación de salidas

Cada ejecución con modelo crea, bajo `ejecuciones-modelo/` (o el directorio
configurado en `informes.directorio`):

```text
ejecuciones-modelo/
├── PLANTILLA_INFORME.md
└── <AAAAMMDD-HHMMSS>-<version_modelo>-<hash8>/
    ├── informe.md
    ├── configuracion_efectiva.json
    ├── metricas_evaluacion.json
    ├── graficos/
    │   ├── matriz_confusion.png
    │   ├── metricas_por_clase.png
    │   ├── curvas_precision_recall.png
    │   ├── curvas_roc.png              # cuando aplica
    │   ├── historial_entrenamiento.png
    │   └── distribucion_confianza.png
    └── capturas/
        └── README.md
```

`informe.md` incluye resultado (`exitosa`, `bloqueada` o `fallida`),
configuración efectiva, dataset y particiones, aumentación, resultados de
entrenamiento, evaluación de prueba, gráficos referenciados con rutas relativas,
exclusiones y bloqueos operativos, capturas, limitaciones, trazabilidad y
observaciones de refinamiento.

Las métricas de exactitud, precisión, exhaustividad y F1 son **línea base para
refinamiento iterativo** y **no bloquean** (carácter no bloqueante) la
ejecución: `aceptable` y
`cumple_sc002` dependen de la completitud operativa y de la ausencia de
bloqueos, mientras `objetivo_sc002.cumple_metrica` registra de forma informativa
si la exactitud alcanza `0.80`. Una exactitud baja se documenta con
observaciones para ajustar filtros, muestreo, aumentación, epochs o particiones
en la siguiente iteración.

### Insertar capturas

1. Guarda tus capturas reales en `capturas/` con los nombres sugeridos en
   `capturas/README.md`.
2. En `informe.md`, reemplaza el marcador
   `<!-- Insertar captura: ... -->` por una imagen Markdown con ruta relativa,
   por ejemplo `![Comando ejecutado](capturas/01_ejecucion.png)`.
3. Conserva el texto alternativo y no elimines la sección de capturas.

## Privacidad

No versiones videos, frames, keypoints, pesos, paquetes `.tflite`, datasets ni
salidas de ejecución. Las carpetas de `ejecuciones-modelo/<id>/` están ignoradas
por Git (solo se versionan `PLANTILLA_INFORME.md` y `.gitkeep`). Las capturas
son evidencia local: no deben contener datos personales ni agregarse a Git. Usa
`test_videos/` (ignorado) para pruebas con videos externos.
