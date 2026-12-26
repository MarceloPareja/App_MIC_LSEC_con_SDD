# Contrato del flujo de procesamiento

**Feature**: `007-flujos-entrenamiento-procesamiento`

## Entradas

| Modo | Opción CLI | Descripción |
|---|---|---|
| Video grabado | `--video RUTA` | Archivo de video externo, no perteneciente al dataset; opcional `--inicio` y `--fin` en segundos para delimitar una única seña |
| Stream en vivo | `--stream FUENTE` | Archivo, URL (por ejemplo RTSP/HTTP) o dispositivo/índice de cámara; `--max-ventanas` opcional para pruebas |
| Paquete | `--paquete DIRECTORIO` | Paquete TFLite entrenado con bloque `flujo_entrenamiento` |
| Configuración | `--config config/flujo_procesamiento.json` | Salida, formato y duración de ventana de stream; no sobrescribe la estrategia del paquete |
| Salida | `--salida RUTA` | Archivo JSON/JSONL o directorio de salida; si falta, usa la configuración |

El flujo se ejecuta en el backend Python local, fuera de la app móvil. No entrena, no modifica `dataset/` ni `dataset_out/` y no versiona datos.

## Validación del paquete y compatibilidad

Antes de procesar cualquier entrada el flujo debe:

1. Validar el paquete con `validar_paquete` (esquema, hash, firmas, vocabulario, modelo, umbrales).
2. Exigir `flujo_entrenamiento` y `estrategia_muestreo` en `metadata.json`; si faltan o la versión de esquema es desconocida, rechazar con error accionable y sin predicción parcial.
3. Usar exactamente la estrategia de muestreo, filtros activos, configuración de MediaPipe/encuadre/máscara, orden de puntos y versión de normalización registrados en el paquete. Si el entorno no puede reproducir esa configuración (por ejemplo filtro desconocido o versión incompatible), rechazar con motivo explícito.
4. Aplicar los filtros de aclarado/mejora antes de MediaPipe y compartir la misma imagen filtrada para keypoints/frames, coherente con el entrenamiento.
5. Cargar el modelo ya entrenado sin reentrenarlo ni recalibrar umbrales.

## Preparación y muestreo

- **Video grabado**: tomar el segmento delimitado (o el video completo), aplicar la preparación versionada del paquete y extraer 10–15 frames clave con la estrategia registrada en entrenamiento. Luego normalizar con la versión del paquete y clasificar.
- **Stream en vivo**: leer el stream con OpenCV y agrupar cuadros en ventanas consecutivas de duración `stream.ventana_s` (por defecto `1.0` s). Cada ventana completa se procesa con la misma preparación y estrategia del paquete como una secuencia independiente. La detección automática de inicio/fin de seña no forma parte de esta iteración.
- **Ventana incompleta o stream interrumpido**: no confirmar glosa; emitir estado `indeterminado`/no procesable con motivo comprensible. No producir resultado parcial sin estado/motivo.
- **Video con menos de 10 frames válidos** o detección insuficiente: reportar motivo; si hubo ejecución del modelo con cobertura insuficiente, `indeterminado` con cobertura y motivo.

## Salida JSON

Resultado de video grabado (un objeto) y de stream (un objeto JSON por ventana en JSONL, o resumen con lista si se solicita):

~~~json
{
  "solicitud_id": "proc_20261226T153000Z_a1b2c3d4",
  "secuencia_id": "video:ejemplo",
  "origen": {
    "tipo": "video",
    "fuente": "test_videos/ejemplo.mp4",
    "inicio_s": null,
    "fin_s": null
  },
  "estado": "reconocido",
  "glosa": "BADEA",
  "confianza": 0.92,
  "probabilidades": {
    "BADEA": 0.92,
    "CASA": 0.03,
    "GRACIAS": 0.02
  },
  "cobertura": 0.86,
  "cobertura_por_grupo": {"pose": 0.9, "face": 0.8, "manos": 0.85, "hombros": 1.0},
  "motivo": null,
  "version_modelo": "glosas-1",
  "hash_paquete": "…",
  "configuracion_procesamiento": {
    "estrategia_muestreo": "uniform",
    "hash_preprocesamiento": "…",
    "version_normalizacion": "1.0",
    "ventana_stream_s": null
  }
}
~~~

- `probabilidades` contiene **todas** las glosas del vocabulario del modelo cuando el modelo se ejecutó, aunque el estado sea `indeterminado` por confianza baja; si el modelo no se ejecutó (cobertura insuficiente o entrada inválida), el campo es `null` o se omite de forma explícita y debe documentarse.
- Si `estado == "indeterminado"`, `glosa` es `null` y `motivo` es no vacío (`confianza_baja`, `cobertura_insuficiente`, `sin_frames_suficientes`, `ventana_incompleta`, glosa fuera del vocabulario, etc.).
- `confianza` es la probabilidad de la glosa predicha; puede estar presente en `indeterminado` por confianza baja y ser `null` si no se ejecutó el modelo.
- Cada resultado incluye identificador de solicitud/secuencia, origen, versión e hash del modelo y configuración de procesamiento aplicada.
- En stream, cada línea incluye además `indice_ventana`, `inicio_s`, `fin_s`, `completa`; una ventana incompleta debe quedar indeterminada con motivo.

## Errores y códigos de salida

| Caso | Comportamiento |
|---|---|
| Paquete ausente, corrupto, sin bloque de flujo, estrategia faltante o incompatible | Error recuperable con motivo claro por `stderr`, sin salida parcial; código distinto de 0 |
| Video/archivo corrupto o ilegible | Error comprensible, sin predicción parcial; código distinto de 0 |
| Stream no disponible o cerrado antes de completar | Se reportan ventanas completas si las hay; las incompletas como indeterminadas con motivo; no se inventa glosa |
| Entrada estructuralmente inválida (datos faltantes/no finitos) | Estado `invalido` con motivo si se puede emitir resultado; sin invocar el modelo |
| Configuración de salida en raíz no permitida | Error antes de escribir; no se escriben artefactos fuera de raíces autorizadas |

- Los archivos temporales de ventanas, frames y keypoints se escriben solo en el directorio de trabajo de salida configurado (ignorado por Git) y pueden limpiarse al terminar.
- El flujo no importa scikit-learn ni matplotlib en la ruta de inferencia para no afectar SC-007.
