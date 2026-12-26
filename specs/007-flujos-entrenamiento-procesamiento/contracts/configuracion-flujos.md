# Contrato de configuración de flujos

**Feature**: `007-flujos-entrenamiento-procesamiento`

## Archivos versionados

| Archivo | Propósito |
|---|---|
| `vision_pipeline/config/flujo_entrenamiento.json` | Configuración del flujo de entrenamiento: dataset, muestreo, aumentación, epochs, splits, salidas e informes |
| `vision_pipeline/config/flujo_procesamiento.json` | Configuración del flujo de procesamiento: salida por defecto, duración de ventana de stream y opciones de formato |
| `vision_pipeline/config/dataset.json` | Configuración existente de filtros, encuadre, máscara y MediaPipe |
| `vision_pipeline/config/clasificacion.json` | Configuración existente de red, normalización, orden de puntos, umbrales y modo |
| `CONFIG_ENTRENAMIENTO.md` | Guía operativa en la raíz con comandos y explicación de cada archivo/campo |

**Mapeo de subconjuntos**: el nombre de dataset `lsec_lexical_level_1.0.0` corresponde al valor de configuración `lexical_level`, y `LSecFruits_subset` corresponde a `fruits_subset`. Los valores de configuración son los únicos aceptados en `dataset.subconjuntos`.

## Esquema mínimo de `flujo_entrenamiento.json`

~~~json
{
  "version": "1.0",
  "dataset": {
    "config": "config/dataset.json",
    "raiz": "../dataset",
    "salida": "../out/entrenamiento/007/dataset",
    "subconjuntos": ["lexical_level", "fruits_subset"]
  },
  "muestreo": {"estrategia": "uniform"},
  "aumentacion": {
    "tecnicas": ["espejado_horizontal", "rotacion_ligera"],
    "parametros": {
      "rotacion_ligera": {"angulo_max_grados": 14.0}
    }
  },
  "entrenamiento": {
    "config_clasificacion": "config/clasificacion.json",
    "epocas": 20,
    "lote": 8,
    "tasa_aprendizaje": 0.001,
    "modo": "puntos",
    "version_modelo": "glosas-1"
  },
  "particiones": {
    "minimo_videos": 2,
    "semilla": 42,
    "regla": "proporciones",
    "proporciones": {"entrenamiento": 0.7, "validacion": 0.15, "prueba": 0.15},
    "variante_base": "uniform"
  },
  "salida": {
    "directorio": "../out/entrenamiento/007",
    "paquete": "../out/entrenamiento/007/paquete"
  },
  "informes": {
    "directorio": "../ejecuciones-modelo",
    "graficos": true
  }
}
~~~

## Reglas de validación y precedencia

1. Las rutas relativas de configuración se resuelven desde el directorio de ejecución acordado (`vision_pipeline/` para los ejemplos); las de salida deben quedar dentro de raíces permitidas y no versionadas.
2. `dataset.config` debe cargar con `load_dataset_config`; la cadena de filtros activa debe ser `gaussian → saturation → grayscale → focus`. Los valores de filtros, crop, máscara y landmarks provienen de `dataset.json`.
3. `muestreo.estrategia` debe pertenecer a `sampling.strategies` de `dataset.json` y se registra en la configuración efectiva y en el paquete.
4. La configuración efectiva se construye en este orden: base `clasificacion.json` → sobrescrituras de `entrenamiento`, `particiones` y `semilla` de `flujo_entrenamiento.json` → validación del esquema. Los campos `epocas`, `lote`, `tasa_aprendizaje`, `modo` y `version_modelo` del flujo tienen precedencia sobre `clasificacion.json`.
5. `aumentacion.tecnicas` admite `espejado_horizontal`, `rotacion_ligera`, `traslacion` y `escala`; cada técnica se valida contra los límites del contrato de entrenamiento y se aplica solo a muestras de entrenamiento. `rotacion_perspectiva` y `rotacion_articulaciones` quedan pospuestas y se rechazan en esta versión.
6. `particiones.minimo_videos` debe ser un entero `>= 2`; `regla` es `heredada` o `proporciones`. Con `proporciones`, las claves deben ser exactamente `entrenamiento`, `validacion`, `prueba`, con `entrenamiento > 0`, `prueba > 0`, `validacion >= 0` y suma 1 (tolerancia `1e-6`). Si se omite `regla`, el valor por defecto es `heredada`.
7. `entrenamiento.epocas` y `lote` deben ser enteros positivos no booleanos; `tasa_aprendizaje` finita y `> 0`.
8. `informes.graficos: true` exige scikit-learn y matplotlib instalados; si faltan, el error indica instalar el extra `clasificacion` y no se genera una ejecución parcial.
9. Cualquier valor inválido debe producir un mensaje accionable antes de crear `dataset_out`, modelo, paquete o informe.

## Esquema de `flujo_procesamiento.json`

~~~json
{
  "version": "1.0",
  "salida": {
    "directorio": "../out/procesamiento",
    "formato": "json"
  },
  "stream": {
    "ventana_s": 1.0,
    "emitir_por_ventana": true
  }
}
~~~

- `stream.ventana_s` debe ser finito y `> 0`; por defecto `1.0` s.
- La estrategia de muestreo, filtros, normalización y orden de puntos **no** se configuran aquí: se toman del bloque `flujo_entrenamiento` del paquete cargado. Si el usuario intenta sobrescribirlos por CLI, el flujo debe rechazar la opción o informar que el paquete manda.

## Comandos

Desde `vision_pipeline/`:

```powershell
# Flujo de entrenamiento (configuración completa en CONFIG_ENTRENAMIENTO.md)
python -m vision_pipeline flujo-entrenamiento `
  --config config/flujo_entrenamiento.json

# Flujo de procesamiento con video grabado
python -m vision_pipeline flujo-procesamiento `
  --config config/flujo_procesamiento.json `
  --paquete ..\out\entrenamiento\007\paquete `
  --video ..\test_videos\ejemplo.mp4

# Flujo de procesamiento con stream en vivo (url, archivo o índice de cámara)
python -m vision_pipeline flujo-procesamiento `
  --config config/flujo_procesamiento.json `
  --paquete ..\out\entrenamiento\007\paquete `
  --stream rtsp://equipo/camara --max-ventanas 5
```

- Ambos comandos exponen `--help`, `--salida`/`--directorio` cuando corresponda y salida JSON estructurada por salida estándar o archivo.
- Los comandos existentes `python -m vision_pipeline.clasificacion.cli {auditar,particionar,entrenar,exportar,evaluar,inferir,probar-video,multiplicadores}` se conservan sin cambios incompatibles.
