# Contrato CLI: `mediapipe-tester` (`009-mediapipe-tester`)

## Comando principal

Ejecutado desde `vision_pipeline/`:

```powershell
python -m vision_pipeline mediapipe-tester (--video <ruta> | --camara [indice]) [opciones]
```

## Argumentos

| Argumento | Tipo | Obligatorio | Defecto | Descripción |
|-----------|------|-------------|---------|-------------|
| `--video` | `str` | Exclusivo con `--camara` | `None` | Ruta al archivo de video grabado a procesar. |
| `--camara` | `int` (opcional con `nargs="?"`, `const=0`) | Exclusivo con `--video` | `None` | Activa modo cámara en vivo usando el índice indicado (`0` si se omite el número). |
| `--config` | `str` | No | `config/dataset.json` | Ruta al archivo de configuración del dataset del que se lee la extracción de keypoints (y filtros en modo video). |
| `--esqueleto` | `str` | No | `config/skeleton/holistic_lsec.json` | Ruta al archivo JSON de definición de esqueleto Holistic. |
| `--salida` | `str` | No | `out/mediapipe_tester/<stem>_procesado.mp4` | Ruta de salida del video procesado (solo válida con `--video`). |
| `--max-fotogramas` | `int` | No | `None` | Límite máximo de fotogramas a procesar (útil para pruebas reproducibles). |

## Reglas de validación y códigos de salida

| Código | Condición |
|--------|-----------|
| `0` | Ejecución completada correctamente (o cierre limpio de cámara con `q`). |
| `2` | Error recuperable de entrada, entorno o configuración: archivo de video inexistente/ilegible, cámara no disponible, configuración inválida o `landmarks.enabled=false`, `--salida` igual a `--video`, `--salida` dentro de directorios de dataset, `--salida` indicada con `--camara`, esqueleto incompatible, o dependencias del perfil `preprocesamiento` (`mediapipe`/`cv2`) ausentes en el entorno activo. Mensaje claro en español por stderr/log indicando la acción correctiva (por ejemplo, activar `.venv-preprocesamiento` o instalar `pip install -e ".[preprocesamiento,dev]"`). |
| `130` | Interrupción manual (`KeyboardInterrupt` / `Ctrl+C`) con liberación ordenada de recursos. |

## Salida estándar (JSON + resumen legible)

Al concluir la ejecución, el comando imprime el resumen JSON de `ResultadoPruebaMediapipe` seguido de una línea resumen en español con ubicación del video (en modo video), fotogramas procesados, duración y FPS medios.

```json
{
  "modo": "video",
  "configuracion": "config/dataset.json",
  "esqueleto": "config/skeleton/holistic_lsec.json",
  "entrada": "../test_videos/muestra.mp4",
  "video_salida": "C:/.../vision_pipeline/out/mediapipe_tester/muestra_procesado.mp4",
  "filtros_aplicados": ["gaussian", "saturation", "grayscale", "focus"],
  "fotogramas_procesados": 120,
  "fotogramas_con_deteccion": 118,
  "fotogramas_sin_deteccion": 2,
  "duracion_s": 4.215,
  "fps_medio": 28.47,
  "latencia_p95_ms": 41.2,
  "interrumpido": false
}
```

## Cambios en la CLI existente (limpieza de submódulos aislados)

- Se **eliminan** los subcomandos heredados `run` y `benchmark`, que dependían de las configuraciones aisladas `config/app.json` y `config/app_holistic.json`.
- El subcomando `validate-config` toma `config/dataset.json` como valor por defecto (`--config config/dataset.json`) y valida la configuración del dataset y el esqueleto Holistic sin depender de `app.json`.
- Los subcomandos conectados al flujo principal (`build-dataset`, `inspect-dataset`, `flujo-entrenamiento`, `flujo-procesamiento`, `etapa`) conservan intacta su interfaz.
