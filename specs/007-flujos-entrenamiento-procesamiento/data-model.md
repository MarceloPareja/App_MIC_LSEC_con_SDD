# Data Model: Flujos separados de entrenamiento y procesamiento

**Feature**: `007-flujos-entrenamiento-procesamiento` | **Fecha**: 2026-12-26

Entidades y contratos de datos para los dos flujos. Los modelos existentes de las especificaciones 004–006 se mantienen compatibles; las extensiones se marcan como nuevas o ampliadas.

## 1. ConfiguracionFlujoEntrenamiento

Configuración versionada del flujo de entrenamiento (`vision_pipeline/config/flujo_entrenamiento.json`).

| Campo | Tipo | Reglas |
|---|---|---|
| `version` | str | `"1.0"`; versión del esquema de configuración del flujo |
| `dataset.config` | ruta | Ruta a `config/dataset.json`; debe ser válida y contener la cadena de filtros permitida |
| `dataset.raiz` | ruta | Raíz autorizada de videos originales; no se versiona |
| `dataset.salida` | ruta | Directorio de trabajo para `dataset_out` temporal; debe estar en raíces permitidas/ignoradas |
| `dataset.subconjuntos` | lista[str] | Subconjunto no vacío de `["lexical_level", "fruits_subset"]`; mapeo explícito: `lsec_lexical_level_1.0.0`/`lexical_level` → `lexical_level` y `LSecFruits_subset` → `fruits_subset` |
| `muestreo.estrategia` | enum | `uniform`, `motion`, `quality` o `histogram`; se aplica a cada video |
| `aumentacion.tecnicas` | lista[enum] | 0 o más técnicas únicas del catálogo; orden de aplicación declarado |
| `aumentacion.parametros` | objeto | Parámetros por técnica; se validan rangos de la sección 2 |
| `entrenamiento.config_clasificacion` | ruta | Ruta a `config/clasificacion.json` para red, normalización, orden de puntos y umbrales base |
| `entrenamiento.epocas` | entero | `> 0`; epochs configurables |
| `entrenamiento.lote` | entero | `> 0` |
| `entrenamiento.tasa_aprendizaje` | número | `> 0` y finito |
| `entrenamiento.modo` | enum | `puntos` o `regiones` |
| `entrenamiento.version_modelo` | str | No vacío; versión legible del modelo |
| `particiones.minimo_videos` | entero | `>= 2`; por defecto y mínimo permitido `2` |
| `particiones.semilla` | entero | Entero no booleano; semilla reproducible |
| `particiones.regla` | enum | `heredada` (equivalente a 006 adaptada a N=2) o `proporciones` |
| `particiones.proporciones` | objeto | Requerido con regla `proporciones`; claves `entrenamiento`, `validacion`, `prueba`, valores en `[0,1]`, suma `1` (tolerancia `1e-6`), `entrenamiento > 0`, `prueba > 0` |
| `particiones.variante_base` | str | Variante usada para validación/prueba; por defecto `uniform` |
| `salida.directorio` | ruta | Directorio de artefactos de la ejecución (modelo, manifiestos, configuración), ignorado por Git |
| `salida.paquete` | ruta | Directorio del paquete exportado; ignorado por Git |
| `informes.directorio` | ruta | Por defecto `../ejecuciones-modelo` desde `vision_pipeline/`, resuelto a la raíz del repo o ruta configurada |
| `informes.graficos` | bool | Por defecto `true`; si es `true` requiere scikit-learn y matplotlib |

**Validaciones previas a ejecutar**: todos los campos anteriores; rutas existentes o creables dentro de raíces autorizadas; estrategia incluida en `sampling.strategies` de `dataset.json`; filtros activos con orden `gaussian → saturation → grayscale → focus`; coherencia de `modo` y configuración de regiones; `parámetros` de aumentación dentro de límites. Cualquier fallo produce error accionable y no crea modelo ni informe parcial.

## 2. TecnicaAumentacion y MuestraAumentada

Técnicas geométricas aplicadas exclusivamente sobre secuencias de keypoints extraídas (no sobre imágenes ni sobre validación/prueba).

| Técnica | Parámetros | Límites/reglas | Efecto |
|---|---|---|---|
| `espejado_horizontal` | `{}` | Sin parámetros | `x' = 1 − x`; intercambia grupos/nombres izquierda/derecha (`left_hand_*` ↔ `right_hand_*`, hombros, codos, muñecas y caderas); conserva validez y visibilidad |
| `rotacion_ligera` | `angulo_max_grados` (por defecto 14.0) | `0 < valor < 15` | Rotación en el plano alrededor del centro de hombros; ángulo firmado muestreado en `[-máx, +máx]` |
| `traslacion` | `max_px_x`, `max_px_y` (por defecto 15.0) | `> 0` y `<= 15` | Desplazamiento firmado muestreado en `[-max_px, +max_px]`, convertido a coordenadas normalizadas usando `ancho`/`alto` del cuadro |
| `escala` | `factor_min`, `factor_max` (por defecto 0.85, 1.15) | `0 < factor_min <= 1 <= factor_max <= 1.15`; excursión máxima ±15 % | Escala uniforme alrededor del centro de hombros |

> **Fuera del catálogo inicial**: `rotacion_perspectiva` y `rotacion_articulaciones` quedan pospuestas para iteraciones posteriores y deben rechazarse como técnicas desconocidas en esta versión. Se retomarán cuando se defina su transformación geométrica exacta y articulaciones afectadas.

**Reglas de generación**:

- Para `k` técnicas configuradas se generan `2^k − 1` copias por muestra de entrenamiento: una por cada subconjunto no vacío de técnicas, aplicadas en el orden de `aumentacion.tecnicas`. Ejemplo con `[espejado_horizontal, rotacion_ligera]`: 3 copias (espejado, rotación, espejado+rotación).
- Cada copia es un `Secuencia` clonado con `secuencia_id` derivado de la muestra original y el subconjunto; conserva `sample_id`, `subset`, `class_label`, `variante` y grupo de partición original para trazabilidad.
- La sub-semilla se deriva determinísticamente de `(semilla, subconjunto, identidad de muestra, parámetros)`; repetir la ejecución produce las mismas transformaciones.
- Puntos ausentes (`ausente=True` o máscara cero) permanecen ausentes; no se introduce evidencia nueva. Puntos fuera de `[0,1]` tras la transformación se marcan `fuera_de_cuadro=True` o se recortan según la regla documentada del contrato, manteniendo coherencia con `Punto.es_valido`.
- Las copias no se escriben como archivos de frames/keypoints versionados; se mantienen en memoria/artefactos de ejecución ignorados y se resumen en el informe (técnicas, parámetros, cantidad de copias).

## 3. ParticionCongelada (ampliada)

Manifiesto de particiones (`particiones.json`) con esquema nuevo `clasificacion.particiones/1.1`; se acepta lectura de `1.0` para compatibilidad.

| Campo | Tipo | Reglas |
|---|---|---|
| `esquema` | str | `clasificacion.particiones/1.1` |
| `semilla` | entero | Coincide con configuración efectiva |
| `regla` | str | `heredada` o `proporciones` |
| `proporciones_aplicadas` | objeto opcional | Presente si la regla es `proporciones` |
| `minimo_videos` | entero | `>= 2`; se guarda el valor efectivo |
| `particiones` | objeto clase → `{entrenamiento, validacion, prueba}` | Listas de `grupo_id`; pueden estar vacías solo si la regla/caso lo permite expresamente |
| `grupos` | objeto gid → metadatos | Incluye `clase`, `particion`, `sample_ids`, `variantes`, `hashes`, `origenes`; las variantes aumentadas heredan el grupo original y no se registran como grupos nuevos |
| `conteos` | objeto clase → conteos | Incluye videos independientes y conteos por partición |
| `clases_excluidas` | lista | Glosas con `video_independiente < minimo_videos`; motivo `soporte_insuficiente` |
| `validacion_ausente` | lista opcional | Clases con 0 videos en validación, indicando `motivo: "dos_videos_sin_validacion_independiente"` u otro permitido |
| `congelado` | bool | `true` |
| `hash_asignaciones` | sha256 | Hash canónico de `particiones` |
| `limitaciones` | lista[str] | Incluye evaluación por video no garantiza intérpretes nuevos |

**Reglas de asignación**:

- Agrupar todas las variantes, duplicados por hash y copias aumentadas por video original antes de contar; un mismo grupo no puede aparecer en dos particiones ni dos grupos compartir hash/origen.
- `N = 1`: la glosa se excluye con motivo `soporte_insuficiente` (`minimo_requerido: 2`).
- `N = 2`: `entrenamiento=1`, `validacion=0`, `prueba=1`; se agrega la clase a `validacion_ausente` y el informe la declara.
- `N >= 3` con regla `heredada`: conservar la fórmula 006 (`prueba=1` si N=3; `redondeo(N/4)` con mitades hacia arriba si N>3; `desarrollo=N-prueba`; `validacion=máx(1, piso(desarrollo/5))`; `entrenamiento=resto`). Con `minimo_videos=2`, solo cambia la elegibilidad de N=2.
- Con regla `proporciones`: para `N >= 3`, reservar 1 grupo a entrenamiento y 1 a prueba; si `validacion > 0` reservar también 1 a validación; distribuir los `N - reservados` restantes por cuotas según proporciones normalizadas con resto mayor y desempate por `hash(grupo_id)`/semilla; si `validacion == 0`, queda vacía y se declara en `validacion_ausente`.
- `verificar_particiones` debe aceptar `validacion` vacía solo cuando `N=2` o la regla lo declare, y rechazar cualquier fuga o grupo no descrito.

## 4. ConfiguracionEfectivaEntrenamiento

Objeto guardado en `configuracion_efectiva.json` de la ejecución y en el bloque `flujo_entrenamiento` del paquete del modelo.

| Campo | Descripción |
|---|---|
| `esquema` | `"flujos.entrenamiento/1.0"` |
| `version_configuracion` | Versión de `flujo_entrenamiento.json` |
| `semilla` | Semilla de particiones, aumento y red |
| `muestreo` | Estrategia efectiva, `target_frames`, `cuadros_minimos`, `cuadros_maximos` |
| `filtros` | Lista ordenada de filtros activos con nombre y parámetros efectivos |
| `preprocesamiento` | Subconjunto de `dataset.json` usado por ambos flujos: `crop`, `mask`, `mirror`, `landmarks`, `sampling` y versiones de metadata/keypoints; incluye un hash canónico `hash_preprocesamiento` |
| `normalizacion` | `version_normalizacion`, `puntos_hombros`, `epsilon_escala`, `mascara_visibilidad_minima`, orden de puntos |
| `aumentacion` | Técnicas configuradas, parámetros validados, orden, `copias_por_muestra` (`2^k−1`) y política de solo entrenamiento |
| `entrenamiento` | `epocas`, `lote`, `tasa_aprendizaje`, `modo`, `version_modelo` |
| `particiones` | Regla, proporciones, mínimo de videos, semilla, `hash_asignaciones`, clases excluidas y validación ausente |
| `vocabulario` | Lista ordenada de glosas del modelo |
| `paquete` | `version_modelo`, `hash_paquete`, `sha256_modelo` cuando exista |

## 5. PaqueteModelo (ampliado)

Directorio del paquete TFLite con `metadata.json`, `modelo.tflite` y archivos auxiliares existentes. `metadata.json` conserva los campos del esquema `clasificacion.paquete/1.0` y agrega opcionalmente:

| Campo nuevo | Tipo | Reglas |
|---|---|---|
| `flujo_entrenamiento` | ConfiguracionEfectivaEntrenamiento | Obligatorio para el flujo de procesamiento; los comandos heredados `inferir`/`evaluar` aceptan paquetes sin él |
| `estrategia_muestreo` | str | Copia directa de `flujo_entrenamiento.muestreo.estrategia` para validación rápida y compatibilidad de lectura |
| `version_esquema_flujo` | str | `"flujos.entrenamiento/1.0"` |

El bloque completo participa en `calcular_hash_paquete`; modificar filtros, estrategia, aumentación, splits o normalización invalida el hash. El flujo de procesamiento rechaza paquetes sin `flujo_entrenamiento`, sin `estrategia_muestreo`, con `version_esquema_flujo` desconocida, o con `hash_preprocesamiento`/`normalizacion` incompatibles con la preparación solicitada.

## 6. ResultadoProcesamiento

Modelo de salida del flujo de procesamiento. No reemplaza `Resultado` de la especificación 006; se define en `flujos/` para conservar intactos los contratos anteriores.

| Campo | Tipo | Reglas |
|---|---|---|
| `solicitud_id` | str | Identificador de la solicitud o ejecución de procesamiento |
| `secuencia_id` | str | Identificador de la secuencia/ventana procesada |
| `origen` | objeto | `tipo`: `video` o `stream`; ruta/fuente, `inicio_s`, `fin_s` cuando aplique |
| `estado` | enum | `reconocido`, `indeterminado`, `invalido` |
| `glosa` | str o null | Solo no nula cuando `estado == "reconocido"`; pertenece al vocabulario |
| `confianza` | número o null | Probabilidad de la glosa predicha; puede existir en indeterminado por confianza baja |
| `probabilidades` | objeto glosa → número o null | Distribución completa del vocabulario cuando el modelo se ejecutó; suma aproximada 1; `null` si no se ejecutó (cobertura/entrada inválida) |
| `cobertura` | número o null | Cobertura global de la secuencia preparada |
| `cobertura_por_grupo` | objeto | Coberturas por grupo (`pose`, `face`, `manos`, `hombros`) |
| `motivo` | str o null | Obligatorio y no vacío cuando el estado no es `reconocido` |
| `version_modelo` | str | Versión del paquete cargado |
| `hash_paquete` | str | Hash verificado del paquete |
| `configuracion_procesamiento` | objeto | `estrategia_muestreo`, `hash_preprocesamiento`, `version_normalizacion`, `ventana_stream_s` si aplica |

**Estados y transiciones**: una entrada válida se prepara; si la cobertura es insuficiente, la confianza es menor al umbral o la evidencia no alcanza, pasa a `indeterminado` sin glosa confirmada (con probabilidades si el modelo se ejecutó). Si la entrada es ilegible/corrupta, el paquete es incompatible o falta la estrategia, el resultado es `invalido` o se rechaza la ejecución sin salida parcial. En stream, cada ventana completa origina un resultado independiente; una ventana incompleta produce `indeterminado` con motivo o se informa como no procesable, sin confirmar glosa.

## 7. VentanaStream

| Campo | Tipo | Reglas |
|---|---|---|
| `solicitud_id` | str | Identificador de la ejecución de stream |
| `indice_ventana` | entero | Consecutivo desde 0 |
| `inicio_s`, `fin_s` | números | Límites de la partición; duración objetivo 1.0 s configurable, fin > inicio |
| `cuadros_recibidos` | entero | Cuadros leídos en la ventana |
| `completa` | bool | `false` si el stream termina antes de completar la ventana o no hay frames suficientes |
| `resultado` | ResultadoProcesamiento | Resultado de la ventana o indeterminado con motivo |

La duración por defecto de la ventana es `1.0` segundo (`flujo_procesamiento.json`), configurable sin cambiar código; el flujo no realiza detección automática de inicio/fin de seña en esta iteración.

## 8. EjecucionModelo e InformeEntrenamiento

| Entidad | Campos principales |
|---|---|
| `EjecucionModelo` | `id_ejecucion` (`AAAAMMDD-HHMMSS-<version>-<hash8>`), `fecha_inicio`, `fecha_fin`, `configuracion_efectiva`, `rutas` (`directorio`, `informe_md`, `configuracion_json`, `metricas_json`, `graficos_dir`, `capturas_dir`), `resultado` (`exitosa`, `bloqueada`, `fallida`), `motivo` |
| `InformeEntrenamiento` | `secciones`: resumen, configuración efectiva, dataset y particiones, aumentación, entrenamiento, evaluación/métricas, gráficos, exclusiones y bloqueos, espacio para capturas; `graficos`: lista de rutas relativas; `marcadores_captura`: lista de títulos/descripciones; `metricas`: dict de evaluación |
| `MetadatosCaptura` | `nombre_sugerido`, `titulo`, `descripcion`, `ruta_destino` dentro de `capturas/`, `insertada` (bool); la plantilla incluye marcadores Markdown para las capturas aún no insertadas |

**Reglas del informe**:

- El informe MD se crea siempre que el entrenamiento llegue a una ejecución identificable, incluso si la evaluación queda bloqueada por revisión humana pendiente o por falta de prueba elegible; en ese caso muestra los bloqueos operativos.
- Los valores de exactitud, precisión, exhaustividad y F1 son métricas de referencia para refinamiento iterativo y **no bloquean** la ejecución ni el cumplimiento de requisitos; una exactitud baja se registra con sus gráficos y observaciones de mejora sin cambiar el resultado a `fallida`. `resultado` se reserva para completitud operativa (`exitosa`, `bloqueada` solo por causas operativas/de datos, `fallida` por error de contrato).
- `metricas_evaluacion.json` incluye la exactitud y métricas por clase como evidencia comparable entre iteraciones; `cumple_sc002`/indicadores de aceptación reflejan completitud y trazabilidad operativa, no un umbral mínimo de exactitud.
- `configuracion_efectiva.json` y `metricas_evaluacion.json` acompañan al informe; los gráficos se referencian con rutas relativas dentro de la carpeta de ejecución.
- `capturas/` se crea vacía con un `README.md` que explica qué capturas insertar; el informe contiene secciones con marcadores para que la persona usuaria pegue sus capturas.
- Los archivos generados bajo `ejecuciones-modelo/<id>/` quedan ignorados por Git; solo `ejecuciones-modelo/PLANTILLA_INFORME.md` se versiona.
