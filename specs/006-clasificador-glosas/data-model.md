# Modelo de datos

## Muestra de origen

| Campo | Regla |
|---|---|
| sample_id, subset | Identidad del pipeline y origen lexical_level o fruits_subset |
| class_label, label_source, label_raw, label_clean | Glosa original, limpia, carpeta y procedencia del manifiesto o carpeta; equivalencias revisadas |
| video.path, video.sha256 | Video original dentro de una raíz autorizada de originales y hash calculado o verificado antes de contar muestras independientes |
| origen_id, evidencia_origen | Identidad de origen verificable y evidencia para agrupar copias o recodificaciones, cuando estén disponibles |
| raiz_salidas, raiz_originales, raiz_manifiestos | Raíces autorizadas configuradas por separado. Las rutas se resuelven y validan dentro de su raíz correspondiente |
| signer_id | Dato opcional conservado si existe; no determina las particiones de esta iteración |
| provenance | Fuente y revisión de la identidad y de la etiqueta |
| variant | uniform, motion, quality o histogram |
| metadata_version, keypoints_version | Versiones validadas al importar |
| estado | pendiente, elegible o excluida con motivo |

Una muestra de origen puede tener varias variantes. Las variantes conservan la identidad del video y nunca se cuentan como observaciones independientes. La identidad del intérprete procede de evidencia autorizada y no se deduce de la apariencia. Las salidas se resuelven respecto de dataset_out. Los originales se validan dentro de la raíz de originales autorizada y el manifiesto dentro de su raíz configurada. Resolver enlaces antes de comprobar contención.

## Secuencia

Contiene entre 10 y 15 cuadros ordenados con índice, tiempo, dimensiones procesadas, grupos pose, face, left_hand y right_hand, e imagen opcional. Cada punto tiene nombre, coordenadas, visibilidad y marca de ausencia. El tensor preparado contiene diez pasos. Una secuencia puede ser válida, inválida o insuficiente para inferencia. Se conserva su identificador de origen.

## Vocabulario

Lista ordenada de glosas únicas con índice de clase estable dentro de una versión. La etiqueta original y sus alias revisados se conservan. Dos etiquetas con el mismo slug requieren revisión explícita. Registrar el mapa de equivalencias aprobado y su procedencia en la configuración versionada; excluir las colisiones sin resolver. El vocabulario de salida solo incluye clases entrenables de la partición aprobada. Los índices de prueba no determinan etiquetas nuevas.

## Partición

Asignación reproducible de videos originales a entrenamiento, validación y prueba. Cada grupo global reúne variantes, duplicados por hash y recodificaciones con identidad de origen verificable. Registrar la evidencia y las limitaciones cuando falte procedencia común. Las glosas evaluables tienen al menos tres videos independientes. La identidad del intérprete no interviene en la separación y el informe declara esta limitación.

Con semilla fija, reservar un video de prueba si N = 3. Para N ≥ 4 reservar el entero más cercano a N/4 con mitades hacia arriba. De los videos restantes, reservar para validación el máximo entre 1 y la parte entera de desarrollo/5. El resto corresponde a entrenamiento. Registrar semilla, conteos, exclusiones y asignaciones en un manifiesto congelado antes de entrenar.

## Modelo y paquete de publicación

El modelo entrenado conserva pesos, configuración y multiplicadores por unidad. El paquete incluye modelo .tflite, vocabulario, orden de puntos, normalización, umbrales, modo de entrada, versiones de esquema y herramientas, hash del modelo e informe de evaluación. Un cambio en el orden de clases o puntos requiere un paquete nuevo. El paquete se valida como conjunto antes de cargarlo.

## Resultado

Identificador de secuencia, estado, glosa opcional, confianza opcional, cobertura, motivo opcional y versión del modelo. Los estados son reconocido, indeterminado e inválido. Solo reconocido incluye glosa confirmada. Un resultado indeterminado conserva su motivo y participa como error en la exactitud.

## Informe

Contiene versión del modelo y partición, soporte por clase, exactitud, precisión, exhaustividad, F1, matriz de confusión, cobertura de clases y muestras, abstenciones, exclusiones y revisión humana. Incluye condiciones de medición, latencia y tasa de procesamiento. No contiene imágenes ni identificadores personales directos.
