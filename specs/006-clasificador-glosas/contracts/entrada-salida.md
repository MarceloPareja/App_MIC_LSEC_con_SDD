# Contrato de clasificación

## Entradas del pipeline

El importador consume index.csv y las rutas keypoints_path y metadata_path relativas a dataset_out. El documento de puntos 1.0 incluye sample_id, subset, class_label, variant y frames. Los metadatos 1.0 históricos y 1.1 actuales se validan mediante adaptadores separados. La versión 1.0 puede carecer de framing. Se rechazan versiones desconocidas e identidades inconsistentes. Resolver keypoints_path, metadata_path y las imágenes dentro de dataset_out. Resolver video.path relativo a dataset_out y permitirlo únicamente si su ruta resuelta está dentro de una raíz de videos originales configurada explícitamente, por ejemplo dataset. Resolver enlaces antes de comprobar contención. El manifiesto léxico se lee desde una raíz de manifiestos autorizada. Rechazar rutas fuera de esas raíces y registrar archivos ausentes.

Las entradas son keyframes extraídos y keypoints MediaPipe alineados por índice y tiempo. El modo base usa los keypoints; el modo de regiones usa además píxeles de los keyframes. No se aceptan videos ni imágenes con esqueletos dibujados. Los cuadros del pipeline en vivo se adaptan desde FrameRecord 1.0. Se requiere identidad de secuencia y una delimitación externa de una sola seña. Se usan las dimensiones de la imagen procesada, no las del video original. No se vuelve a aplicar el encuadre a puntos ya transformados. La entrada de pose sola carece de manos y cara y no satisface el contrato Holistic. Exigir configuración Holistic y adaptar landmarks de FrameRecord a groups de keypoints sin asumir orden de puntos. Una mano ausente se representa con máscara, sin exigir ambas manos.

## Preparación determinista

1. Validar índices únicos, tiempos crecientes, finitud, grupos y dimensiones. Aceptar variantes parciales estructuralmente válidas. Marcar puntos fuera del cuadro o ausentes con máscara cero. Una cobertura insuficiente produce estado indeterminado, que cuenta como error en una muestra elegible de prueba.
2. Seleccionar diez de los 10–15 cuadros en orden temporal mediante índice redondeado de i × (N−1) / 9, para i de 0 a 9. No duplicar cuadros para completar entradas insuficientes.
3. Convertir x a coordenada proporcional al ancho y la altura de la imagen procesada, y mantener y en unidades de altura. Centrar en el punto medio de hombros y dividir por distancia entre hombros en ese espacio. Un cuadro sin hombros válidos o con escala degenerada queda sin evidencia geométrica. El límite de cobertura se calibra con validación y se guarda en el paquete.
4. Mantener z en la convención relativa del grupo, escalada por la distancia de hombros y la relación ancho/alto. No interpretar profundidad de manos, cara y pose como una coordenada mundial común. Usar visibilidad y máscara explícita para puntos válidos. Los ausentes se codifican con cinco ceros.
5. Ordenar por nombres congelados en el paquete. Cada punto aporta x, y, z, visibilidad y máscara. El orden incluye 42 puntos de manos y seis de brazos, seguidos de 38 faciales y cuatro de torso. Los nombres faciales proceden de las listas face y mouth de holistic_lsec.json en su orden original. Los nombres de pose se fijan en el paquete.

## Tensor base

| Entrada | Tipo y forma de inferencia | Contenido |
|---|---|---|
| puntos | float32 [1, 10, 450] | Primeros 240 valores manos y brazos, siguientes 210 cara y torso |
| probabilidades | float32 [1, C] | Salida softmax en el orden del vocabulario, suma aproximada 1 |

C es la cantidad de clases del paquete. El entrenamiento admite lotes de tamaño variable. La versión base no requiere imágenes. El clasificador local debe comprobar forma, tipo, versión y hash al cargar el paquete.

## Modo de regiones

Un paquete distinto puede añadir regiones de mano izquierda, derecha y cara, recortadas de la imagen procesada con cajas derivadas de los puntos y relleno sin deformación. La entrada adicional regiones es float32 [1,10,3,32,32,1] en escala de grises [0,1] y mascara_regiones es float32 [1,10,3] con valores 0 o 1. Una región ausente se rellena con ceros. El paquete fija el margen de caja, la conversión de color y el preprocesamiento de imagen utilizado en entrenamiento e inferencia. Usar los keyframes del dataset o una copia anterior al renderizado del esqueleto. Rechazar imágenes identificadas como renderizadas o sin procedencia verificable para este modo. Si faltan imágenes alineadas se informa el error de modo. El codificador convolucional compartido añade las representaciones a la rama correspondiente. El paquete declara su modo. La firma puntos recibe puntos y devuelve probabilidades. La firma regiones recibe puntos, regiones y mascara_regiones y devuelve probabilidades. La inferencia local valida nombres, formas y tipos de todas las entradas y ejecuta la firma correspondiente.

## Resultado de servicio

Ejemplo ilustrativo de respuesta reconocida

~~~json
{
  "secuencia_id": "ejemplo-001",
  "estado": "reconocido",
  "glosa": "BADEA",
  "confianza": 0.92,
  "cobertura": 0.86,
  "motivo": null,
  "version_modelo": "glosas-1"
}
~~~

La confianza es la probabilidad máxima. Si cae por debajo del umbral o la evidencia es insuficiente, estado es indeterminado y glosa es null. Las entradas estructuralmente inválidas devuelven estado inválido y motivo sin invocar el modelo. Cobertura se calcula sobre puntos esperados válidos en los diez pasos y se informa también por grupo. La cobertura por grupo es la fracción de puntos esperados válidos en los diez pasos. La cobertura de hombros es la fracción de pasos con ambos hombros válidos. La de cara y manos es la fracción de puntos válidos sobre los esperados en los diez pasos, agrupando ambas manos. Los mínimos de cobertura y el umbral de confianza se ajustan solo con validación. Una mano ausente no invalida por sí sola la secuencia. La ausencia de ambas manos en todos los pasos produce un resultado indeterminado. Registrar los umbrales en el paquete y congelarlos antes de prueba.

## Integración local con MediaPipe

El adaptador Python recibe secuencias del pipeline MediaPipe según este contrato. Valida el paquete y las entradas antes de ejecutar TFLite. La salida devuelve la glosa o el estado indeterminado con su trazabilidad. No se conecta con la app ni con el backend en esta iteración.

## Procedencia de etiquetas

Para lexical_level unir el manifiesto por sample_id único y conservar label_raw, label_clean, label_source y video_path. Comparar label_clean con class_label del índice y verificar la identidad del video. Registrar ausencias, duplicados y discrepancias; excluir los casos sin resolver. Para fruits_subset conservar el nombre de carpeta como etiqueta original y registrar su limpieza y procedencia. No inferir glosas nuevas del nombre del archivo de salida.
