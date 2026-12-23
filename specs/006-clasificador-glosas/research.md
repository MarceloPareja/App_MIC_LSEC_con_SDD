# Investigación del clasificador

## Arquitectura recurrente

**Decisión**: Usar dos capas LSTM de 7 y 3 unidades ocultas respectivamente. La primera recibe manos y brazos, la segunda cara y torso. Ambas procesan los mismos diez pasos temporales. Se concatenan sus estados finales, se aplica una capa densa ReLU, dropout durante entrenamiento y una salida softmax sobre el vocabulario. Cada unidad tiene un identificador estable, sección y multiplicador entrenable inicializado en cero. Su salida se escala por 1 + multiplicador para conservar el flujo inicial de gradientes.

**Motivo**: La propuesta fija diez nodos y su distribución. El significado concreto de multiplicador se formaliza como escala entrenable por unidad. Registrar los valores aprendidos junto con la versión del modelo.

**Alternativas consideradas**: Diez redes independientes aumentarían la complejidad y contradicen la aclaración. La propuesta no especifica ecuaciones completas de la celda. Se utilizará LSTM de Keras con activación de estado ReLU y compuertas sigmoidales, con pruebas de conversión. La capa densa y el tamaño de su representación se fijarán en configuración y se seleccionarán con validación.

## Entradas y regiones

**Decisión**: Consumir los cuatro grupos de puntos del pipeline Holistic. Usar una lista congelada y versionada de nombres, con 42 puntos de manos y seis de pose para manos y brazos, y 38 puntos faciales y cuatro de pose para cara y torso. Los puntos faciales provienen de la unión de las listas face y mouth de holistic_lsec.json. Los cuatro puntos de pose de cara y torso son hombros y caderas. No depender del orden recibido.

**Motivo**: Reutiliza nombres del pipeline y evita que un cambio en el dibujo modifique el tensor. Los grupos de manos y brazos incluyen hombros, codos y muñecas. La lista congelada se entrega con el modelo y determina 450 valores por paso con cinco valores por punto.

**Alternativas consideradas**: Usar todos los puntos faciales aumenta el tamaño y dificulta mantener el contrato. Las regiones de píxeles son opcionales. En ese modo se exporta un modelo distinto con un codificador convolucional compartido para regiones izquierda, derecha y facial. Los puntos siguen siendo la entrada base.

## Compatibilidad del pipeline

**Decisión**: Leer index.csv, metadata.json y keypoints.json de dataset_out. El índice identifica variante y rutas relativas a la raíz de salida. Los documentos de puntos observados usan esquema 1.0. Los metadatos existentes incluyen 1.0 y el modelo actual declara 1.1 con encuadre. Crear adaptadores explícitos, validar identidad y dimensiones de salida y rechazar versiones desconocidas. Las entradas en vivo usan FrameRecord y se traducen al mismo formato interno.

**Motivo**: El índice contiene 1.218 videos y variantes uniform, motion, quality e histogram. Las salidas parciales son frecuentes y no implican rechazo automático. Los keyframes usados para regiones proceden de imágenes sin esqueletos dibujados, alineadas con sus keypoints. El pipeline en vivo puede renderizar su salida, por lo que se debe conservar una copia anterior al renderizado. Versionar el preprocesamiento fotométrico para evitar diferencias entre entrenamiento e inferencia. Se debe comprobar cobertura real. La geometría de los puntos corresponde a la imagen procesada; usar dimensiones de preprocess.output_size o del cuadro procesado. No aplicar otra vez el recorte. En metadatos 1.0 sin framing no se inventará una transformación.

**Alternativas consideradas**: Reprocesar todo el dataset perdería tiempo y evidencia previa. Si no puede comprobarse la alineación de imagen y puntos en una variante antigua, habilitar solo puntos si son verificables o regenerar esa variante para el modo de píxeles.

## Etiquetas y separación

**Decisión**: lexical_level usa label_clean del manifiesto y fruits_subset usa la carpeta. Conservar label_raw, label_clean, fuente original y carpeta. Revisar equivalencias entre subconjuntos con una persona competente en LSEC. Un slug coincidente propone una revisión y nunca fusiona automáticamente clases. Excluir discrepancias sin resolver.

**Motivo**: Las etiquetas del manifiesto proceden de nombres de archivo o carpeta. Una muestra por clase requiere revisión humana. Calcular o verificar SHA-256 del video original y agrupar sus variantes y copias. El manifiesto léxico no aporta signer_id utilizable. En esta iteración se separa por video y se declara que no se evalúa generalización entre intérpretes. Las muestras con persona ambigua requieren revisión del objetivo o exclusión documentada.

**Particiones**: Solo son elegibles glosas con al menos tres videos independientes después de deduplicar. Verificar la disponibilidad estructural de uniform antes de contar videos. Regenerar la variante faltante o excluir el video con motivo. Para tres videos reservar uno de prueba y dos de desarrollo. Para cuatro o más reservar aproximadamente un cuarto para prueba. Dentro de desarrollo reservar validación. La regla exacta y ejemplos están en [contrato de evaluación](./contracts/evaluacion.md). Congelar la prueba antes de ajustar modelo y umbrales. Las variantes adicionales se usan solo como aumentos de entrenamiento.

**Alternativas consideradas**: Separar por filas introduce fugas. Separar por intérprete queda fuera del prototipo. Informar soporte, exclusiones y cobertura, especialmente con tres videos por clase.

## Conversión y ejecución

**Decisión**: Convertir con TFLiteConverter a float32 y operadores integrados. Usar un grafo de diez pasos fijos, con LSTM desenrollada si facilita la conversión. Verificar el modelo con Interpreter, inspeccionar operadores y comparar probabilidades con Keras. Validar con el intérprete TFLite local. La conversión con ReLU no está garantizada por la fusión LSTM. Si falla, probar operaciones básicas equivalentes dentro del grafo y mantener las pruebas de paridad.

**Motivo**: El prototipo valida operadores con el intérprete local. La integración Kotlin queda fuera del alcance. No publicar un archivo que necesite Flex sin un cambio explícito de contrato. La cuantización es una optimización posterior que requiere nueva evaluación.

**Alternativas consideradas**: Select TF Ops puede requerir dependencias adicionales. La cuantización inicial dificulta aislar errores de paridad. La documentación de [TFLiteConverter](https://www.tensorflow.org/api_docs/python/tf/lite/TFLiteConverter) describe la conversión y la [compatibilidad de operadores](https://developers.google.com/edge/litert/conversion/tensorflow/ops_compatibility) establece sus límites. La [capa LSTM](https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM) define activaciones y entradas.

## Métricas

**Decisión**: Accuracy sobre todas las muestras conocidas elegibles, incluidas las indeterminadas en el denominador. Precision, recall y F1 por clase y promedios macro y ponderado, soporte y matriz de confusión con columna de indeterminados. Ajustar umbrales solo en validación. WER se reserva para la futura evaluación de oraciones.

**Motivo**: La cobertura visible evita inflar resultados al abstenerse. Informar por separado entradas inválidas, exclusiones y cobertura de clases, muestras y predicciones.

**Alternativas consideradas**: Exactitud sobre predicciones emitidas ocultaría errores. WER de glosas aisladas no mide reconocimiento de oraciones.

## Procedencia y agrupación

Resolver las rutas de salidas y originales con listas de raíces autorizadas separadas. Unir lexical_level al manifiesto por sample_id y contrastar las etiquetas. Agrupar por hash y origen documentado a través de ambos subconjuntos. Las recodificaciones sin procedencia común pueden escapar a la deduplicación y esa limitación se informa.
