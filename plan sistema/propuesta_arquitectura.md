# Clases Clave
## Neurona LSTM Modificada con Convolucional y ReLu
- Clase que definira la neurona LSTM unica formulado con una ecuación definida
- Formado por:
    - La neurona se define por un identificador (ID_Neurona), sección de trabajo (area Trabajo) ademas de funciones basicas de la neurona tipo LSTM y valor configurable  
    - Sus entradas son:
        1. Matiz de Pixeles ordenados a partir de su posición de la sección divida a partir de la imagen para examinar su valor para el calculo 
        2. Matriz de valores de mediapipe pareados para el aumento en el calculo del valor en la matriz
        3. Valor cargado (Valor calculado dentro de la regresión en las capas LSTM sea 0 inicialmente o mayor a 0 en caso de ser necesario en la siguiente sección de calculo)
        4. Valor de filtro detección (punto dentro del array detectado por MEDIAPIPE de las secciones de manos y brazos para un mejor reconocimiento del pixel si esta dentro o no de los puntos utiles)
            - DECISION:
                - Trabajar solo con los puntos obtenidos de Mediapipe
                - Trabajar con img de persona y puntos de mediapipe (Marcelo) (Gabriel)
                - Trabajar con img de persona y lineas generadas a partir de reconocimiento con mediapipe 
        5. Valor precargado multiplicador, inicia en 0
    - Realiza el calculo interno a traves de entradas con inicializador en 0 ajustable
    - Para el calculo, usar un procesamiento convolucional para facilitar el procesamiento computacional
        - DECISION
            - Un solo procesado convolucional para el calculo
            - Entre 2 o 3 reducciones convolucionales para su calculo
            - Revisión a partir de una optimización de el minimo tamaño de la matriz de entrada para decidir la cantidad de reducciones convolucionales (Marcelo)
    - Sus salidas son
        1. Valor de importancia para la red recursiva (Valor resultado de calculo)
        2. Valor Cargado (Valor de importancia del análisis realizado)
        3. Multiplicador recalculado

## Glosario 
- Clase conformado solo por enums y un valor designado inicializado en 0 cambiado durante el calulo en la red neuronal para el modelo entrenado
- Imprime en un txt/md los valores para ser leido
- Temas principales:
    - Compras de comida, gasolina, farmacos
    - Direcciones
    - Pedir ayuda/objetos

## Red LSTM (Formado por Clase Neurona LSTM)
- Formado de varias neuronas LSTM y donde se definira como entraran los datos de los pixeles, se define
    - El procesamiento paralelo de un grupo de 2 o mas neuronas definidas para generar un modelo estable
    - El como ingresan los datos, que secciones de una imagen del filtro seran procesadas por que neurona
    - Sus entradas son:
        1. Matriz de pixeles(Cadena secuencial de pixeles obtenidos de una imagen y definidos a partir de la resoluciónde la imagen y su posición)
        2. Matriz pareada con los valores obtenidos en mediapipe, valores extras para el calulo
        3. Cantidad de frames a ingresar
    - Manejo de errores en un calculo sin detener el resto en procesamiento
        - DECISION
            - Descartar la neurona que fallo (Marcelo)
            - Relanzar el calculo de la neurona (Gabriel)
    - Para retener los multiplicadoras durante el procesamiento, sera una lista/matriz de punteros que guardara el multiplicador 
    - Generara una lista de redes neuronales los ids y 
    - Salida 
        - Valores de precisión y exactitud tras el reconocimiento
        - Matriz/Lista de los valores multiplicadores en el calculo con su id y seccion

### DECISION sobre Red LSTM

- La clase Red LSTM calculara solo una imagen/frame del video y para la lista de reconocimiento por neurona tomara la siguiente imagen/frame para el siguiente calculo en una sola linea  de procesamiento en la misma sección (Marcelo) 

-  La clase Red LSTM calculara solo una imagen/frame del video y para la lista de reconocimiento por neurona tomara la siguiente imagen/frame para el siguiente calculo en una sola linea  de procesamiento de toda la imagen en general (Gabriel)

## API
### Filtro
- Aplicara el filtro mediapipe y generara los valores de la matriz de pixeles que se generaran
- 
- DECISION
    - Usar filtro gaussiano para detección de la persona (Marcelo)
    - Usar otro filtros, ademas de gaussiano (Gabriel)
-  Entrada
    - Imagen a procesar con la persona
- Salida
    - Matriz por pixeles y posción de relevancia de mediapipe
    - Imagen Procesada con esqueleto formado o solo filtros
### Clase receptor imagenes
- Ordenara entre 15 a 20 fotogramas recibidas para enviarlo al filtro en su procesamiento
- DECISION
    - Definir la cantidad de tiempo para generar la detección en un tiempo determinado y juntarlos como una acción entre 1-5 segundos (Marcelo: 3-4s) (Gabriel)
### Clase Red Entrenada
- A partir de las salidas de valores de multiplicadores y neuronas totales, tomando de base la clase neuronas generara el tamaño necesario de neuronas, puede escalar, pero el maximo de frames son 15-20 por seña por lo que es escalable a la entrada y la cantidad del multiplicador
- Toma en cuanta los valores del glosario
- Salidas
    - Palabra/frase obtenida de la interpretacion

### Clase Interpretador a Oracion
- A partir de glosario de oraciones por interpretacion unificara entre 2 o 3 palabras/frases para la correcta interpretación de las señas para ser enviada

### Manejo de Errores
- Manejar errores durante el procesamiento, recibimiento de imagenes y 
### Salida
- Frase del tiempo procesado (sección de frames) como json con id y mensaje de exito a enviar a aplicación movil

## Celular
### Clase Conexión
- Conectara con el servidor
### Clase Envio
-  Envia la imagen como stream para recolección y procesamiento en tiempo real
- envia tanto el tiempo como timestamp para orden de llegada en una lista

### Clase recepción
- Obtiene la frase/oración para mostrar en pantalla

### Clase Video
- Obtiene el video para procesarlo en el servidor y lo secciona como frames para guardarlo en una lista para su envio

### Clase permisos
- Pide permisos de acceso a cama y audio en caso de opcion hablar en tiempo real 