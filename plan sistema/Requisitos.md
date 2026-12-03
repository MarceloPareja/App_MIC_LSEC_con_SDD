# Definición de Requisitos del sistema Interpretador de LSEC

## Requisitos Funcionales

### RQF 1 - Extracción de frames y procesamiento de imagenes

|  |  |
| ---| --- |
| Codigo | RQF1 |
| Nombre | Extracción de frames y procesamiento de imagenes |
| Descripción | Un filtro que procese entre 10-15 frames de video para la detección de LSEC, reconocera el esqueleto de la persona en el frame, generara un mapa de puntos con posición de articulaciones, aplicara un tamaño unico y estandar, efectos a la imagen para mejorar el procesamiento en escalas blanco y negro, con filtros de enfoque en la persona y manos|
| Autor | Gabriel López  <br> Marcelo Pareja||
|Estado | En proceso|
|Fecha Creación| 11-11-2026 |
| Fecha de Modificación | 02-12-2026 |
| Precondiciones | 1. Se necesita un video de una seña a precesar |
| Postcondiciones | El video con efectos aplicados, un json con los puntos de articulación por frame |

|  Flujo Básico |
|---|
| 1. Se recibe un video de LSEC | 
| 2. Se aplica la redimención de de pixeles, el filtro de blanco y negro, saturación y filtro gaussiano |
| 3. Se dividen en frames el video|
| 4. Se procesa con mediapipe para la obtención de puntos del esqueleto|
| 5. Se enpaqueta en un JSON para su envio|

| Flujo Alterno |
|---|
| 4.1 En caso de problemas con mediapipe, se reintentara 3 veces hasta que se cancele el procesamiento final|

### RQF 2 - Red Neuronal de Interpretación de Lengua de Señas
|  |  |
| ---| --- |
| Codigo | RQF2 |
| Nombre | Interpretador de LSEC |
| Descripción | Un modelo de red Neuronal de reconocimiento de patrones en LSEC en conjunto de una arquitectura LSTM y Convolucional para el procesamiento de frames de videos con señas para su interpretación en tiempo real |
| Autor/es | Gabriel López <br> Marcelo Pareja|
|Estado | En proceso|
|Fecha Creación| 11-11-2026 |
| Fecha de Modificación | 02-12-2026 |
| Precondiciones | 1. Se necesita un video aplicado filtros y preprocesado <br> 2. Se necesita el glosario de palabras/frases a interpretar para su calculo ya diseñado <br> 3. Modelo preentrenado para su funcionamiento|
| Postcondiciones | Palabra frase interpretada con un porcentaje de exactitud del reconocimiento y tiempo de salida|

|  Flujo Básico |
|---|
| 1. Se recibe el paquete de frames de video | 
| 2. Se calcula uno a uno los frames en la sección LSTM hasta culminar con los frames de la seña |
| 3. Con la capa convolucional se da valores entre 1 y 0 para su clasificación a la intepretación correcta|
| 4. Con un softmax se recompone los valores fuera de rango en la capa convolucional para la clasificación en el ultimo proceso|
| 5. Se clasifica los valores para la interpretación final segun el glosario|
| 6. Se muestra en formato JSON de la traducción y el porcentaje de precisión|

| Flujo Alterno |
|---|
|1.1. No llego un paquete de frames para procesar, mandar un mensaje de error |
| 1.2. El formato esperado es incorrecto y devuelve un error |
|2.1. No llego todos los frames correctamente, se elimina la neurona y se reinicia con otra con un nuevo flujo|
| 2.2 El procesamiento tuvo un fallo interno, se elimina la neurona y se rehace nuevamente|


### RQF 3 - Interpretación de palabras a oraciones


|  |  |
| ---| --- |
| Codigo | RQF3 |
| Nombre | Interpretación de palabras a oraciones |
| Descripción | Con las palabras ya interpretadas y organizadas por tiempo, se interpretara la oración para mostrarlo al usuario con sintaxis y coherencia|
| Autor | Gabriel López  <br> Marcelo Pareja|
|Estado | En proceso|
|Fecha Creación| 11-11-2026 |
| Fecha de Modificación | 02-12-2026 |
| Precondiciones | 1. Se necesita los valores ya interpretados |
| Postcondiciones | Un JSON con la oración completa ya interpretada de una seña o conjunto de ellas|

|  Flujo Básico |
|---|
| 1. Se recibe un paquete de frames con orden de tiempo| 
| 2. Se juntan las frases y palabras a traves del glosario y generar la oración completa|
| 3. Se envia la oración formada en formato JSON|

| Flujo Alterno |
|---|
| 2.1. Durante el procesamiento, ante el error reintentar con la misma carga de palabras|
| 2.2. Durante el procesamiento, ante la carga de nuevas palabras que cambien el contexto de la oración, se reiniciara, tendra un limite de 4 palabras/frases para la compisición|
