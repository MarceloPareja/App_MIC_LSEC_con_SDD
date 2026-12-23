# Contrato de evaluación

## Selección y separación

Solo lexical_level y fruits_subset. Conservar label_raw, label_clean, origen del manifiesto y nombre de carpeta. Una persona competente en LSEC revisa una muestra por clase y registra desacuerdos. Las equivalencias entre subconjuntos requieren revisión explícita. Excluir conflictos no resueltos.

Calcular SHA-256 del video original desde la raíz autorizada y contrastarlo con el hash registrado cuando exista. Si falta el hash, calcularlo y registrar su procedencia. Si el original no está disponible o el hash discrepa, registrar y excluir el video hasta resolverlo. No sustituirlo por processed.mp4. Antes de contar videos, verificar que uniform exista y sea estructuralmente válido. Si falta o es inválido, regenerarlo antes de particionar o excluir el video con motivo registrado. Agrupar todas sus variantes y copias antes de contar videos. Aplicar la agrupación globalmente, incluso entre subconjuntos, por hash y por identidad de origen verificable. Si la procedencia documenta recodificaciones del mismo video, mantenerlas juntas aunque cambie el hash. Revisar conflictos de etiqueta dentro del grupo y excluir los no resueltos. Si falta procedencia común, declarar que el hash no detecta todas las recodificaciones. Una glosa necesita al menos tres videos independientes. signer_id no interviene en la partición. El informe declara que la evaluación por video no demuestra generalización a intérpretes nuevos.

Asignar grupos por clase con semilla fija. Para tres videos, reservar uno para prueba y dos para desarrollo. Para cuatro o más, reservar aproximadamente un cuarto para prueba y el resto para desarrollo. Dentro de desarrollo reservar al menos un video para validación y dejar al menos uno para entrenamiento. Usar la siguiente regla reproducible para el redondeo y registrar los conteos.

- Prueba recibe uno si N = 3. Para N ≥ 4 recibe el entero más cercano a N/4, con mitades hacia arriba.
- Desarrollo = N menos prueba. Validación recibe el máximo entre 1 y la parte entera de desarrollo/5. Entrenamiento recibe el resto.
- Ejemplos entrenamiento/validación/prueba: 3 videos → 1/1/1, 4 → 2/1/1, 8 → 5/1/2, 12 → 8/1/3.

Usar uniform como variante base por video para validación y prueba. Las demás variantes solo pueden usarse como aumentos del entrenamiento, dentro de su partición. Registrar clases excluidas, motivos y cobertura de vocabulario y muestras respecto del inventario original. Un conjunto vacío o sin independencia demostrable impide declarar la meta alcanzada.

| Videos independientes | Entrenamiento | Validación | Prueba |
|---:|---:|---:|---:|
| 3 | 1 | 1 | 1 |
| 4 | 2 | 1 | 1 |
| 8 | 5 | 1 | 2 |
| 12 | 8 | 1 | 3 |

## Métricas

- Accuracy es aciertos divididos por todas las muestras conocidas elegibles de prueba. Una predicción indeterminada cuenta como error.
- Precision, recall y F1 se calculan por clase y con promedios macro y ponderado. Definir cero para divisiones sin denominador y registrar soporte.
- La matriz de confusión incluye una columna para indeterminados. Informar cobertura de predicciones como reconocidas sobre muestras elegibles.
- Reportar entradas inválidas y motivos por separado antes de congelar la prueba. Una entrada elegible que resulte indeterminada durante inferencia permanece en el denominador.
- WER requiere secuencias de palabras de referencia y predicción y queda fuera de esta iteración de glosas individuales.

## Aceptación

Fijar vocabulario, modelo, umbrales y preparación con entrenamiento y validación. Ejecutar la prueba reservada sin ajustar el modelo. SC-002 exige accuracy ≥ 0,80 sobre las clases elegibles. Conservar además métricas por clase para interpretar el resultado. SC-004 exige al menos 95% de respuestas en menos de un segundo desde la disponibilidad del último keyframe con sus keypoints de MediaPipe hasta la emisión del resultado del clasificador. Usar reloj monotónico. Medir calentamiento por separado, p50/p95 y tasa del pipeline, preparación e inferencia. Registrar equipo y configuración.

El informe enlaza versión, hash del paquete, semilla, particiones, revisión y condiciones de ejecución. Si faltan evidencia de separación, revisión o prueba válida, marcar el resultado como no aceptable y describir el bloqueo.

Las particiones se asignan a grupos globales antes de generar aumentos. Verificar que ningún grupo cruce particiones y que cada clase evaluada conserve tres grupos independientes. Registrar agrupaciones, evidencia y limitaciones en el manifiesto congelado.
