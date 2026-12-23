---
description: Calificar los multiplicadores COCOMO II de la funcionalidad tras el plan
---


<!-- Extension: metricas -->
<!-- Config: .specify/extensions/metricas/ -->
# Calificar multiplicadores COCOMO II

Después de `/speckit-plan`, identifique la funcionalidad activa con `SPECIFY_FEATURE` o la rama
actual. Lea `.specify/extensions/metricas/datos/cocomo-ii-2000.json` de la extensión. Recorra, en el orden del archivo, los 17
multiplicadores de `multiplicadores` y luego los cuatro de `multiplicadores_sdd`, omitiendo `_nota`.

## Valores personalizados

Pregunte al usuario **un multiplicador por turno**. Indique su código, qué evalúa y los niveles
permitidos con sus valores numéricos. Obtenga los niveles de `niveles` y omita las posiciones cuyo
valor sea `null`. Espere la respuesta antes de formular la siguiente pregunta. Si es inválida,
explique las opciones y repita la misma pregunta. No solicite una lista de respuestas ni derive
al usuario a editar el CSV manualmente. No ofrezca copiar otras filas.

Después de cada respuesta válida ejecute `.specify/extensions/metricas/scripts/powershell/multiplicadores.ps1` de la extensión
con `-Funcionalidad <spec> -Factor <codigo> -Nivel <nivel>`. En una instalación use la ruta
`.specify/extensions/metricas/scripts/powershell/multiplicadores.ps1`. En Windows invoque
`powershell -NoProfile -ExecutionPolicy Bypass -File` con esa ruta y los argumentos. En Linux/macOS
use `pwsh -NoProfile -File`. Si falla el guardado, informe del error y resuélvalo antes de seguir.
El script actualiza solo ese multiplicador y la fecha de la fila en `metricas/factores-cocomo.csv`.
Al terminar muestre un resumen de las calificaciones guardadas.