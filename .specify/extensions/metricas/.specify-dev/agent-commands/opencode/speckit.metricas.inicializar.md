---
description: Crear la carpeta metricas/ con la configuracion y el registro de sesiones
---


<!-- Extension: metricas -->
<!-- Config: .specify/extensions/metricas/ -->
# Inicializar metricas

Crea `metricas/` en la raiz del repositorio con `config.json`, `factores-cocomo.csv` y
`sesiones/historico.csv`, y agrega al `.gitignore` el estado de sesion y las salidas. No
sobrescribe archivos existentes.

## Entrada del usuario

```text
$ARGUMENTS
```

## Ejecucion

- **Windows**: `powershell -NoProfile -ExecutionPolicy Bypass -File .specify/extensions/metricas/scripts/powershell/inicializar.ps1 [-Proyecto <nombre>]`
- **Linux/macOS**: `pwsh -NoProfile -File .specify/extensions/metricas/scripts/powershell/inicializar.ps1 [-Proyecto <nombre>]`

## Despues de ejecutar

Ayude al usuario a completar `metricas/config.json`, inferiendo lo posible del README o del
documento de vision y preguntando lo demas:

- `descripcion`, `dominio` (p. ej. `salud`, `educacion`, `finanzas`), `tipo_aplicacion`
  (p. ej. `web`, `movil`, `api`, `web-xr`), `tamano_equipo`.
- `moneda` y `costo_hora_humano` (tarifa por hora de la persona; 0 si no se quiere calcular costo).
- `extensiones_codigo` y `rutas_excluidas` segun el stack del proyecto.

Después de ejecutar `inicializar.ps1`, ejecute `configurar-proyecto.ps1` como paso obligatorio. El script pregunta en secuencia por los cinco factores de escala, los 17 multiplicadores COCOMO II y los cuatro factores SDD, y registra `fecha_calificacion` como `DD-MM-AAAA`.\n\nRecuerde al usuario:

1. Los commits llevan el numero de funcionalidad como ambito: `feat(001): ...`, `fix(001): ...`.
2. Los commits que eliminan o reescriben codigo llevan el trailer `Causa: requisito|defecto|refactor`.
3. Configurar los cinco factores de escala del proyecto en la fila `000-proyecto` de
   `metricas/factores-cocomo.csv`. Haga las preguntas **una por una y en el orden de la tabla**:
   espere la respuesta antes de presentar la siguiente. En cada pregunta muestre el código, el
   nombre, una explicación breve y las opciones aceptadas. Acepte solo `VL`, `L`, `N`, `H`, `VH`
   o `XH` (también los valores en minúsculas, normalizados a mayúsculas); si la respuesta no es
   válida, vuelva a preguntar por el mismo factor. Guarde cada respuesta en su columna y confirme
   el resumen antes de continuar. Los valores numéricos son los de `.specify/extensions/metricas/datos/cocomo-ii-2000.json`,
   en el mismo orden `VL, L, N, H, VH, XH`:

   | Factor | Qué evalúa | Opciones y valor SF |
   |---|---|---|
   | `PREC` | Precedencia: experiencia previa de la organización con proyectos similares | `VL` 6.20, `L` 4.96, `N` 3.72, `H` 2.48, `VH` 1.24, `XH` 0.00 |
   | `FLEX` | Flexibilidad de desarrollo: grado de libertad para cumplir requisitos | `VL` 5.07, `L` 4.05, `N` 3.04, `H` 2.03, `VH` 1.01, `XH` 0.00 |
   | `RESL` | Resolución de riesgos y arquitectura antes de implementar | `VL` 7.07, `L` 5.65, `N` 4.24, `H` 2.83, `VH` 1.41, `XH` 0.00 |
   | `TEAM` | Cohesión y colaboración del equipo | `VL` 5.48, `L` 4.38, `N` 3.29, `H` 2.19, `VH` 1.10, `XH` 0.00 |
   | `PMAT` | Madurez del proceso de desarrollo | `VL` 7.80, `L` 6.24, `N` 4.68, `H` 3.12, `VH` 1.56, `XH` 0.00 |

   Pregunte de forma conversacional por cada factor usando su explicación y opciones; no solicite
   los cinco valores en una sola respuesta. Si el proyecto aún no tiene información suficiente,
   explique brevemente el criterio y permita que el usuario elija la calificación que mejor lo
   represente. Luego, al terminar cada `/speckit-plan`, califique los multiplicadores de esa
   funcionalidad.