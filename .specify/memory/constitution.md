<!-- SYNC IMPACT REPORT
Version change: 1.0.0 → 1.1.0
Modified principles: principios previos I, II, IV y V (títulos originales no disponibles) → I. Arquitectura cliente-servidor y MVC; II. Código y documentación en español; III. Pruebas antes de implementación; IV. Calidad, regresión y rendimiento; V. Diseño trazable con UML.
Added sections: Restricciones del sistema; Flujo de desarrollo y calidad.
Removed sections: Ninguna.
Follow-up TODOs: Ninguno. La fecha original de ratificación se recuperó de 001-app-movil-lsec/plan.md.
-->
# LSECInterpret Constitution

## Core Principles

### I. Arquitectura cliente-servidor y MVC
LSECInterpret MUST mantener una arquitectura cliente-servidor: la aplicación móvil captura el video y se comunica con el backend en la nube mediante contratos documentados. El cliente móvil MUST organizar la interfaz, la lógica de interacción y el acceso a datos conforme a MVC. El backend MUST separar la recepción de datos, el pipeline de procesamiento, la inferencia y la respuesta. Esta separación permite evolucionar y verificar cada componente mediante límites claros.

### II. Código y documentación en español
El código nuevo MUST usar español en nombres de variables, funciones, clases, módulos y comentarios escritos por el equipo. Toda funcionalidad, API, decisión técnica y configuración relevante MUST contar con documentación en español suficiente para instalarla, operarla y mantenerla. Se permiten términos impuestos por lenguajes, frameworks, bibliotecas y protocolos cuando sean necesarios para interoperar con ellos.

### III. Pruebas antes de implementación
Antes de implementar cada funcionalidad, el equipo MUST definir sus pruebas y criterios de aceptación. Las pruebas MUST cubrir el comportamiento funcional y dar énfasis explícito a usabilidad y rendimiento. La implementación MUST demostrar que satisface los criterios establecidos antes de considerarse terminada. Este orden hace visibles los resultados esperados antes de comprometer el diseño en código.

### IV. Calidad, regresión y rendimiento
Cada funcionalidad agregada MUST tener pruebas de regresión que comprueben que los flujos existentes siguen funcionando. El código MUST compilar antes de integrar o dar por terminada una funcionalidad; si no compila, el equipo MUST corregir el error y repetir las pruebas de regresión antes de continuar. Las mediciones de rendimiento MUST incluir latencia y tasa de procesamiento del pipeline y de la inferencia, con condiciones de evaluación documentadas. La aplicación MUST comunicar los errores recuperables de forma comprensible para las personas usuarias.

### V. Diseño trazable con UML
El diseño del sistema MUST incluir diagramas UML vigentes que describan, como mínimo, componentes y despliegue, además de los flujos o interacciones relevantes para cada funcionalidad. Las especificaciones, diagramas, pruebas y cambios de código MUST poder relacionarse entre sí mediante referencias verificables. Las decisiones arquitectónicas importantes MUST quedar documentadas con su motivo.

## Restricciones del sistema

El flujo de interpretación MUST documentar y preservar las etapas de captura de video, preprocesamiento con MediaPipe, preparación de datos, inferencia mediante red neuronal recurrente y respuesta al cliente. El módulo de glosario MUST acumular palabras o conceptos interpretados y aplicar las reglas documentadas de conexión con la sintaxis del español. Los contratos entre aplicación y backend MUST definir formatos, errores y límites relevantes para el rendimiento.

El procesamiento de video y los datos derivados MUST manejarse con controles que protejan la privacidad. Credenciales, videos identificables y datos personales MUST quedar fuera del control de versiones, salvo que exista una base autorizada y documentada para su inclusión. Las pruebas y demostraciones MUST preferir datos sintéticos o muestras autorizadas.

## Flujo de desarrollo y calidad

Cada cambio MUST corresponder a una unidad lógica revisable y trazable a su especificación, pruebas y documentación. Los mensajes de commit MUST usar el formato `tipo(alcance): descripción` en imperativo y un tipo coherente con el cambio, por ejemplo `feat`, `fix`, `docs`, `refactor` o `test`. Los commits MUST excluir secretos, credenciales y datos personales.

Antes de integrar un cambio, una revisión MUST comprobar el cumplimiento de esta constitución, la compilación y las pruebas definidas para la funcionalidad, incluidas las de regresión. Toda desviación MUST quedar justificada y aprobada en la revisión correspondiente. Los criterios de usabilidad y rendimiento, los dispositivos o entornos de evaluación y los resultados obtenidos MUST quedar registrados para que puedan repetirse.

## Governance

Esta constitución prevalece sobre prácticas de desarrollo que entren en conflicto con sus principios. Cualquier integrante del proyecto puede proponer una enmienda mediante un cambio documentado que incluya motivo, impacto, principios afectados y, cuando corresponda, plan de migración. La enmienda requiere revisión y aprobación de las personas responsables del proyecto antes de integrarse.

La versión seguirá SemVer: MAJOR para cambios incompatibles en principios o reglas; MINOR para nuevos principios o ampliaciones materiales; PATCH para aclaraciones y correcciones sin cambio de obligaciones. Cada modificación aprobada MUST actualizar la versión, la fecha de última enmienda y este documento. El bloque temporal Sync Impact Report MUST retirarse antes de confirmar la constitución en un commit.

Las revisiones de especificaciones, planes, cambios de código y documentación MUST comprobar el cumplimiento de esta constitución. La revisión MUST registrar incumplimientos y su resolución o justificación. Las pruebas MUST definirse antes de la implementación y su evidencia de ejecución MUST acompañar el cambio revisado.

**Version**: 1.1.0 | **Ratified**: 2026-10-20 | **Last Amended**: 2026-12-14
