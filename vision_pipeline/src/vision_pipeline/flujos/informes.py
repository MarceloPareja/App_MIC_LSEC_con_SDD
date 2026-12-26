"""Generación de ejecuciones de informe Markdown y artefactos asociados."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .comun import hash_canonico

SECCIONES_OBLIGATORIAS = (
    "## Resumen de configuración",
    "## Configuración efectiva",
    "## Dataset y particiones",
    "## Aumentación",
    "## Resultados de entrenamiento",
    "## Evaluación de prueba",
    "## Gráficos",
    "## Exclusiones y bloqueos",
    "## Capturas de la ejecución",
    "## Limitaciones",
    "## Trazabilidad y limitaciones",
    "## Observaciones de refinamiento",
)


@dataclass
class MetadatosCaptura:
    """Descripción de una captura que la persona usuaria puede insertar."""

    nombre_sugerido: str
    titulo: str
    descripcion: str
    ruta_destino: str
    insertada: bool = False


CAPTURAS_POR_DEFECTO: tuple[dict[str, str], ...] = (
    {
        "nombre_sugerido": "01_ejecucion.png",
        "titulo": "Ejecución de entrenamiento",
        "descripcion": "Salida de la terminal del comando flujo-entrenamiento.",
    },
    {
        "nombre_sugerido": "02_graficos.png",
        "titulo": "Gráficos de evaluación",
        "descripcion": "Matriz de confusión y métricas por clase generadas en graficos/.",
    },
    {
        "nombre_sugerido": "03_procesamiento.png",
        "titulo": "Prueba de procesamiento",
        "descripcion": "Resultado JSON de flujo-procesamiento sobre un video o stream.",
    },
)


def _slug(valor: str) -> str:
    limpio = re.sub(r"[^A-Za-z0-9._-]+", "-", str(valor)).strip("-")
    return limpio or "modelo"


def crear_directorio_ejecucion(
    directorio_base: str | Path,
    *,
    version_modelo: str,
    hash_paquete: str | None,
    ahora: datetime | None = None,
) -> tuple[Path, str]:
    """Crea ``<AAAAMMDD-HHMMSS>-<version>-<hash8>`` bajo el directorio base."""

    momento = ahora or datetime.now()
    marca = momento.strftime("%Y%m%d-%H%M%S")
    hash8 = (hash_paquete or hash_canonico({"version": version_modelo}))[:8]
    id_ejecucion = f"{marca}-{_slug(version_modelo)}-{hash8}"
    base = Path(directorio_base).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    candidato = base / id_ejecucion
    contador = 1
    while candidato.exists():
        candidato = base / f"{id_ejecucion}-{contador}"
        contador += 1
    candidato.mkdir(parents=True, exist_ok=False)
    return candidato, candidato.name


def _normalizar_capturas(capturas: list[dict[str, Any]] | None) -> list[MetadatosCaptura]:
    base = capturas if capturas else list(CAPTURAS_POR_DEFECTO)
    resultado: list[MetadatosCaptura] = []
    for item in base:
        nombre = str(item.get("nombre_sugerido") or "captura.png")
        resultado.append(
            MetadatosCaptura(
                nombre_sugerido=nombre,
                titulo=str(item.get("titulo") or nombre),
                descripcion=str(item.get("descripcion") or ""),
                ruta_destino=f"capturas/{nombre}",
                insertada=bool(item.get("insertada", False)),
            )
        )
    return resultado


def _bloque_json(valor: Any) -> str:
    return "```json\n" + json.dumps(valor, ensure_ascii=False, indent=2, default=str) + "\n```"


def construir_markdown(datos: dict[str, Any]) -> str:
    """Construye el contenido Markdown del informe de entrenamiento."""

    lineas: list[str] = []
    id_ejecucion = datos.get("id_ejecucion", "")
    resultado = datos.get("resultado", "fallida")
    motivo = datos.get("motivo")
    lineas.append(f"# Informe de ejecución de modelo {id_ejecucion}")
    lineas.append("")
    lineas.append(f"- **Resultado**: `{resultado}`")
    if motivo:
        lineas.append(f"- **Motivo**: {motivo}")
    lineas.append(f"- **Fecha/hora**: `{datos.get('fecha') or id_ejecucion[:15]}`")
    lineas.append(f"- **Versión del modelo**: `{datos.get('version_modelo', '')}`")
    lineas.append(f"- **Hash del paquete**: `{datos.get('hash_paquete') or ''}`")
    lineas.append(
        "- **Configuración efectiva**: "
        "[configuracion_efectiva.json](configuracion_efectiva.json)"
    )
    lineas.append(
        "- **Métricas de evaluación**: "
        "[metricas_evaluacion.json](metricas_evaluacion.json)"
    )
    lineas.append("")

    lineas.append("## Resumen de configuración")
    lineas.append("")
    resumen = datos.get("resumen") or {}
    for clave, valor in resumen.items():
        lineas.append(f"- **{clave}**: {valor}")
    if not resumen:
        lineas.append("Ejecución registrada por el flujo de entrenamiento.")
    lineas.append("")

    lineas.append("## Configuración efectiva")
    lineas.append("")
    lineas.append(
        "La configuración efectiva completa está en `configuracion_efectiva.json`."
    )
    config_efectiva = datos.get("configuracion_efectiva") or {}
    if config_efectiva:
        muestreo = config_efectiva.get("muestreo") or {}
        lineas.append("")
        lineas.append(
            f"- **Estrategia de muestreo**: `{muestreo.get('estrategia', '')}`; "
            f"`target_frames`: `{muestreo.get('target_frames', '')}`; "
            f"cuadros mínimos/máximos: "
            f"`{muestreo.get('cuadros_minimos', '')}`/`{muestreo.get('cuadros_maximos', '')}`"
        )
        filtros_cfg = config_efectiva.get("filtros") or []
        if filtros_cfg:
            cadena = " → ".join(
                f"{f.get('nombre')}({f.get('parametros') or {}})"
                if isinstance(f, dict)
                else str(f)
                for f in filtros_cfg
            )
            lineas.append(f"- **Filtros aplicados en orden**: {cadena}")
        normalizacion = config_efectiva.get("normalizacion") or {}
        if normalizacion:
            lineas.append(
                "- **Normalización**: "
                f"`{normalizacion.get('version_normalizacion', '')}`"
            )
        entrenamiento_cfg = config_efectiva.get("entrenamiento") or {}
        if entrenamiento_cfg:
            lineas.append(
                f"- **Entrenamiento**: épocas `{entrenamiento_cfg.get('epocas', '')}`, "
                f"lote `{entrenamiento_cfg.get('lote', '')}`, tasa "
                f"`{entrenamiento_cfg.get('tasa_aprendizaje', '')}`, modo "
                f"`{entrenamiento_cfg.get('modo', '')}`, semilla "
                f"`{config_efectiva.get('semilla', '')}`"
            )
        particiones_cfg = config_efectiva.get("particiones") or {}
        if particiones_cfg:
            lineas.append(
                f"- **Particiones**: regla `{particiones_cfg.get('regla', 'heredada')}`, "
                f"proporciones `{particiones_cfg.get('proporciones')}`, mínimo de videos "
                f"`{particiones_cfg.get('minimo_videos', '')}`, hash de asignaciones "
                f"`{particiones_cfg.get('hash_asignaciones', '')}`"
            )
            if particiones_cfg.get("validacion_ausente"):
                lineas.append(
                    "- **Validación ausente declarada**: "
                    + ", ".join(
                        str(
                            item.get("label_clean")
                            if isinstance(item, dict)
                            else item
                        )
                        for item in particiones_cfg["validacion_ausente"]
                    )
                )
    if config_efectiva:
        lineas.append("")
        lineas.append(_bloque_json(config_efectiva))
    lineas.append("")

    lineas.append("## Dataset y particiones")
    lineas.append("")
    particiones = datos.get("particiones") or {}
    if datos.get("subconjuntos"):
        lineas.append(
            "- **Subconjuntos**: " + ", ".join(str(s) for s in datos["subconjuntos"])
        )
    lineas.append(
        f"- **Videos procesados**: {datos.get('total_videos', 0)}; "
        f"**muestras elegibles**: {datos.get('total_muestras', 0)}"
    )
    lineas.append(
        f"- **Regla**: `{particiones.get('regla', 'heredada')}`; "
        f"**semilla**: `{particiones.get('semilla', '')}`; "
        f"**hash asignaciones**: `{particiones.get('hash_asignaciones', '')}`"
    )
    for clase, conteo in (particiones.get("conteos") or {}).items():
        lineas.append(f"- `{clase}`: {conteo}")
    ausentes = particiones.get("validacion_ausente") or []
    if ausentes:
        lineas.append(
            "- **Validación ausente declarada**: "
            + ", ".join(
                str(item.get("label_clean") if isinstance(item, dict) else item)
                for item in ausentes
            )
        )
    lineas.append("")

    lineas.append("## Aumentación")
    lineas.append("")
    aumentacion = datos.get("aumentacion") or {}
    lineas.append(
        f"- **Técnicas**: {', '.join(aumentacion.get('tecnicas') or []) or 'ninguna'}"
    )
    lineas.append(
        f"- **Copias por muestra**: {aumentacion.get('copias_por_muestra', 0)}; "
        f"**solo entrenamiento**: {aumentacion.get('solo_entrenamiento', True)}"
    )
    if aumentacion.get("parametros"):
        lineas.append(f"- **Parámetros**: {aumentacion['parametros']}")
    lineas.append(
        f"- **Copias generadas en esta ejecución**: {datos.get('copias_aumentadas', 0)}"
    )
    lineas.append("")

    lineas.append("## Resultados de entrenamiento")
    lineas.append("")
    entrenamiento = datos.get("entrenamiento") or {}
    lineas.append(f"- **Épocas**: {entrenamiento.get('epocas', '')}")
    lineas.append(f"- **Lote**: {entrenamiento.get('lote', '')}")
    lineas.append(
        f"- **Tasa de aprendizaje**: {entrenamiento.get('tasa_aprendizaje', '')}"
    )
    lineas.append(f"- **Modo**: {entrenamiento.get('modo', 'puntos')}")
    if entrenamiento.get("umbrales") is not None:
        lineas.append(f"- **Umbrales congelados**: {entrenamiento['umbrales']}")
    if entrenamiento.get("validacion_ausente") is not None:
        lineas.append(
            "- **Calibración**: "
            + (
                "por defecto sin validación independiente (declarado)"
                if entrenamiento.get("validacion_ausente")
                else "con conjuntos de entrenamiento/validación"
            )
        )
    historial = datos.get("historial") or {}
    if historial:
        ultimas = {
            clave: valores[-1]
            for clave, valores in historial.items()
            if isinstance(valores, list) and valores
        }
        lineas.append(f"- **Épocas ejecutadas**: {len(next(iter(historial.values())))}")
        lineas.append(f"- **Última época**: {ultimas}")
    lineas.append("")

    lineas.append("## Evaluación de prueba")
    lineas.append("")
    metricas = datos.get("metricas") or {}
    objetivo = metricas.get("objetivo_sc002") or {}
    lineas.append(
        "Las métricas de exactitud, precisión, exhaustividad y F1 son **línea base "
        "informativa para refinamiento iterativo** y no bloquean la aceptación."
    )
    lineas.append("")
    lineas.append(f"- **Exactitud**: {metricas.get('accuracy', 0.0):.4f}")
    lineas.append(f"- **F1 macro**: {(metricas.get('macro') or {}).get('f1', 0.0):.4f}")
    lineas.append(
        f"- **Precisión macro**: {(metricas.get('macro') or {}).get('precision', 0.0):.4f}"
    )
    lineas.append(
        f"- **Exhaustividad macro**: {(metricas.get('macro') or {}).get('recall', 0.0):.4f}"
    )
    ponderado = metricas.get("ponderado") or metricas.get("weighted") or {}
    if ponderado:
        lineas.append(
            f"- **F1 ponderado**: {ponderado.get('f1', 0.0):.4f}; "
            f"**precisión ponderada**: {ponderado.get('precision', 0.0):.4f}; "
            f"**exhaustividad ponderada**: {ponderado.get('recall', 0.0):.4f}"
        )
    lineas.append(f"- **Indeterminados**: {metricas.get('indeterminados', 0)}")
    if metricas.get("cobertura_predicciones") is not None:
        lineas.append(
            f"- **Cobertura de predicciones**: "
            f"{float(metricas.get('cobertura_predicciones') or 0.0):.4f}"
        )
    lineas.append(
        f"- **Umbral de referencia 0.80**: "
        f"{'alcanzado' if objetivo.get('cumple_metrica') else 'no alcanzado'} "
        "(no bloqueante)"
    )
    lineas.append(f"- **Aceptable**: `{metricas.get('aceptable')}`")
    if metricas.get("bloqueos"):
        lineas.append(
            "- **Bloqueos operativos**: " + ", ".join(metricas["bloqueos"])
        )
    lineas.append(f"- **Cumple SC-002**: `{metricas.get('cumple_sc002', datos.get('cumple_sc002'))}`")
    por_clase = metricas.get("por_clase") or {}
    if por_clase:
        lineas.append("")
        lineas.append("### Métricas por clase")
        lineas.append("")
        lineas.append("| Clase | Precisión | Exhaustividad | F1 | Soporte |")
        lineas.append("|---|---|---|---|---|")
        for clase, valores in por_clase.items():
            lineas.append(
                f"| {clase} | {float(valores.get('precision', 0.0)):.4f} | "
                f"{float(valores.get('recall', 0.0)):.4f} | "
                f"{float(valores.get('f1', 0.0)):.4f} | "
                f"{valores.get('soporte', 0)} |"
            )
    matriz = metricas.get("matriz_confusion") or {}
    if matriz:
        lineas.append("")
        lineas.append("### Matriz de confusión")
        lineas.append("")
        lineas.append(
            f"Filas (verdad): {', '.join(str(f) for f in matriz.get('filas') or [])}; "
            "columnas (predicción, incluye `indeterminado`): "
            + ", ".join(str(c) for c in matriz.get("columnas") or [])
        )
        lineas.append("")
        lineas.append("```json")
        lineas.append(json.dumps(matriz.get("matriz") or [], ensure_ascii=False))
        lineas.append("```")
    lineas.append("")

    lineas.append("## Gráficos")
    lineas.append("")
    graficos = list(datos.get("graficos") or [])
    if graficos:
        for nombre in graficos:
            lineas.append(f"![{nombre}](graficos/{nombre})")
        if "curvas_roc.png" not in graficos:
            lineas.append("")
            lineas.append(
                "`curvas_roc.png` se omitió porque no hay ejemplos positivos y "
                "negativos suficientes por clase o no se registraron probabilidades."
            )
    else:
        lineas.append("No se generaron gráficos en esta ejecución.")
        if datos.get("metricas"):
            lineas.append(
                "Motivo: `informes.graficos` está desactivado o faltan dependencias "
                "opcionales de visualización."
            )
    lineas.append("")

    lineas.append("## Exclusiones y bloqueos")
    lineas.append("")
    exclusiones = datos.get("exclusiones") or []
    if exclusiones:
        for item in exclusiones:
            lineas.append(f"- Exclusión: {item}")
    else:
        lineas.append("- Sin exclusiones de entradas.")
    fallos = datos.get("fallos_persistentes") or []
    for item in fallos:
        lineas.append(f"- Fallo persistente: {item}")
    bloqueos = datos.get("bloqueos_operativos") or []
    if bloqueos:
        for item in bloqueos:
            lineas.append(f"- Bloqueo operativo: {item}")
    else:
        lineas.append("- Sin bloqueos operativos.")
    lineas.append("")

    lineas.append("## Capturas de la ejecución")
    lineas.append("")
    lineas.append(
        "Coloca las capturas en `capturas/` con el nombre sugerido y conserva los marcadores."
    )
    lineas.append("")
    capturas = _normalizar_capturas(datos.get("capturas"))
    for captura in capturas:
        lineas.append(f"### {captura.titulo}")
        lineas.append("")
        lineas.append(f"{captura.descripcion}")
        lineas.append("")
        lineas.append(
            f"<!-- Insertar captura: {captura.titulo} "
            f"(capturas/{captura.nombre_sugerido}) -->"
        )
        lineas.append("")

    lineas.append("## Limitaciones")
    lineas.append("")
    limitaciones = list(datos.get("limitaciones") or [])
    if not limitaciones:
        limitaciones = [
            "La evaluación por video no garantiza generalización entre intérpretes.",
            "Las métricas son línea base para refinamiento iterativo.",
            "WER y secuencias de oraciones quedan fuera de esta iteración.",
        ]
    for item in limitaciones:
        lineas.append(f"- {item}")
    if not any("WER" in str(item) for item in limitaciones):
        lineas.append(
            "- WER y secuencias de oraciones quedan fuera de esta iteración."
        )
    lineas.append("")

    lineas.append("## Trazabilidad y limitaciones")
    lineas.append("")
    trazabilidad = datos.get("trazabilidad") or {}
    for clave, valor in trazabilidad.items():
        lineas.append(f"- **{clave}**: `{valor}`")
    lineas.append(
        "- **Comando de entrenamiento**: "
        "`python -m vision_pipeline flujo-entrenamiento --config "
        "config/flujo_entrenamiento.json`"
    )
    lineas.append(
        "- **Comando de procesamiento**: "
        "`python -m vision_pipeline flujo-procesamiento --config "
        "config/flujo_procesamiento.json --paquete RUTA --video RUTA`"
    )
    if datos.get("rutas"):
        for nombre, ruta in datos["rutas"].items():
            lineas.append(f"- **Ruta {nombre}**: `{ruta}`")
    lineas.append("")

    lineas.append("## Observaciones de refinamiento")
    lineas.append("")
    observaciones = list(datos.get("observaciones") or [])
    if not observaciones:
        if metricas and not (metricas.get("objetivo_sc002") or {}).get(
            "cumple_metrica", False
        ):
            observaciones = [
                "La exactitud quedó por debajo de la referencia 0.80; ajusta filtros, "
                "estrategia de muestreo, aumentación, epochs o splits en la siguiente iteración."
            ]
        else:
            observaciones = [
                "Mantén la configuración registrada como línea base para comparar iteraciones."
            ]
    for item in observaciones:
        lineas.append(f"- {item}")
    lineas.append("")
    return "\n".join(lineas)


def escribir_ejecucion(
    directorio_base: str | Path,
    *,
    version_modelo: str,
    hash_paquete: str | None,
    resultado: str,
    motivo: str | None = None,
    configuracion_efectiva: dict[str, Any],
    informe: dict[str, Any] | None = None,
    historial: dict[str, list[float]] | None = None,
    graficos: list[str] | None = None,
    y_true: list[str] | None = None,
    probabilidades: list[dict[str, float]] | None = None,
    capturas: list[dict[str, Any]] | None = None,
    id_ejecucion: str | None = None,
    ahora: datetime | None = None,
    datos_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Crea la carpeta de ejecución, gráficos, JSON y ``informe.md``."""

    if id_ejecucion is not None:
        directorio = Path(directorio_base).expanduser() / id_ejecucion
        directorio.mkdir(parents=True, exist_ok=True)
        id_final = id_ejecucion
    else:
        directorio, id_final = crear_directorio_ejecucion(
            directorio_base,
            version_modelo=version_modelo,
            hash_paquete=hash_paquete,
            ahora=ahora,
        )
    ruta_informe = directorio / "informe.md"
    ruta_config = directorio / "configuracion_efectiva.json"
    ruta_metricas = directorio / "metricas_evaluacion.json"
    directorio_graficos = directorio / "graficos"
    directorio_capturas = directorio / "capturas"
    directorio_graficos.mkdir(parents=True, exist_ok=True)
    directorio_capturas.mkdir(parents=True, exist_ok=True)
    ruta_config.write_text(
        json.dumps(configuracion_efectiva, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    informe_dict = dict(informe or {})
    ruta_metricas.write_text(
        json.dumps(informe_dict, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    capturas_meta = _normalizar_capturas(capturas)
    readme_capturas = ["# Capturas de la ejecución", ""]
    for captura in capturas_meta:
        readme_capturas.append(f"- **{captura.titulo}** (`{captura.nombre_sugerido}`): {captura.descripcion}")
    readme_capturas.extend(
        [
            "",
            "Guarda las capturas en esta carpeta con el nombre sugerido y enlázalas en "
            "`informe.md` con `![descripción](capturas/<archivo>.png)`.",
            "Las capturas son evidencia local: no deben contener datos personales ni "
            "versionarse en Git; la carpeta de ejecución está ignorada por Git.",
            "",
        ]
    )
    (directorio_capturas / "README.md").write_text(
        "\n".join(readme_capturas), encoding="utf-8"
    )

    lista_graficos = list(graficos or [])
    if not lista_graficos and informe_dict and datos_extra is not None and datos_extra.get("generar_graficos", False):
        from .graficos import generar_graficos

        metricas = informe_dict.get("metricas") or {}
        resultados = list(informe_dict.get("resultados_trazables") or [])
        lista_graficos = generar_graficos(
            directorio_graficos,
            metricas=metricas,
            vocabulario=list(informe_dict.get("vocabulario") or []),
            resultados=resultados,
            historial=historial,
            y_true=y_true,
            probabilidades=probabilidades,
        )

    datos_md: dict[str, Any] = {
        "id_ejecucion": id_final,
        "fecha": (ahora or datetime.now()).isoformat(timespec="seconds"),
        "resultado": resultado,
        "motivo": motivo,
        "version_modelo": version_modelo,
        "hash_paquete": hash_paquete,
        "configuracion_efectiva": configuracion_efectiva,
        "metricas": {
            **(informe_dict.get("metricas") or {}),
            "aceptable": informe_dict.get("aceptable"),
            "objetivo_sc002": informe_dict.get("objetivo_sc002"),
            "bloqueos": informe_dict.get("bloqueos"),
        },
        "historial": historial or {},
        "graficos": lista_graficos,
        "capturas": [asdict(c) for c in capturas_meta],
        "particiones": informe_dict.get("particiones"),
        "observaciones": (datos_extra or {}).get("observaciones"),
        "exclusiones": informe_dict.get("exclusiones"),
        "bloqueos_operativos": informe_dict.get("bloqueos"),
        "limitaciones": informe_dict.get("limitaciones"),
        "trazabilidad": {
            "id_ejecucion": id_final,
            "hash_configuracion": configuracion_efectiva.get("hash_configuracion"),
            "hash_paquete": hash_paquete,
        },
    }
    if datos_extra:
        for clave, valor in datos_extra.items():
            if clave not in {"generar_graficos"}:
                datos_md[clave] = valor
    ruta_informe.write_text(construir_markdown(datos_md), encoding="utf-8")
    return {
        "id_ejecucion": id_final,
        "directorio": str(directorio),
        "informe_md": str(ruta_informe),
        "configuracion_json": str(ruta_config),
        "metricas_json": str(ruta_metricas),
        "graficos_dir": str(directorio_graficos),
        "capturas_dir": str(directorio_capturas),
        "graficos": lista_graficos,
        "capturas": [asdict(c) for c in capturas_meta],
        "resultado": resultado,
    }
