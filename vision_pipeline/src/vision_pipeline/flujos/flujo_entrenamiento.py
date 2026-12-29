"""Orquestación del flujo de entrenamiento versionado.

Entrada de videos etiquetados → DatasetBuilder/filtros/MediaPipe → muestreo →
auditoría → particiones congeladas → secuencias normalizadas → aumentación solo
en entrenamiento → entrenamiento → exportación con bloque de flujo → evaluación
→ informe Markdown con gráficos y capturas.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..dataset.config import DatasetConfig
from .aumentacion import generar_aumentadas
from .comun import (
    MAX_REINTENTOS_MEDIAPIPE,
    ErrorConfiguracion,
    ErrorFalloPersistente,
    ErrorFlujo,
    construir_filtros,
    hash_canonico,
    reintentar,
    validar_ruta_salida,
)
from .configuracion import (
    ConfiguracionEntrenamientoResuelta,
    cargar_config_flujo_entrenamiento,
    construir_bloque_entrenamiento,
    dependencias_graficos_disponibles,
    validar_configuracion_entrenamiento,
)

GRUPOS_COBERTURA = ("pose", "face", "manos", "hombros")


def _persistir_json(ruta: Path, datos: Any) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")


def _es_transitorio_mediapipe(error: Exception) -> bool:
    texto = str(error).lower()
    permanentes = (
        "no existe",
        "less than 10",
        "insufficient",
        "menos de 10",
        "código inválido",
        "invalid",
    )
    if type(error).__name__ == "FileNotFoundError":
        return False
    return not any(clave in texto for clave in permanentes)


def _construir_dataset(
    resuelta: ConfiguracionEntrenamientoResuelta,
    *,
    constructor_dataset: Callable[[DatasetConfig], Any] | None,
    registro: list[dict[str, Any]],
) -> Any:
    rutas = resuelta.rutas
    if constructor_dataset is None:
        from ..dataset.builder import DatasetBuilder as constructor

        constructor_dataset = constructor
    builder = constructor_dataset(resuelta.dataset_config)
    rutas["dataset_salida"].mkdir(parents=True, exist_ok=True)
    return reintentar(
        lambda: builder.build(
            dataset_root=rutas["dataset_raiz"],
            output_root=rutas["dataset_salida"],
            subsets=list(resuelta.config.dataset.subconjuntos),
            strategies=[resuelta.config.muestreo.estrategia],
            force=True,
            ignore_audio=True,
        ),
        max_intentos=MAX_REINTENTOS_MEDIAPIPE,
        descripcion="preparación visual y detección MediaPipe",
        es_transitorio=_es_transitorio_mediapipe,
        registro=registro,
    )


def _auditar(
    resuelta: ConfiguracionEntrenamientoResuelta,
    *,
    auditor: Callable[..., dict[str, Any]] | None,
) -> dict[str, Any]:
    if auditor is None:
        from ..clasificacion.auditoria import auditar_dataset as auditor
    dataset_raiz = resuelta.rutas["dataset_raiz"]
    manifiestos = (
        dataset_raiz / "lsec_lexical_level_1.0.0" / "lexical_level" / "manifests"
    )
    if not manifiestos.is_dir():
        manifiestos = dataset_raiz
    salida = resuelta.rutas["salida_directorio"] / "inventario.json"
    inventario = auditor(
        resuelta.rutas["dataset_salida"],
        raices_originales=dataset_raiz,
        raiz_manifiestos=manifiestos,
        config=resuelta.clasificacion_config,
        salida=salida,
        base_raices=resuelta.base_dir,
    )
    return dict(inventario)


def _preparar_conjuntos(
    resuelta: ConfiguracionEntrenamientoResuelta,
    inventario: dict[str, Any],
    manifiesto: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], list[Any], list[Any], int, list[str]]:
    """Carga secuencias, aumenta solo entrenamiento y devuelve casos de prueba."""

    from ..clasificacion.importacion import cargar_secuencia_desde_indice
    from ..clasificacion.preparacion import preparar_secuencia
    from ..clasificacion.regiones import recortar_regiones

    config = resuelta.config
    datos_clasif = resuelta.clasificacion_config
    modo = config.entrenamiento.modo
    grupos = manifiesto.get("grupos", {}) or {}
    vocabulario = sorted((manifiesto.get("particiones") or {}).keys())
    indice_clase = {clase: i for i, clase in enumerate(vocabulario)}
    acumulados: dict[str, dict[str, list[Any]]] = {
        "entrenamiento": {
            "puntos": [],
            "y": [],
            "coberturas": [],
            "grupos": [],
            "regiones": [],
            "mascaras": [],
        },
        "validacion": {
            "puntos": [],
            "y": [],
            "coberturas": [],
            "grupos": [],
            "regiones": [],
            "mascaras": [],
        },
    }
    advertencias: list[str] = []
    casos_prueba: list[dict[str, Any]] = []
    copias_aumentadas = 0

    def _agregar(
        cubo: dict[str, list[Any]],
        secuencia: Any,
        etiqueta: str,
    ) -> None:
        preparada = preparar_secuencia(
            secuencia, config=datos_clasif, orden_puntos=(
                datos_clasif.get("orden_puntos") if modo == "puntos" else None
            ),
        )
        cubo["puntos"].append(preparada.tensor)
        cubo["y"].append(indice_clase[etiqueta])
        cubo["coberturas"].append(float(preparada.cobertura))
        cubo["grupos"].append(dict(preparada.cobertura_por_grupo))
        if modo == "regiones":
            regiones, mascara = recortar_regiones(secuencia, config=datos_clasif)
            cubo["regiones"].append(regiones)
            cubo["mascaras"].append(mascara)

    for muestra in inventario.get("muestras", []):
        if muestra.get("estado") != "elegible":
            continue
        grupo_id = muestra.get("grupo_id")
        info_grupo = grupos.get(grupo_id)
        if not isinstance(info_grupo, dict):
            continue
        particion = info_grupo.get("particion")
        variante = muestra.get("variante")
        etiqueta = muestra.get("label_clean")
        if etiqueta not in indice_clase:
            continue
        if particion == "entrenamiento":
            if variante != config.muestreo.estrategia:
                continue
        elif particion in ("validacion", "prueba"):
            if variante != config.particiones.variante_base:
                continue
        else:
            continue
        fila = {
            "sample_id": muestra.get("sample_id"),
            "subset": muestra.get("subset"),
            "class_label": muestra.get("class_label", etiqueta),
            "variant": variante,
            "keypoints_path": muestra.get("keypoints_path"),
            "metadata_path": muestra.get("metadata_path"),
            "raiz_salidas": muestra.get("raiz_salidas"),
        }
        try:
            secuencia = cargar_secuencia_desde_indice(
                fila, muestra.get("raiz_salidas"), config=datos_clasif
            )
        except Exception as error:  # noqa: BLE001 - se registra como advertencia
            advertencias.append(
                f"{muestra.get('subset')}/{muestra.get('sample_id')}/{variante}: {error}"
            )
            continue
        if particion == "prueba":
            casos_prueba.append(
                {
                    "sample_id": muestra.get("sample_id"),
                    "subset": muestra.get("subset"),
                    "variant": variante,
                    "video_path": muestra.get("video_path"),
                    "video_sha256": muestra.get("video_sha256"),
                    "origen_id": muestra.get("origen_id"),
                    "glosa_referencia": etiqueta,
                    "secuencia": secuencia,
                }
            )
            continue
        if particion == "entrenamiento":
            try:
                _agregar(acumulados["entrenamiento"], secuencia, etiqueta)
            except Exception as error:  # noqa: BLE001
                advertencias.append(
                    f"{muestra.get('subset')}/{muestra.get('sample_id')}/{variante}: {error}"
                )
                continue
            aumentadas = generar_aumentadas(
                secuencia,
                config.aumentacion.tecnicas,
                config.aumentacion.parametros,
                semilla=config.particiones.semilla,
                identidad=f"{muestra.get('subset')}/{muestra.get('sample_id')}/{variante}",
            )
            for aumentada in aumentadas:
                try:
                    _agregar(acumulados["entrenamiento"], aumentada.secuencia, etiqueta)
                    copias_aumentadas += 1
                except Exception as error:  # noqa: BLE001
                    advertencias.append(
                        f"aumentacion {aumentada.secuencia.secuencia_id}: {error}"
                    )
            continue
        if particion == "validacion":
            try:
                _agregar(acumulados["validacion"], secuencia, etiqueta)
            except Exception as error:  # noqa: BLE001
                advertencias.append(
                    f"{muestra.get('subset')}/{muestra.get('sample_id')}/{variante}: {error}"
                )

    from ..clasificacion.datos import dimension_entrada_estandar

    pasos = int(datos_clasif.get("pasos_temporales", 10))
    dim_entrada = dimension_entrada_estandar(datos_clasif)
    conjuntos: dict[str, dict[str, Any]] = {}
    for nombre, cubo in acumulados.items():
        if not cubo["puntos"]:
            conjuntos[nombre] = {
                "puntos": np.empty((0, pasos, dim_entrada), dtype=np.float32),
                "y": np.empty((0,), dtype=np.int64),
                "coberturas": np.empty((0,), dtype=np.float32),
                "coberturas_grupos": {
                    g: np.empty((0,), dtype=np.float32) for g in GRUPOS_COBERTURA
                },
            }
            continue
        conjunto: dict[str, Any] = {
            "puntos": np.stack(cubo["puntos"]).astype(np.float32),
            "y": np.asarray(cubo["y"], dtype=np.int64),
            "coberturas": np.asarray(cubo["coberturas"], dtype=np.float32),
            "coberturas_grupos": {
                g: np.asarray(
                    [fila.get(g, 0.0) for fila in cubo["grupos"]],
                    dtype=np.float32,
                )
                for g in GRUPOS_COBERTURA
            },
        }
        if modo == "regiones":
            conjunto["regiones"] = np.stack(cubo["regiones"]).astype(np.float32)
            conjunto["mascara_regiones"] = np.stack(cubo["mascaras"]).astype(np.float32)
        conjuntos[nombre] = conjunto
    return conjuntos, casos_prueba, [], copias_aumentadas, advertencias


def _observaciones_refinamiento(informe: dict[str, Any]) -> list[str]:
    metricas = informe.get("metricas") or {}
    exactitud = float(metricas.get("accuracy", 0.0))
    objetivo = informe.get("objetivo_sc002") or {}
    observaciones: list[str] = []
    if not objetivo.get("cumple_metrica", False):
        observaciones.append(
            f"Exactitud de línea base {exactitud:.3f} inferior a la referencia 0.80 "
            "(no bloqueante). Ajusta filtros, estrategia de muestreo, aumentación, "
            "epochs o particiones en la siguiente iteración."
        )
    else:
        observaciones.append(
            f"Exactitud de línea base {exactitud:.3f} alcanza la referencia 0.80; "
            "mantén la configuración registrada para comparar iteraciones."
        )
    if metricas.get("indeterminados", 0):
        observaciones.append(
            f"Se registraron {metricas['indeterminados']} predicciones indeterminadas "
            "contadas como errores; revisa umbrales de confianza y cobertura."
        )
    return observaciones


def ejecutar_flujo_entrenamiento(
    ruta_config: str | Path = "config/flujo_entrenamiento.json",
    *,
    base_dir: str | Path | None = None,
    constructor_dataset: Callable[[DatasetConfig], Any] | None = None,
    auditor: Callable[..., dict[str, Any]] | None = None,
    entrenador: Callable[..., Any] | None = None,
    exportador: Callable[..., dict[str, Any]] | None = None,
    evaluador: Callable[..., dict[str, Any]] | None = None,
    revision_humana: dict[str, Any] | None = None,
    validar_dependencias: bool = False,
    ahora: Any = None,
) -> dict[str, Any]:
    """Ejecuta el flujo completo y devuelve un resumen estructurado."""

    base = (
        Path(base_dir).expanduser().resolve()
        if base_dir is not None
        else Path.cwd().resolve()
    )
    config = cargar_config_flujo_entrenamiento(
        ruta_config, validar_dependencias=False
    )
    if (
        config.informes.graficos
        and not dependencias_graficos_disponibles()
        and exportador is None
    ):
        raise ErrorConfiguracion(
            "informes.graficos=true requiere scikit-learn y matplotlib; "
            'instálalos con pip install -e ".[clasificacion]" o establece '
            "informes.graficos=false"
        )
    if base_dir is None and not Path(ruta_config).expanduser().is_absolute():
        candidato = Path(ruta_config).expanduser()
        if not candidato.is_file():
            # Se intenta relativo al directorio actual; si no existe, error accionable.
            pass
    # Resolver rutas relativas respecto del directorio actual (o base_dir).
    ruta_resuelta = Path(ruta_config).expanduser()
    if not ruta_resuelta.is_absolute():
        ruta_resuelta = (base / ruta_resuelta)
    resuelta = validar_configuracion_entrenamiento(
        config, ruta_config=ruta_resuelta, base_dir=base
    )
    rutas = resuelta.rutas
    registro_reintentos: list[dict[str, Any]] = []
    fallos_persistentes: list[dict[str, Any]] = []

    try:
        build_result = _construir_dataset(
            resuelta,
            constructor_dataset=constructor_dataset,
            registro=registro_reintentos,
        )
    except ErrorFalloPersistente as error:
        raise ErrorFlujo(str(error)) from error

    # Entradas no procesables se registran sin detener el lote.
    entradas = list(getattr(build_result, "entries", []) or [])
    entradas_invalidas: list[dict[str, Any]] = []
    for entrada in entradas:
        estado = getattr(entrada, "status", None)
        if estado in ("failed", "partial") or not getattr(
            entrada, "keypoints_path", None
        ):
            motivo = getattr(entrada, "error", None) or f"estado={estado}"
            item = {
                "sample_id": getattr(entrada, "sample_id", None),
                "subset": getattr(entrada, "subset", None),
                "variante": getattr(entrada, "variant", None),
                "estado": estado,
                "motivo": str(motivo),
            }
            entradas_invalidas.append(item)
            if estado == "failed":
                fallos_persistentes.append(item)

    inventario = _auditar(resuelta, auditor=auditor)
    _persistir_json(rutas["salida_directorio"] / "inventario.json", inventario)

    from ..clasificacion.particiones import particionar_inventario

    manifiesto = particionar_inventario(
        inventario,
        semilla=config.particiones.semilla,
        config=resuelta.clasificacion_config,
        salida=rutas["salida_directorio"],
    )
    vocabulario = sorted((manifiesto.get("particiones") or {}).keys())
    bloque = construir_bloque_entrenamiento(
        resuelta,
        vocabulario=vocabulario,
        particiones_manifest=manifiesto,
        paquete={
            "version_modelo": config.entrenamiento.version_modelo,
            "modo": config.entrenamiento.modo,
        },
    )
    bloque["id"] = f"cfg-{bloque['hash_configuracion'][:8]}"
    configuracion_efectiva = bloque

    conjuntos, casos_prueba, _, copias_aumentadas, advertencias = _preparar_conjuntos(
        resuelta, inventario, manifiesto
    )

    exito_entrenamiento = len(conjuntos["entrenamiento"]["y"]) > 0 and bool(vocabulario)
    resumen_entrenamiento: dict[str, Any] = {}
    historial: dict[str, list[float]] = {}
    ruta_paquete: Path | None = None
    informe: dict[str, Any] = {}
    resultado = "bloqueada"
    motivo: str | None = None

    if not exito_entrenamiento:
        motivo = "dataset_vacio" if not inventario.get("muestras") else "sin_datos_entrenamiento"
    else:
        if entrenador is None:
            from ..clasificacion.entrenamiento import entrenar_clasificador as entrenador
        ruta_modelo = rutas["salida_directorio"] / "modelo"
        entrenamiento = entrenador(
            conjuntos,
            vocabulario,
            resuelta.clasificacion_config,
            modelo=None,
            version_modelo=config.entrenamiento.version_modelo,
            ruta_salida=ruta_modelo,
            permitir_validacion_vacia=len(conjuntos["validacion"]["y"]) == 0,
        )
        historial = dict(getattr(entrenamiento, "historial", {}) or {})
        modelo = getattr(entrenamiento, "modelo", None)
        umbrales = getattr(entrenamiento, "umbrales", {})
        multiplicadores = getattr(entrenamiento, "multiplicadores", None)
        resumen_entrenamiento = {
            "epocas": int(config.entrenamiento.epocas),
            "lote": int(config.entrenamiento.lote),
            "tasa_aprendizaje": float(config.entrenamiento.tasa_aprendizaje),
            "modo": config.entrenamiento.modo,
            "umbrales": umbrales,
            "validacion_ausente": len(conjuntos["validacion"]["y"]) == 0,
        }
        if exportador is None:
            from ..clasificacion.exportacion import exportar_paquete as exportador
        ruta_paquete = rutas["salida_paquete"]
        ruta_paquete.mkdir(parents=True, exist_ok=True)
        metadatos = exportador(
            modelo,
            vocabulario,
            ruta_paquete,
            modo=config.entrenamiento.modo,
            config=resuelta.clasificacion_config,
            umbrales=umbrales,
            version_modelo=config.entrenamiento.version_modelo,
            multiplicadores=multiplicadores,
            flujo_entrenamiento=bloque,
            estrategia_muestreo=config.muestreo.estrategia,
            version_esquema_flujo=bloque["version_esquema"],
        )
        hash_paquete = metadatos.get("hash_paquete")
        configuracion_efectiva = {
            **bloque,
            "paquete": {
                "version_modelo": config.entrenamiento.version_modelo,
                "hash_paquete": hash_paquete,
                "sha256_modelo": metadatos.get("sha256_modelo"),
            },
        }
        if evaluador is None:
            from ..clasificacion.evaluacion import evaluar_paquete as evaluador
        informe = evaluador(
            ruta_paquete,
            casos_prueba,
            semilla=config.particiones.semilla,
            particiones=manifiesto,
            revision_humana=revision_humana,
            exclusiones=manifiesto.get("clases_excluidas", []),
            condiciones_ejecucion={
                "flujo": "entrenamiento",
                "hash_preprocesamiento": bloque["preprocesamiento"][
                    "hash_preprocesamiento"
                ],
                "version_normalizacion": bloque["normalizacion"][
                    "version_normalizacion"
                ],
            },
            config=resuelta.clasificacion_config,
        )
        bloqueos = list(informe.get("bloqueos") or [])
        if bloqueos:
            resultado = "bloqueada"
            motivo = "bloqueos_operativos: " + "; ".join(bloqueos)
        else:
            resultado = "exitosa"
            motivo = None

    if ruta_paquete is not None and not informe:
        informe = {
            "bloqueos": [],
            "metricas": {},
            "vocabulario": vocabulario,
            "particiones": manifiesto,
        }

    # Informe Markdown y configuración efectiva.
    from .informes import escribir_ejecucion

    y_true = [caso["glosa_referencia"] for caso in casos_prueba]
    probabilidades = None
    if informe.get("resultados_trazables"):
        probs = [
            item.get("probabilidades")
            for item in informe["resultados_trazables"]
            if isinstance(item, dict) and item.get("probabilidades")
        ]
        if probs:
            probabilidades = probs
    datos_graficos = None
    limitaciones = list(informe.get("limitaciones") or []) + manifest_limitations(
        manifiesto
    )
    if not any("WER" in str(item) for item in limitaciones):
        limitaciones.append(
            "WER y secuencias de oraciones quedan fuera de esta iteración."
        )
    datos_extra: dict[str, Any] = {
        "generar_graficos": bool(config.informes.graficos),
        "observaciones": _observaciones_refinamiento(informe),
        "resumen": {
            "estrategia_muestreo": config.muestreo.estrategia,
            "resultado": resultado,
            "clases_particionadas": len(vocabulario),
            "clases_excluidas": len(manifiesto.get("clases_excluidas", [])),
            "copias_aumentadas": copias_aumentadas,
            "bloqueos_operativos": informe.get("bloqueos", []),
        },
        "subconjuntos": list(config.dataset.subconjuntos),
        "particiones": {
            **manifiesto,
            "conteos": {
                **manifiesto.get("conteos", {}),
                "por_particion": {
                    p: sum(
                        1
                        for asignacion in manifiesto.get("particiones", {}).values()
                        for _ in asignacion.get(p, [])
                    )
                    for p in ("entrenamiento", "validacion", "prueba")
                },
            },
            "regla": manifiesto.get("regla"),
        },
        "aumentacion": bloque["aumentacion"],
        "entrenamiento": resumen_entrenamiento or bloque["entrenamiento"],
        "copias_aumentadas": copias_aumentadas,
        "total_videos": len(
            {
                m.get("sample_id")
                for m in inventario.get("muestras", [])
                if m.get("estado") == "elegible"
            }
        ),
        "total_muestras": sum(
            1 for m in inventario.get("muestras", []) if m.get("estado") == "elegible"
        ),
        "exclusiones": list(manifiesto.get("clases_excluidas", []))
        + list(inventario.get("exclusiones", [])),
        "fallos_persistentes": fallos_persistentes + entradas_invalidas,
        "bloqueos_operativos": list(informe.get("bloqueos") or []),
        "limitaciones": limitaciones,
        "rutas": {nombre: str(valor) for nombre, valor in rutas.items()},
    }
    ejecucion = escribir_ejecucion(
        rutas["informes_directorio"],
        version_modelo=config.entrenamiento.version_modelo,
        hash_paquete=informe.get("hash_paquete"),
        resultado=resultado,
        motivo=motivo,
        configuracion_efectiva=configuracion_efectiva,
        informe=informe,
        historial=historial,
        y_true=y_true,
        probabilidades=probabilidades,
        id_ejecucion=None,
        ahora=ahora,
        datos_extra=datos_extra,
    )
    # Completa el informe con la referencia a la ejecución y el bloque de flujo.
    resumen = {
        "resultado": resultado,
        "motivo": motivo,
        "id_ejecucion": ejecucion["id_ejecucion"],
        "directorio_ejecucion": ejecucion["directorio"],
        "informe_md": ejecucion["informe_md"],
        "configuracion_efectiva": ejecucion["configuracion_json"],
        "metricas_evaluacion": ejecucion["metricas_json"],
        "graficos": ejecucion["graficos"],
        "paquete": str(ruta_paquete) if ruta_paquete is not None else None,
        "hash_paquete": informe.get("hash_paquete"),
        "aceptable": informe.get("aceptable"),
        "cumple_sc002": informe.get("cumple_sc002"),
        "exactitud": (informe.get("metricas") or {}).get("accuracy"),
        "clases_excluidas": manifiesto.get("clases_excluidas", []),
        "validacion_ausente": manifiesto.get("validacion_ausente", []),
        "copias_aumentadas": copias_aumentadas,
        "advertencias": advertencias,
        "fallos_persistentes": fallos_persistentes,
        "reintentos": registro_reintentos,
        "configuracion_efectiva_id": configuracion_efectiva.get("id"),
        "hash_configuracion": configuracion_efectiva.get("hash_configuracion"),
    }
    _persistir_json(rutas["salida_directorio"] / "configuracion_efectiva.json", configuracion_efectiva)
    return resumen


def manifest_limitations(manifiesto: dict[str, Any]) -> list[str]:
    limitaciones = list(manifiesto.get("limitaciones") or [])
    validacion_ausente = manifiesto.get("validacion_ausente") or []
    if validacion_ausente:
        clases = ", ".join(
            str(item.get("label_clean") if isinstance(item, dict) else item)
            for item in validacion_ausente
        )
        limitaciones.append(
            f"Validación independiente ausente para: {clases}; se entrenó/calibró "
            "según las reglas de partición declaradas."
        )
    return limitaciones
