"""Interfaz de línea de comandos del clasificador de glosas individuales."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _leer_json(ruta: str | Path) -> Any:
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def _resolver_directorio_datos(ruta: str | Path) -> Path:
    ruta_path = Path(ruta)
    return ruta_path if ruta_path.is_dir() else ruta_path.parent


def _cargar_inventario_y_particiones(directorio: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    inventario = _leer_json(directorio / "inventario.json")
    particiones = _leer_json(directorio / "particiones.json")
    return inventario, particiones


def _validar_manifiesto_particiones(
    particiones: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """Rechaza manifiestos inválidos antes de preparar entrenamiento/validación."""

    from .datos import ErrorEsquema
    from .particiones import (
        ESQUEMAS_PARTICION_COMPATIBLES,
        calcular_hash_asignaciones,
        verificar_particiones,
    )

    if not isinstance(particiones, dict):
        raise ErrorEsquema("El manifiesto de particiones debe ser un objeto")
    errores: list[str] = []
    if particiones.get("congelado") is not True:
        errores.append("el manifiesto no está congelado")
    if particiones.get("esquema") not in ESQUEMAS_PARTICION_COMPATIBLES:
        errores.append(
            f"esquema inválido: {particiones.get('esquema')!r}"
        )
    semilla_esperada = config.get("semilla", 42)
    semilla = particiones.get("semilla")
    if (
        isinstance(semilla, bool)
        or not isinstance(semilla, int)
        or semilla != int(semilla_esperada)
    ):
        errores.append(
            f"semilla inconsistente: {semilla!r} != {semilla_esperada!r}"
        )
    asignaciones = particiones.get("particiones")
    if not isinstance(asignaciones, dict) or not asignaciones:
        errores.append("faltan asignaciones por clase")
    else:
        if particiones.get("hash_asignaciones") != calcular_hash_asignaciones(
            asignaciones
        ):
            errores.append("hash_asignaciones inconsistente")
        grupos = particiones.get("grupos")
        if not isinstance(grupos, dict):
            errores.append("faltan grupos descritos")
        else:
            asignados = {
                str(gid)
                for asignacion in asignaciones.values()
                if isinstance(asignacion, dict)
                for clave in ("entrenamiento", "validacion", "prueba")
                for gid in (asignacion.get(clave) or [])
            }
            if set(grupos) != asignados:
                errores.append("grupos descritos no coinciden con las asignaciones")
    errores.extend(verificar_particiones(particiones))
    if errores:
        raise ErrorEsquema(
            "Manifiesto de particiones inválido: " + "; ".join(errores)
        )


def _preparar_conjuntos(
    inventario: dict[str, Any],
    particiones: dict[str, Any],
    *,
    config: dict[str, Any],
    modo: str,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    from .datos import cargar_configuracion, dimension_entrada_estandar
    from .importacion import cargar_secuencia_desde_indice
    from .preparacion import preparar_secuencia
    from .regiones import recortar_regiones

    datos_config = config if config is not None else cargar_configuracion()
    _validar_manifiesto_particiones(particiones, datos_config)
    particiones_cfg = datos_config.get("particiones", {})
    variante_base = particiones_cfg.get("variante_base", "uniform")
    variantes_entrenamiento = list(
        particiones_cfg.get("variantes_entrenamiento", ["uniform", "motion", "quality", "histogram"])
    )
    grupos_por_id = particiones.get("grupos", {})
    vocabulario = sorted(particiones.get("particiones", {}).keys())
    indice_clase = {clase: i for i, clase in enumerate(vocabulario)}
    acumulados: dict[str, dict[str, list[Any]]] = {
        "entrenamiento": {"puntos": [], "y": [], "coberturas": [], "grupos": [], "regiones": [], "mascaras": []},
        "validacion": {"puntos": [], "y": [], "coberturas": [], "grupos": [], "regiones": [], "mascaras": []},
    }
    advertencias: list[str] = []
    for muestra in inventario.get("muestras", []):
        if muestra.get("estado") != "elegible":
            continue
        grupo = grupos_por_id.get(muestra.get("grupo_id"))
        if not grupo:
            continue
        particion = grupo.get("particion")
        if particion not in acumulados:
            continue
        variante = muestra.get("variante")
        if particion == "entrenamiento":
            if variante not in variantes_entrenamiento:
                continue
        elif variante != variante_base:
            continue
        etiqueta = muestra.get("label_clean")
        if etiqueta not in indice_clase:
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
                fila, muestra.get("raiz_salidas"), config=datos_config
            )
            preparada = preparar_secuencia(secuencia, config=datos_config)
        except Exception as error:
            advertencias.append(
                f"{muestra.get('subset')}/{muestra.get('sample_id')}/{variante}: {error}"
            )
            continue
        cubo = acumulados[particion]
        cubo["puntos"].append(preparada.tensor)
        cubo["y"].append(indice_clase[etiqueta])
        cubo["coberturas"].append(preparada.cobertura)
        cubo["grupos"].append(dict(preparada.cobertura_por_grupo))
        if modo == "regiones":
            try:
                regiones, mascara = recortar_regiones(secuencia, config=datos_config)
            except Exception as error:
                advertencias.append(
                    f"{muestra.get('subset')}/{muestra.get('sample_id')}/{variante}: {error}"
                )
                cubo["puntos"].pop()
                cubo["y"].pop()
                cubo["coberturas"].pop()
                cubo["grupos"].pop()
                continue
            cubo["regiones"].append(regiones)
            cubo["mascaras"].append(mascara)
    pasos = int(datos_config.get("pasos_temporales", 10))
    dim_entrada = dimension_entrada_estandar(datos_config)
    conjuntos: dict[str, dict[str, Any]] = {}
    for nombre, cubo in acumulados.items():
        if not cubo["puntos"]:
            conjuntos[nombre] = {
                "puntos": np.empty((0, pasos, dim_entrada), dtype=np.float32),
                "y": np.empty((0,), dtype=np.int64),
                "coberturas": np.empty((0,), dtype=np.float32),
                "coberturas_grupos": {g: np.empty((0,), dtype=np.float32) for g in ("pose", "face", "manos", "hombros")},
            }
            continue
        conjunto: dict[str, Any] = {
            "puntos": np.stack(cubo["puntos"]).astype(np.float32),
            "y": np.asarray(cubo["y"], dtype=np.int64),
            "coberturas": np.asarray(cubo["coberturas"], dtype=np.float32),
            "coberturas_grupos": {
                g: np.asarray([fila.get(g, 0.0) for fila in cubo["grupos"]], dtype=np.float32)
                for g in ("pose", "face", "manos", "hombros")
            },
        }
        if modo == "regiones":
            conjunto["regiones"] = np.stack(cubo["regiones"]).astype(np.float32)
            conjunto["mascara_regiones"] = np.stack(cubo["mascaras"]).astype(np.float32)
        conjuntos[nombre] = conjunto
    return conjuntos, advertencias


def _buscar_raiz_dataset(ruta_keypoints: Path, raiz_explicita: str | None) -> Path:
    if raiz_explicita:
        return Path(raiz_explicita).expanduser().resolve()
    actual = ruta_keypoints.expanduser().resolve().parent
    for candidato in [actual, *actual.parents]:
        if (candidato / "index.csv").is_file():
            return candidato
    return actual


def cmd_auditar(args: argparse.Namespace) -> int:
    from .auditoria import auditar_dataset
    from .datos import cargar_configuracion, dimension_entrada_estandar

    config = cargar_configuracion(args.config)
    inventario = auditar_dataset(
        args.dataset,
        raices_originales=args.raiz_originales,
        raiz_manifiestos=args.raiz_manifiestos,
        config=config,
        salida=args.salida,
        base_raices=Path.cwd(),
        max_muestras=args.max_muestras,
    )
    print(json.dumps(inventario["resumen"], ensure_ascii=False, indent=2))
    return 0


def cmd_particionar(args: argparse.Namespace) -> int:
    from .datos import cargar_configuracion, dimension_entrada_estandar
    from .particiones import particionar_inventario

    config = cargar_configuracion(args.config)
    entrada = Path(args.inventario)
    directorio = _resolver_directorio_datos(entrada)
    if args.salida is None:
        salida = directorio
    else:
        salida = args.salida
    manifiesto = particionar_inventario(
        entrada, semilla=args.semilla, config=config, salida=salida
    )
    resumen = {
        "semilla": manifiesto["semilla"],
        "clases_particionadas": len(manifiesto["particiones"]),
        "clases_excluidas": len(manifiesto["clases_excluidas"]),
        "hash_asignaciones": manifiesto["hash_asignaciones"],
    }
    print(json.dumps(resumen, ensure_ascii=False, indent=2))
    return 0


def cmd_entrenar(args: argparse.Namespace) -> int:
    from .datos import cargar_configuracion, dimension_entrada_estandar
    from .entrenamiento import entrenar_clasificador

    config = copy.deepcopy(cargar_configuracion(args.config))
    if args.epocas is not None:
        config.setdefault("entrenamiento", {})["epocas"] = int(args.epocas)
    modo = args.modo or "puntos"
    directorio = _resolver_directorio_datos(args.datos)
    inventario, particiones = _cargar_inventario_y_particiones(directorio)
    conjuntos, advertencias = _preparar_conjuntos(
        inventario, particiones, config=config, modo=modo
    )
    for aviso in advertencias[:10]:
        print(f"[aviso] {aviso}", file=sys.stderr)
    if len(conjuntos["entrenamiento"]["y"]) == 0 or len(conjuntos["validacion"]["y"]) == 0:
        print("No hay datos suficientes para entrenar y validar", file=sys.stderr)
        return 1
    vocabulario = sorted(particiones.get("particiones", {}).keys())
    salida = Path(args.salida) if args.salida else directorio / "modelo"
    entrenamiento = entrenar_clasificador(
        conjuntos,
        vocabulario,
        config,
        version_modelo=args.version,
        ruta_salida=salida,
    )
    resumen = {
        "version_modelo": entrenamiento.version_modelo,
        "modo": entrenamiento.modo,
        "vocabulario": entrenamiento.vocabulario,
        "umbrales": entrenamiento.umbrales,
        "salida": str(salida),
    }
    print(json.dumps(resumen, ensure_ascii=False, indent=2))
    return 0


def cmd_exportar(args: argparse.Namespace) -> int:
    from .datos import cargar_configuracion, dimension_entrada_estandar
    from .exportacion import exportar_paquete, reconstruir_modelo_entrenado

    modelo_dir = Path(args.modelo)
    metadata = _leer_json(modelo_dir / "entrenamiento.json")
    datos_config = metadata.get("configuracion") or cargar_configuracion()
    modelo, metadata = reconstruir_modelo_entrenado(modelo_dir, config=datos_config)
    salida = Path(args.salida) if args.salida else modelo_dir.parent / "paquete"
    modo = args.modo or metadata.get("modo", "puntos")
    metadatos_paquete = exportar_paquete(
        modelo,
        metadata["vocabulario"],
        salida,
        modo=modo,
        config=datos_config,
        umbrales=metadata.get("umbrales"),
        version_modelo=metadata.get("version_modelo", "glosas-1"),
        orden_puntos=metadata.get("orden_puntos"),
        multiplicadores=metadata.get("multiplicadores"),
    )
    print(
        json.dumps(
            {
                "salida": str(salida),
                "version_modelo": metadatos_paquete["version_modelo"],
                "modo": metadatos_paquete["modo"],
                "hash_paquete": metadatos_paquete["hash_paquete"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_evaluar(args: argparse.Namespace) -> int:
    from .datos import cargar_configuracion, dimension_entrada_estandar
    from .evaluacion import evaluar_paquete
    from .importacion import cargar_secuencia_desde_indice

    config = cargar_configuracion(args.config)
    paquete = Path(args.paquete)
    directorio = (
        Path(args.datos)
        if args.datos
        else paquete.parent
    )
    inventario, particiones = _cargar_inventario_y_particiones(directorio)
    grupos_por_id = particiones.get("grupos", {})
    variante_base = config.get("particiones", {}).get("variante_base", "uniform")
    casos: list[dict[str, Any]] = []
    for muestra in inventario.get("muestras", []):
        if muestra.get("estado") != "elegible":
            continue
        grupo = grupos_por_id.get(muestra.get("grupo_id"))
        if not grupo or grupo.get("particion") != args.particion:
            continue
        if muestra.get("variante") != variante_base:
            continue
        fila = {
            "sample_id": muestra.get("sample_id"),
            "subset": muestra.get("subset"),
            "class_label": muestra.get("class_label", muestra.get("label_clean")),
            "variant": muestra.get("variante"),
            "keypoints_path": muestra.get("keypoints_path"),
            "metadata_path": muestra.get("metadata_path"),
            "raiz_salidas": muestra.get("raiz_salidas"),
        }
        secuencia = cargar_secuencia_desde_indice(
            fila, muestra.get("raiz_salidas"), config=config
        )
        casos.append(
            {
                "sample_id": muestra.get("sample_id"),
                "glosa_referencia": muestra.get("label_clean"),
                "video_path": muestra.get("video_path"),
                "video_sha256": muestra.get("video_sha256"),
                "subset": muestra.get("subset"),
                "variante": muestra.get("variante"),
                "origen_id": muestra.get("origen_id"),
                "secuencia": secuencia,
            }
        )
    revision = None
    if args.revision:
        revision = _leer_json(args.revision)
    elif (directorio / "revision_humana.json").is_file():
        revision = _leer_json(directorio / "revision_humana.json")
    informe = evaluar_paquete(
        paquete,
        casos,
        semilla=args.semilla,
        particiones=particiones,
        revision_humana=revision,
        exclusiones=inventario.get("exclusiones"),
        cobertura_clases=inventario.get("clases"),
        condiciones_ejecucion={"comando": "evaluar", "particion": args.particion},
        config=config,
        particion_evaluada=args.particion,
    )
    salida = Path(args.salida) if args.salida else directorio / "informe_evaluacion.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8")
    resumen = {
        "exactitud": informe["metricas"]["accuracy"],
        "indeterminados": informe["metricas"]["indeterminados"],
        "cumple_sc002": informe["cumple_sc002"],
        "bloqueos": informe["bloqueos"],
        "salida": str(salida),
    }
    print(json.dumps(resumen, ensure_ascii=False, indent=2))
    return 0


def cmd_inferir(args: argparse.Namespace) -> int:
    from .datos import cargar_configuracion, dimension_entrada_estandar
    from .importacion import cargar_secuencia_suelta
    from .inferencia import ClasificadorLocal

    config = cargar_configuracion(args.config) if args.config else None
    ruta_keypoints = Path(args.secuencia).expanduser().resolve()
    raiz = _buscar_raiz_dataset(ruta_keypoints, args.raiz)
    secuencia = cargar_secuencia_suelta(ruta_keypoints, raiz, config or {})
    clasificador = ClasificadorLocal(args.paquete, config=config)
    resultado = clasificador.clasificar(secuencia)
    print(json.dumps(resultado.model_dump(), ensure_ascii=False, indent=2))
    return 0 if resultado.estado != "invalido" else 2


def cmd_probar_video(args: argparse.Namespace) -> int:
    from .video_externo import procesar_videos_externos

    resumen = procesar_videos_externos(
        video=args.video,
        directorio_videos=args.directorio_videos,
        etiqueta=args.etiqueta,
        etiquetas_csv=args.etiquetas,
        paquete=args.paquete,
        salida=args.salida,
        sample_id=args.sample_id,
        estrategia=args.estrategia,
        inicio=args.inicio,
        fin=args.fin,
        config_dataset=args.config_dataset,
        config_clasificacion=args.config,
    )
    print(json.dumps(resumen, ensure_ascii=False, indent=2))
    fallos = resumen.get("fallidos", 0) + resumen.get("errores_inferencia", 0)
    return 1 if fallos else 0


def cmd_multiplicadores(args: argparse.Namespace) -> int:
    ruta = Path(args.ruta).expanduser().resolve()
    if (ruta / "metadata.json").is_file():
        metadata = _leer_json(ruta / "metadata.json")
    elif (ruta / "entrenamiento.json").is_file():
        metadata = _leer_json(ruta / "entrenamiento.json")
    else:
        print(f"No se encontró metadata de paquete o entrenamiento en {ruta}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "version_modelo": metadata.get("version_modelo"),
                "multiplicadores": metadata.get("multiplicadores", []),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vision_pipeline.clasificacion.cli",
        description="Clasificador local de glosas individuales desde keypoints MediaPipe",
    )
    subparsers = parser.add_subparsers(dest="comando", required=True)

    p_auditar = subparsers.add_parser("auditar", help="Auditar dataset y etiquetas")
    p_auditar.add_argument("--dataset", required=True, help="Raíz de salidas dataset_out")
    p_auditar.add_argument("--salida", required=True, help="Directorio o JSON de inventario")
    p_auditar.add_argument("--raiz-originales", action="append", default=None)
    p_auditar.add_argument("--raiz-manifiestos", action="append", default=None)
    p_auditar.add_argument("--config", default=None)
    p_auditar.add_argument("--max-muestras", type=int, default=None)
    p_auditar.set_defaults(func=cmd_auditar)

    p_particionar = subparsers.add_parser("particionar", help="Particionar grupos por clase")
    p_particionar.add_argument("--inventario", required=True)
    p_particionar.add_argument("--semilla", type=int, default=42)
    p_particionar.add_argument("--salida", default=None)
    p_particionar.add_argument("--config", default=None)
    p_particionar.set_defaults(func=cmd_particionar)

    p_entrenar = subparsers.add_parser("entrenar", help="Entrenar el clasificador")
    p_entrenar.add_argument("--datos", required=True, help="Directorio con inventario y particiones")
    p_entrenar.add_argument("--config", default=None)
    p_entrenar.add_argument("--version", default="glosas-1")
    p_entrenar.add_argument("--epocas", type=int, default=None)
    p_entrenar.add_argument("--modo", choices=["puntos", "regiones"], default=None)
    p_entrenar.add_argument("--salida", default=None)
    p_entrenar.set_defaults(func=cmd_entrenar)

    p_exportar = subparsers.add_parser("exportar", help="Exportar paquete TFLite")
    p_exportar.add_argument("--modelo", required=True, help="Directorio del modelo entrenado")
    p_exportar.add_argument("--salida", default=None)
    p_exportar.add_argument("--modo", choices=["puntos", "regiones"], default=None)
    p_exportar.set_defaults(func=cmd_exportar)

    p_evaluar = subparsers.add_parser("evaluar", help="Evaluar paquete sobre partición reservada")
    p_evaluar.add_argument("--paquete", required=True)
    p_evaluar.add_argument("--particion", default="prueba")
    p_evaluar.add_argument("--datos", default=None)
    p_evaluar.add_argument("--revision", default=None)
    p_evaluar.add_argument("--salida", default=None)
    p_evaluar.add_argument("--semilla", type=int, default=42)
    p_evaluar.add_argument("--config", default=None)
    p_evaluar.set_defaults(func=cmd_evaluar)

    p_inferir = subparsers.add_parser("inferir", help="Inferir glosa de una secuencia")
    p_inferir.add_argument("--paquete", required=True)
    p_inferir.add_argument("--secuencia", required=True)
    p_inferir.add_argument("--raiz", default=None)
    p_inferir.add_argument("--config", default=None)
    p_inferir.set_defaults(func=cmd_inferir)

    p_probar = subparsers.add_parser(
        "probar-video",
        help="Procesa un video externo (por defecto en test_videos) hasta inferencia",
    )
    p_probar.add_argument(
        "--video",
        default=None,
        help="Video o nombre dentro de test_videos; si falta, procesa todos los .mp4",
    )
    p_probar.add_argument(
        "--directorio-videos",
        default=None,
        help="Carpeta de videos de prueba (por defecto test_videos en la raíz)",
    )
    p_probar.add_argument("--etiqueta", default=None, help="Glosa esperada del video")
    p_probar.add_argument(
        "--etiquetas",
        default=None,
        help="CSV video,etiqueta para lotes (por defecto <directorio>/etiquetas.csv)",
    )
    p_probar.add_argument(
        "--paquete", default=None, help="Paquete TFLite (por defecto out/glosas/paquete)"
    )
    p_probar.add_argument(
        "--salida",
        default=None,
        help="Directorio de salida (por defecto out/videos_externos)",
    )
    p_probar.add_argument("--sample-id", default=None)
    p_probar.add_argument(
        "--estrategia", choices=["uniform", "motion", "quality", "histogram"], default="uniform"
    )
    p_probar.add_argument(
        "--inicio", type=float, default=None, help="Segundo inicial del segmento a muestrear"
    )
    p_probar.add_argument(
        "--fin", type=float, default=None, help="Segundo final (exclusivo) del segmento"
    )
    p_probar.add_argument(
        "--config", default=None, help="Configuración del clasificador (JSON)"
    )
    p_probar.add_argument(
        "--config-dataset", default=None, help="Configuración del dataset (JSON)"
    )
    p_probar.set_defaults(func=cmd_probar_video)

    p_multiplicadores = subparsers.add_parser(
        "multiplicadores", help="Consultar unidades, secciones y multiplicadores"
    )
    p_multiplicadores.add_argument("--ruta", required=True, help="Paquete o directorio de modelo")
    p_multiplicadores.set_defaults(func=cmd_multiplicadores)
    return parser


def main(argv: list[str] | None = None) -> int:
    from .datos import ErrorClasificacion

    parser = construir_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ErrorClasificacion, FileNotFoundError) as error:
        print(f"Error recuperable: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
