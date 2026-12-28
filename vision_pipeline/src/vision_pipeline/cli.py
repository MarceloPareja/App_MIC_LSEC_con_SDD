"""CLI: mediapipe-tester, validate-config, build-dataset, inspect-dataset, flujos y etapas."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger("vision_pipeline")


def _validate(args: argparse.Namespace) -> int:
    return _validate_dataset(args)


EXPECTED_FILTER_ORDER = ["gaussian", "saturation", "grayscale", "focus"]


def _validate_dataset(args: argparse.Namespace) -> int:
    from .dataset.config import load_dataset_config
    from .filters import create_filter
    from .render import load_skeleton_config

    config = load_dataset_config(args.config)
    for filter_config in config.filters:
        if filter_config.enabled:
            create_filter(filter_config)
    names = config.filter_names
    if names != EXPECTED_FILTER_ORDER:
        raise ValueError(
            "El orden de filtros debe ser "
            f"{' -> '.join(EXPECTED_FILTER_ORDER)} (actual: {' -> '.join(names)})"
        )
    ruta_esqueleto = Path(getattr(args, "esqueleto", "config/skeleton/holistic_lsec.json"))
    if ruta_esqueleto.is_file():
        esqueleto = load_skeleton_config(ruta_esqueleto)
        if esqueleto.source != "holistic":
            raise ValueError(
                "El esqueleto configurado debe ser compatible con 'holistic' "
                f"(actual: {esqueleto.source!r})"
            )
    print("Configuración de dataset válida.")
    print(f"  target_frames={config.sampling.target_frames} (mínimo 10)")
    print(f"  estrategias={','.join(config.sampling.strategies)}")
    print(f"  landmarks.model={config.landmarks.model}")
    print(f"  filtros={','.join(names)}")
    return 0


def _csv_list(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _build_dataset(args: argparse.Namespace) -> int:
    from .dataset.builder import DatasetBuilder
    from .dataset.config import load_dataset_config

    config = load_dataset_config(args.config)
    builder = DatasetBuilder(config)
    result = builder.build(
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        subsets=_csv_list(args.subsets),
        sample_ids=args.sample_id or None,
        strategies=_csv_list(args.strategy),
        max_videos=args.max_videos,
        limit_frames=args.limit_frames,
        force=args.force,
        dry_run=args.dry_run,
        ignore_audio=args.ignore_audio,
    )
    payload = {
        "counts": result.counts,
        "dry_run": result.dry_run,
        "skipped": result.skipped,
        "summary": result.summary.model_dump(mode="json"),
        "index": str(result.index_path) if result.index_path else None,
        "summary_path": str(result.summary_path) if result.summary_path else None,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _inspect_dataset(args: argparse.Namespace) -> int:
    from .dataset.inspect import inspect_dataset

    result = inspect_dataset(args.root, schema_dir=args.schema_dir)
    payload = {
        "ok": result.ok,
        "root": str(result.root),
        "checked_variants": result.checked_variants,
        "errors": result.errors,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Variantes revisadas: {result.checked_variants}")
        if result.ok:
            print("Dataset válido.")
        else:
            print(f"Hallazgos: {len(result.errors)}")
            for error in result.errors:
                print(f"  - {error}")
    return 0 if result.ok else 1


def _flujo_entrenamiento(args: argparse.Namespace) -> int:
    from .flujos.flujo_entrenamiento import ejecutar_flujo_entrenamiento

    resumen = ejecutar_flujo_entrenamiento(args.config)
    print(json.dumps(resumen, ensure_ascii=False, indent=2, default=str))
    return 0


def _flujo_procesamiento(args: argparse.Namespace) -> int:
    from .flujos.comun import ErrorProcesamiento, validar_ruta_salida
    from .flujos.flujo_procesamiento import procesar_stream, procesar_video

    base = Path.cwd().resolve()
    if args.video is not None:
        resultado = procesar_video(
            args.paquete,
            args.video,
            config=args.config,
            base_dir=base,
            inicio=args.inicio,
            fin=args.fin,
        )
        if args.salida:
            salida = Path(args.salida).expanduser()
            if salida.suffix.lower() == ".json":
                destino = validar_ruta_salida(
                    salida, base_dir=base, descripcion="salida"
                )
                destino.parent.mkdir(parents=True, exist_ok=True)
                destino.write_text(
                    json.dumps(resultado, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            else:
                directorio = validar_ruta_salida(
                    salida, base_dir=base, descripcion="salida"
                )
                directorio.mkdir(parents=True, exist_ok=True)
                (directorio / "resultado.json").write_text(
                    json.dumps(resultado, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            print(json.dumps(resultado, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(resultado, ensure_ascii=False, indent=2))
        return 0
    ventanas = procesar_stream(
        args.paquete,
        args.stream,
        config=args.config,
        base_dir=base,
        max_ventanas=args.max_ventanas,
    )
    lineas = [json.dumps(v, ensure_ascii=False) for v in ventanas]
    if args.salida:
        salida = Path(args.salida).expanduser()
        if salida.suffix.lower() == ".jsonl":
            destino = validar_ruta_salida(
                salida, base_dir=base, descripcion="salida"
            )
            destino.parent.mkdir(parents=True, exist_ok=True)
        else:
            directorio = validar_ruta_salida(
                salida, base_dir=base, descripcion="salida"
            )
            directorio.mkdir(parents=True, exist_ok=True)
            destino = directorio / "resultados.jsonl"
        destino.write_text("\n".join(lineas) + ("\n" if lineas else ""), encoding="utf-8")
    for linea in lineas:
        print(linea)
    return 0


def _etapa(args: argparse.Namespace) -> int:
    from .etapas.configuracion import cargar_config_etapas

    config = cargar_config_etapas(args.config)
    base_dir = args.base_dir
    comando = args.etapa
    if comando == "extraer":
        from .etapas.preprocesamiento import ejecutar_preprocesamiento

        resultado = ejecutar_preprocesamiento(
            config, base_dir=base_dir, config_path=args.config
        )
    elif comando == "aumentar":
        from .etapas.aumentacion import ejecutar_aumentacion

        resultado = ejecutar_aumentacion(
            config, base_dir=base_dir, config_path=args.config
        )
    elif comando == "entrenar":
        from .etapas.entrenamiento import ejecutar_entrenamiento

        resultado = ejecutar_entrenamiento(
            config, base_dir=base_dir, config_path=args.config
        )
    elif comando == "inferir":
        from .etapas.inferencia import ejecutar_inferencia

        resultado = ejecutar_inferencia(
            config,
            base_dir=base_dir,
            config_path=args.config,
            videos=[args.video] if args.video else None,
        )
    else:  # pragma: no cover - argparse restringe las opciones
        raise ValueError(f"Etapa desconocida: {comando!r}")
    print(json.dumps(resultado, ensure_ascii=False, indent=2, default=str))
    return 0


def _mediapipe_tester(args: argparse.Namespace) -> int:
    from .mediapipe_tester import SolicitudPruebaMediapipe, ejecutar_mediapipe_tester

    es_camara = args.camara is not None
    solicitud = SolicitudPruebaMediapipe(
        modo="camara" if es_camara else "video",
        indice_camara=args.camara if es_camara else None,
        ruta_video=Path(args.video) if args.video is not None else None,
        ruta_config=Path(args.config),
        ruta_esqueleto=Path(args.esqueleto),
        ruta_salida=Path(args.salida) if args.salida is not None else None,
        max_fotogramas=args.max_fotogramas,
    )
    resultado = ejecutar_mediapipe_tester(solicitud)
    print(json.dumps(resultado.model_dump(mode="json"), ensure_ascii=False, indent=2))
    print(resultado.resumen_legible())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vision-pipeline",
        description="Pipeline de video: blur gaussiano, MediaPipe y esqueleto JSON.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser(
        "validate-config", help="Valida el JSON de configuración del dataset y el esqueleto"
    )
    validate_parser.add_argument("--config", default="config/dataset.json")
    validate_parser.add_argument(
        "--esqueleto",
        default="config/skeleton/holistic_lsec.json",
        help="Ruta al JSON de definición de esqueleto Holistic",
    )
    validate_parser.set_defaults(handler=_validate)

    build_parser = subparsers.add_parser(
        "build-dataset", help="Construye el dataset de entrenamiento a nivel de glosa"
    )
    build_parser.add_argument("--config", default="config/dataset.json")
    build_parser.add_argument("--dataset-root", default=None)
    build_parser.add_argument("--output-root", default=None)
    build_parser.add_argument("--subsets", default=None)
    build_parser.add_argument("--sample-id", action="append", default=None)
    build_parser.add_argument("--strategy", default=None)
    build_parser.add_argument("--max-videos", type=int, default=None)
    build_parser.add_argument("--limit-frames", type=int, default=None)
    build_parser.add_argument("--force", action="store_true")
    build_parser.add_argument("--dry-run", action="store_true")
    build_parser.add_argument("--ignore-audio", action="store_true")
    build_parser.set_defaults(handler=_build_dataset)

    inspect_parser = subparsers.add_parser(
        "inspect-dataset", help="Valida un dataset generado contra los contratos"
    )
    inspect_parser.add_argument("--root", required=True)
    inspect_parser.add_argument("--schema-dir", default=None)
    inspect_parser.add_argument("--json", action="store_true")
    inspect_parser.set_defaults(handler=_inspect_dataset)

    flujo_entrenamiento_parser = subparsers.add_parser(
        "flujo-entrenamiento",
        help="Entrena, exporta y evalúa el clasificador con configuración versionada",
    )
    flujo_entrenamiento_parser.add_argument(
        "--config",
        default="config/flujo_entrenamiento.json",
        help="Ruta a flujo_entrenamiento.json",
    )
    flujo_entrenamiento_parser.set_defaults(handler=_flujo_entrenamiento)

    flujo_procesamiento_parser = subparsers.add_parser(
        "flujo-procesamiento",
        help="Procesa un video grabado o stream con un paquete entrenado",
    )
    flujo_procesamiento_parser.add_argument(
        "--config",
        default="config/flujo_procesamiento.json",
        help="Ruta a flujo_procesamiento.json",
    )
    flujo_procesamiento_parser.add_argument(
        "--paquete", required=True, help="Directorio del paquete TFLite entrenado"
    )
    entrada = flujo_procesamiento_parser.add_mutually_exclusive_group(required=True)
    entrada.add_argument("--video", default=None, help="Video grabado a procesar")
    entrada.add_argument(
        "--stream", default=None, help="Archivo, URL o índice de cámara del stream"
    )
    flujo_procesamiento_parser.add_argument(
        "--inicio", type=float, default=None, help="Inicio del segmento en segundos"
    )
    flujo_procesamiento_parser.add_argument(
        "--fin", type=float, default=None, help="Fin del segmento en segundos"
    )
    flujo_procesamiento_parser.add_argument(
        "--max-ventanas",
        type=int,
        default=None,
        help="Máximo de ventanas a emitir en stream",
    )
    flujo_procesamiento_parser.add_argument(
        "--salida", default=None, help="Archivo JSON/JSONL o directorio de salida"
    )
    flujo_procesamiento_parser.set_defaults(handler=_flujo_procesamiento)

    etapa_parser = subparsers.add_parser(
        "etapa",
        help="Ejecuta una de las cuatro etapas del pipeline local (008)",
    )
    etapa_parser.add_argument("--config", default="config/etapas.json")
    etapa_parser.add_argument(
        "--base-dir",
        default=None,
        help="Directorio base para resolver rutas relativas (por defecto cwd)",
    )
    etapa_subparsers = etapa_parser.add_subparsers(dest="etapa", required=True)
    for nombre, ayuda in (
        ("extraer", "Preprocesa videos y extrae frames/keypoints en dataset_out"),
        ("aumentar", "Aumenta y particiona dataset_out en dataset_augmented"),
        ("entrenar", "Entrena y exporta el clasificador en out/entrenamiento"),
        ("inferir", "Ejecuta inferencia local en out/inferencia"),
    ):
        sub = etapa_subparsers.add_parser(nombre, help=ayuda)
        sub.add_argument("--config", default=argparse.SUPPRESS)
        sub.add_argument("--base-dir", default=argparse.SUPPRESS)
        if nombre == "inferir":
            sub.add_argument(
                "--video",
                default=None,
                help="Video externo a inferir",
            )
    etapa_parser.set_defaults(handler=_etapa)

    tester_parser = subparsers.add_parser(
        "mediapipe-tester",
        help="Observa la extracción de keypoints Holistic en video grabado o cámara en vivo",
    )
    tester_entrada = tester_parser.add_mutually_exclusive_group(required=True)
    tester_entrada.add_argument(
        "--video",
        default=None,
        help="Ruta al archivo de video grabado a procesar",
    )
    tester_entrada.add_argument(
        "--camara",
        nargs="?",
        const=0,
        type=int,
        default=None,
        help="Activa el modo cámara en vivo con el índice indicado (0 por defecto)",
    )
    tester_parser.add_argument(
        "--config",
        default="config/dataset.json",
        help="Ruta a la configuración del dataset (por defecto config/dataset.json)",
    )
    tester_parser.add_argument(
        "--esqueleto",
        default="config/skeleton/holistic_lsec.json",
        help="Ruta al JSON de definición de esqueleto Holistic",
    )
    tester_parser.add_argument(
        "--salida",
        default=None,
        help="Ruta de salida del video procesado (solo válida con --video)",
    )
    tester_parser.add_argument(
        "--max-fotogramas",
        type=int,
        default=None,
        help="Límite máximo de fotogramas a procesar",
    )
    tester_parser.set_defaults(handler=_mediapipe_tester)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        logger.warning("Interrumpido por el usuario.")
        return 130
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 2
    except Exception as exc:  # noqa: BLE001 - errores de contrato recuperables
        if type(exc).__name__.startswith("Error"):
            logger.error("%s", exc)
            return 2
        raise


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
