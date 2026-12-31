"""CLI de ``modelo-lstm``: train, evaluate, predict, export-tflite y validate-glossary."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

from .config import TrainConfig
from .glossary import GlossaryError, load_glossary, validate_against_classes
from .model import model_output_dim

logger = logging.getLogger("modelo_lstm")

EXIT_OK = 0
EXIT_INVALID = 2
EXIT_RUNTIME = 3


def _load_train_config(args: argparse.Namespace) -> TrainConfig:
    if args.config and Path(args.config).is_file():
        config = TrainConfig.from_file(args.config)
    else:
        config = TrainConfig()

    overrides: dict[str, object] = {}
    for field in (
        "dataset_root",
        "variant",
        "seed",
        "epochs",
        "batch_size",
        "max_frames",
        "learning_rate",
        "k_folds",
        "solo_pliegue",
        "output_dir",
        "run_name",
        "class_weight",
        "glossary_snapshots",
    ):
        value = getattr(args, field, None)
        if value is not None:
            overrides[field] = value
    if getattr(args, "subsets", None):
        overrides["subsets"] = [item.strip() for item in args.subsets.split(",") if item.strip()]
    if getattr(args, "image_size", None) is not None:
        lado = int(args.image_size)
        overrides["image_size"] = (lado, lado)

    modelo_overrides: dict[str, object] = {}
    if getattr(args, "backbone_weights", None) is not None:
        raw = str(args.backbone_weights).strip().lower()
        modelo_overrides["backbone_weights"] = None if raw in ("none", "null", "") else raw
    if getattr(args, "backbone_trainable_layers", None) is not None:
        modelo_overrides["backbone_trainable_layers"] = int(args.backbone_trainable_layers)
    if modelo_overrides:
        overrides["modelo"] = config.modelo.model_copy(update=modelo_overrides)

    kp_overrides: dict[str, object] = {}
    if getattr(args, "forward_fill", None) is not None:
        kp_overrides["forward_fill"] = bool(args.forward_fill)
    if getattr(args, "umbral_confianza", None) is not None:
        kp_overrides["umbral_confianza"] = float(args.umbral_confianza)
    if kp_overrides:
        overrides["keypoints"] = config.keypoints.model_copy(update=kp_overrides)

    exp_overrides: dict[str, object] = {}
    if getattr(args, "exportar_tflite", None) is not None:
        exp_overrides["exportar_tflite_al_finalizar"] = bool(args.exportar_tflite)
    if getattr(args, "tflite_cuantizacion", None) is not None:
        exp_overrides["tflite_cuantizacion"] = str(args.tflite_cuantizacion)
    if exp_overrides:
        overrides["exportacion"] = config.exportacion.model_copy(update=exp_overrides)

    aug_overrides: dict[str, object] = {}
    if getattr(args, "objetivo_por_clase", None) is not None:
        aug_overrides["objetivo_por_clase"] = args.objetivo_por_clase
    if getattr(args, "max_transformaciones", None) is not None:
        aug_overrides["max_transformaciones"] = args.max_transformaciones
    if aug_overrides:
        overrides["aumentacion"] = config.aumentacion.model_copy(update=aug_overrides)

    if getattr(args, "limite_cache_mb", None) is not None:
        overrides["cache"] = config.cache.model_copy(
            update={"limite_memoria_mb": args.limite_cache_mb}
        )

    if not overrides:
        return config
    payload = config.model_dump()
    for key, val in overrides.items():
        if hasattr(val, "model_dump"):
            payload[key] = val.model_dump()
        else:
            payload[key] = val
    return TrainConfig.model_validate(payload)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modelo-lstm",
        description="Modelo bi-stream MobileNetV3Small + Keypoints + LSTM para interpretación LSEC.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Entrena el modelo bi-stream y genera el glosario.")
    train.add_argument("--config", default="configs/train.json")
    train.add_argument("--dataset-root", dest="dataset_root")
    train.add_argument(
        "--variant",
        help="Variante de extracción/aumentación ('all' para todas, o nombre/lista separada por comas).",
    )
    train.add_argument("--subsets")
    train.add_argument("--seed", type=int)
    train.add_argument("--epochs", type=int)
    train.add_argument("--batch-size", dest="batch_size", type=int)
    train.add_argument("--max-frames", dest="max_frames", type=int)
    train.add_argument("--image-size", dest="image_size", type=int)
    train.add_argument("--learning-rate", dest="learning_rate", type=float)
    train.add_argument("--k-folds", dest="k_folds", type=int)
    train.add_argument("--solo-pliegue", dest="solo_pliegue", type=int)
    train.add_argument(
        "--backbone-weights",
        dest="backbone_weights",
        help="Pesos de MobileNetV3Small ('imagenet' o 'none').",
    )
    train.add_argument("--backbone-trainable-layers", dest="backbone_trainable_layers", type=int)
    train.add_argument(
        "--forward-fill",
        dest="forward_fill",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Activa o desactiva forward_fill en la preparación de keypoints.",
    )
    train.add_argument("--umbral-confianza", dest="umbral_confianza", type=float)
    train.add_argument(
        "--exportar-tflite",
        dest="exportar_tflite",
        action="store_true",
        default=None,
        help="Exporta y valida automáticamente el mejor modelo a .tflite al finalizar.",
    )
    train.add_argument(
        "--tflite-cuantizacion",
        dest="tflite_cuantizacion",
        choices=["fp16", "fp32", "dynamic"],
    )
    train.add_argument("--objetivo-por-clase", dest="objetivo_por_clase", type=int)
    train.add_argument("--max-transformaciones", dest="max_transformaciones", type=int)
    train.add_argument("--limite-cache-mb", dest="limite_cache_mb", type=int)
    train.add_argument("--output-dir", dest="output_dir")
    train.add_argument("--run-name", dest="run_name")
    train.add_argument(
        "--glossary-snapshots", dest="glossary_snapshots", action="store_true", default=None
    )
    train.add_argument("--dry-run", dest="dry_run", action="store_true")

    evaluate = subparsers.add_parser(
        "evaluate", help="Evalúa clasificación extendida, BLEU y gráficos."
    )
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--run-dir", dest="run_dir", required=True)
    evaluate.add_argument("--dataset-root", dest="dataset_root")
    evaluate.add_argument(
        "--variant",
        help="Variante de extracción/aumentación ('all' para todas, o nombre/lista separada por comas).",
    )
    evaluate.add_argument("--config", default="configs/train.json")
    evaluate.add_argument("--split", choices=["auto", "oof", "val", "test"], default="auto")
    evaluate.add_argument("--contexts")
    evaluate.add_argument("--output")

    predict = subparsers.add_parser(
        "predict", help="Predice una muestra individual (.keras o .tflite)."
    )
    predict.add_argument("--model", required=True)
    predict.add_argument("--glossary", required=True)
    predict.add_argument("--sample", required=True)
    predict.add_argument("--dataset-root", dest="dataset_root")
    predict.add_argument("--config", default="configs/train.json")
    predict.add_argument(
        "--variant",
        default="all",
        help="Variante a cargar ('all' para detectar automáticamente o nombre explícito).",
    )

    export_cmd = subparsers.add_parser(
        "export-tflite",
        help="Exporta y valida un modelo .keras bi-stream a .tflite para respaldo local móvil.",
    )
    export_cmd.add_argument("--model", required=True)
    export_cmd.add_argument("--output", required=True)
    export_cmd.add_argument(
        "--cuantizacion",
        choices=["fp16", "fp32", "dynamic"],
        default=None,
    )
    export_cmd.add_argument("--tolerancia", type=float, default=None)
    export_cmd.add_argument("--dataset-root", dest="dataset_root")
    export_cmd.add_argument("--config", default="configs/train.json")

    validate = subparsers.add_parser(
        "validate-glossary", help="Valida el glosario contra las clases del modelo."
    )
    validate.add_argument("--model", required=True)
    validate.add_argument("--glossary", required=True)

    aug_test = subparsers.add_parser(
        "augmentation-tester",
        help="Genera variantes aumentadas y plots de keypoints sobre el mejor frame de un video.",
    )
    from .augmentation_tester import agregar_argumentos_cli

    agregar_argumentos_cli(aug_test)

    return parser


def _cmd_train(args: argparse.Namespace) -> int:
    from .train import train

    config = _load_train_config(args)
    summary = train(config, dry_run=args.dry_run)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return EXIT_OK


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluate import evaluate

    config = _load_train_config(args)
    metrics = evaluate(
        model_path=Path(args.model),
        run_dir=Path(args.run_dir),
        config=config,
        split=args.split,
        contexts_path=Path(args.contexts) if args.contexts else None,
        output=Path(args.output) if args.output else None,
    )
    print(
        json.dumps(
            {
                "accuracy": metrics["classification"]["accuracy"],
                "f1_macro": metrics["classification"]["f1_macro"],
                "bleu_1": metrics["bleu"]["corpus"]["bleu_1"],
                "bleu_4": metrics["bleu"]["corpus"]["bleu_4"],
                "graficos": metrics.get("graficos", []),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return EXIT_OK


def _cmd_predict(args: argparse.Namespace) -> int:
    from .predict import predict_sample

    config = _load_train_config(args)
    result = predict_sample(
        model_path=Path(args.model),
        glossary_path=Path(args.glossary),
        sample_path=Path(args.sample),
        config=config,
        variant=args.variant,
        dataset_root=Path(args.dataset_root) if args.dataset_root else None,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return EXIT_OK


def _cmd_export_tflite(args: argparse.Namespace) -> int:
    from .export import exportar_tflite

    config = _load_train_config(args)
    cuant = args.cuantizacion or config.exportacion.tflite_cuantizacion
    tol = (
        float(args.tolerancia)
        if args.tolerancia is not None
        else config.exportacion.tolerancia_probabilidad
    )
    resumen = exportar_tflite(
        model_path=Path(args.model),
        output_path=Path(args.output),
        cuantizacion=cuant,
        tolerancia_probabilidad=tol,
        config=config,
    )
    print(json.dumps(resumen, ensure_ascii=False, indent=2))
    return EXIT_OK


def _classes_from_model(model_path: Path) -> int:
    import keras

    model = keras.models.load_model(model_path, compile=False)
    return model_output_dim(model)


def _cmd_validate_glossary(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"Error: no existe el modelo {model_path}", file=sys.stderr)
        return EXIT_INVALID
    glossary = load_glossary(Path(args.glossary))
    validate_against_classes(glossary, [word.name for word in glossary.words])
    n_outputs = _classes_from_model(model_path)
    if n_outputs != len(glossary.words):
        raise GlossaryError(
            f"el modelo tiene {n_outputs} salidas y el glosario {len(glossary.words)} palabras"
        )
    print(f"Glosario válido: {len(glossary.words)} palabras")
    return EXIT_OK


def _cmd_augmentation_tester(args: argparse.Namespace) -> int:
    from .augmentation_tester import construir_config_desde_args, ejecutar_prueba_aumentacion

    config = construir_config_desde_args(args)
    resumen = ejecutar_prueba_aumentacion(config)
    output_dir = (
        Path(config.output_dir)
        if config.output_dir is not None
        else Path("out") / "augmentation_tester" / resumen.sample_id
    )
    print(
        json.dumps(
            {
                "sample_id": resumen.sample_id,
                "frame_seleccionado": resumen.frame_seleccionado.frame_index,
                "puntaje_confianza": resumen.frame_seleccionado.puntaje_confianza,
                "output_dir": str(output_dir),
                "resumen_path": str(output_dir / "resumen_aumentacion.json"),
                "variantes": len(resumen.variantes),
                "plots_keypoints": sum(
                    1 for v in resumen.variantes if v.ruta_plot_keypoints is not None
                ),
                "duracion_seg": resumen.duracion_seg,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)

    handlers = {
        "train": _cmd_train,
        "evaluate": _cmd_evaluate,
        "predict": _cmd_predict,
        "export-tflite": _cmd_export_tflite,
        "validate-glossary": _cmd_validate_glossary,
        "augmentation-tester": _cmd_augmentation_tester,
    }
    try:
        return handlers[args.command](args)
    except (FileNotFoundError, ValueError, GlossaryError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_INVALID
    except Exception as exc:  # noqa: BLE001 - se reporta como fallo de ejecución
        logger.exception("Fallo la ejecución")
        print(f"Error de ejecución: {exc}", file=sys.stderr)
        return EXIT_RUNTIME


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
