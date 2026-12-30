"""Predicción de una muestra individual con modelo bi-stream (.keras o .tflite)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import TrainConfig
from .dataset import load_sample
from .export import inferir_tflite
from .glossary import load_glossary, validate_against_classes
from .model import model_output_dim
from .sequences import build_sequence


def predict_sample(
    model_path: Path,
    glossary_path: Path,
    sample_path: Path | str,
    config: TrainConfig,
    variant: str = "all",
    dataset_root: Path | None = None,
) -> dict:
    model_path = Path(model_path)
    glossary_path = Path(glossary_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"No existe el modelo: {model_path}")
    if not glossary_path.is_file():
        raise FileNotFoundError(f"No existe el glosario: {glossary_path}")

    glossary = load_glossary(glossary_path)
    labels = [word.name for word in glossary.words]
    validate_against_classes(glossary, labels)

    try:
        sample = load_sample(sample_path, variant=variant, dataset_root=dataset_root)
        sequence = build_sequence(
            sample,
            config.max_frames,
            config.image_size,
            forward_fill=config.keypoints.forward_fill,
            umbral_confianza=config.keypoints.umbral_confianza,
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"Muestra inválida: {exc}") from exc

    if model_path.suffix.lower() == ".tflite":
        probabilities = inferir_tflite(model_path, sequence.frames, sequence.keypoints)[0]
        if len(probabilities) != len(labels):
            raise ValueError(
                f"El modelo produce {len(probabilities)} clases y el glosario tiene {len(labels)}"
            )
    else:
        import keras

        model = keras.models.load_model(model_path, compile=False)
        if model_output_dim(model) != len(labels):
            raise ValueError(
                f"El modelo produce {model_output_dim(model)} clases y el glosario tiene {len(labels)}"
            )
        probabilities = np.asarray(
            model.predict(sequence.como_entrada_lote(), verbose=0), dtype=np.float32
        )[0]

    order = np.argsort(probabilities)[::-1]
    top_indices = [int(index) for index in order[:3]]
    predicted_index = int(order[0])
    predicted = glossary.words[predicted_index]

    return {
        "schema_version": "1.0",
        "sample_id": sample.sample_id,
        "predicted": {
            "index": predicted_index,
            "name": predicted.name,
            "value": float(predicted.value),
        },
        "probability": float(probabilities[predicted_index]),
        "top3": [
            {
                "index": index,
                "name": glossary.words[index].name,
                "probability": float(probabilities[index]),
            }
            for index in top_indices
        ],
        "model": model_path.name,
        "glossary": glossary_path.name,
    }
