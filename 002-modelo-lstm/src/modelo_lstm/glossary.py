"""Glosario JSON con el valor aprendido por palabra."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class GlossaryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    name: str = Field(min_length=1)
    value: float

    @field_validator("value")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("value debe ser finito")
        return float(value)


class GlossaryDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    updated_at: str
    value_source: Literal["final_dense_bias"] = "final_dense_bias"
    checkpoint: str
    words: list[GlossaryEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_words(self) -> GlossaryDocument:
        indices = [word.index for word in self.words]
        names = [word.name for word in self.words]
        if indices != list(range(len(self.words))):
            raise ValueError("los índices del glosario deben ser contiguos desde 0")
        if len(names) != len(set(names)):
            raise ValueError("el glosario contiene nombres duplicados")
        return self


class GlossaryError(ValueError):
    """Glosario inválido o inconsistente con el modelo."""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def build_glossary(
    class_labels: list[str], checkpoint: str = "best_model.keras"
) -> GlossaryDocument:
    words = [
        GlossaryEntry(index=index, name=label, value=0.0)
        for index, label in enumerate(sorted(set(class_labels)))
    ]
    return GlossaryDocument(updated_at=now_iso(), checkpoint=checkpoint, words=words)


def validate_against_classes(document: GlossaryDocument, class_labels: list[str]) -> None:
    expected = sorted(set(class_labels))
    names = [word.name for word in document.words]
    if names != expected:
        missing = sorted(set(expected) - set(names))
        extra = sorted(set(names) - set(expected))
        raise GlossaryError(
            f"glosario inconsistente con las clases; faltan={missing} sobran={extra}"
        )
    for word in document.words:
        if not math.isfinite(word.value):
            raise GlossaryError(f"valor no finito para {word.name}")


def update_values(
    document: GlossaryDocument,
    values: np.ndarray | list[float],
    checkpoint: str,
) -> GlossaryDocument:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.shape[0] != len(document.words):
        raise GlossaryError(
            f"se esperaban {len(document.words)} valores y llegaron {flat.shape[0]}"
        )
    words = [
        GlossaryEntry(index=word.index, name=word.name, value=float(flat[word.index]))
        for word in document.words
    ]
    return GlossaryDocument(
        updated_at=now_iso(),
        checkpoint=checkpoint,
        words=words,
    )


def values_from_model(model: object) -> np.ndarray:
    """Extrae el bias de la capa final; si no existe, usa la norma del kernel."""

    layers = getattr(model, "layers", None)
    if not layers:
        raise GlossaryError("el modelo no expone capas")
    last = layers[-1]
    weights = last.get_weights()  # type: ignore[attr-defined]
    if not weights:
        raise GlossaryError("la capa final no tiene pesos")
    if len(weights) >= 2:
        return np.asarray(weights[1], dtype=np.float64).reshape(-1)
    kernel = np.asarray(weights[0], dtype=np.float64)
    return np.linalg.norm(kernel, axis=1)


def save_glossary(path: Path, document: GlossaryDocument) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def load_glossary(path: Path) -> GlossaryDocument:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return GlossaryDocument.model_validate(payload)


def glossary_mapping(document: GlossaryDocument) -> dict[str, GlossaryEntry]:
    return {word.name: word for word in document.words}
