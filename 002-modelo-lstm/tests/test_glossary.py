"""Pruebas del glosario JSON."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from modelo_lstm.glossary import (
    GlossaryDocument,
    GlossaryEntry,
    GlossaryError,
    build_glossary,
    load_glossary,
    save_glossary,
    update_values,
    validate_against_classes,
    values_from_model,
)


class _Layer:
    def __init__(self, weights: list[np.ndarray]) -> None:
        self._weights = weights

    def get_weights(self) -> list[np.ndarray]:
        return self._weights


class _Model:
    def __init__(self, weights: list[np.ndarray]) -> None:
        self.layers = [_Layer(weights)]


def test_values_from_model_uses_bias() -> None:
    model = _Model([np.zeros((2, 2)), np.array([0.5, -0.25])])
    values = values_from_model(model)
    assert values.tolist() == [0.5, -0.25]


def test_values_from_model_falls_back_to_kernel_norm() -> None:
    model = _Model([np.array([[3.0, 4.0], [0.0, 2.0]])])
    values = values_from_model(model)
    assert values.tolist() == [5.0, 2.0]


def test_build_glossary_sorted_and_zeroed() -> None:
    glossary = build_glossary(["pedir_ayuda", "comprar_comida"], checkpoint="best_model.keras")
    assert [word.name for word in glossary.words] == ["comprar_comida", "pedir_ayuda"]
    assert [word.index for word in glossary.words] == [0, 1]
    assert all(word.value == 0.0 for word in glossary.words)


def test_update_values() -> None:
    glossary = build_glossary(["a", "b"])
    updated = update_values(glossary, np.array([0.5, -1.5]), "best_model.keras")
    assert updated.words[0].value == 0.5
    assert updated.words[1].value == -1.5
    assert updated.checkpoint == "best_model.keras"


def test_update_values_wrong_length() -> None:
    glossary = build_glossary(["a", "b"])
    with pytest.raises(GlossaryError):
        update_values(glossary, [1.0], "x")


def test_duplicate_names_rejected() -> None:
    with pytest.raises(ValidationError):
        GlossaryDocument(
            updated_at="2026-01-01T00:00:00Z",
            checkpoint="x",
            words=[
                GlossaryEntry(index=0, name="a", value=0.0),
                GlossaryEntry(index=1, name="a", value=0.0),
            ],
        )


def test_non_contiguous_indices_rejected() -> None:
    with pytest.raises(ValidationError):
        GlossaryDocument(
            updated_at="2026-01-01T00:00:00Z",
            checkpoint="x",
            words=[GlossaryEntry(index=2, name="a", value=0.0)],
        )


def test_non_finite_value_rejected() -> None:
    with pytest.raises(ValidationError):
        GlossaryEntry(index=0, name="a", value=float("nan"))


def test_validate_against_classes() -> None:
    glossary = build_glossary(["a", "b"])
    validate_against_classes(glossary, ["a", "b"])
    with pytest.raises(GlossaryError):
        validate_against_classes(glossary, ["a", "b", "c"])


def test_save_and_load(tmp_path: Path) -> None:
    glossary = update_values(build_glossary(["a", "b"]), [0.1, 0.2], "best_model.keras")
    path = tmp_path / "glosario.json"
    save_glossary(path, glossary)
    loaded = load_glossary(path)
    assert loaded.words[1].value == 0.2
    assert loaded.value_source == "final_dense_bias"


def test_glossary_schema_shape() -> None:
    payload = build_glossary(["a"]).model_dump(mode="json")
    assert set(payload) == {"schema_version", "updated_at", "value_source", "checkpoint", "words"}
    assert payload["schema_version"] == "1.0"
