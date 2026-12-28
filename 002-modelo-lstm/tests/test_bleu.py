"""Pruebas del cálculo BLEU."""

from __future__ import annotations

from modelo_lstm.bleu import build_bleu_metrics, corpus_scores, sentence_scores, tokenize


class Record:
    def __init__(self, sample_id: str, class_label: str, subset: str = "lexical_level") -> None:
        self.sample_id = sample_id
        self.class_label = class_label
        self.subset = subset
        self.context_id = None


def test_tokenize_normalizes() -> None:
    assert tokenize("Comprar_Comida") == ["comprar", "comida"]
    assert tokenize("pedir-ayuda") == ["pedir", "ayuda"]
    assert tokenize("  ") == []


def test_sentence_scores_perfect() -> None:
    scores = sentence_scores("comprar_comida", "comprar_comida")
    assert set(scores) == {"bleu_1", "bleu_2", "bleu_3", "bleu_4"}
    assert scores["bleu_1"] == 1.0
    assert all(0.0 <= value <= 1.0 for value in scores.values())


def test_sentence_scores_mismatch_lower() -> None:
    perfect = sentence_scores("comprar_comida", "comprar_comida")
    wrong = sentence_scores("comprar_comida", "pedir_ayuda")
    assert wrong["bleu_1"] <= perfect["bleu_1"]


def test_corpus_scores_empty() -> None:
    scores = corpus_scores([], [])
    assert scores["bleu_1"] == 0.0


def test_build_bleu_metrics_per_sample_and_context() -> None:
    records = [
        Record("s1", "comprar_comida"),
        Record("s2", "pedir_ayuda"),
        Record("s3", "manzana_roja", subset="fruits_subset"),
    ]
    predictions = {
        "s1": "comprar_comida",
        "s2": "comprar_comida",
        "s3": "manzana_roja",
    }
    result = build_bleu_metrics(records, predictions)
    assert len(result["per_sample"]) == 3
    assert result["smoothing"] == "method4"
    assert result["tokenizer"] == "class_label_lowercase_underscore_to_space"
    contexts = {item["context_id"] for item in result["per_context"]}
    assert contexts == {"lexical_level", "fruits_subset"}
    assert all(item["context_source"] == "subset" for item in result["per_context"])
    assert set(result["per_class_bleu"]) == {"comprar_comida", "pedir_ayuda", "manzana_roja"}
    assert 0.0 <= result["corpus"]["bleu_1"] <= 1.0


def test_build_bleu_metrics_with_contexts_json() -> None:
    records = [Record("s1", "comprar_comida"), Record("s2", "pedir_ayuda")]
    predictions = {"s1": "comprar_comida", "s2": "comprar_comida"}
    result = build_bleu_metrics(records, predictions, contexts={"s1": "compras", "s2": "compras"})
    assert len(result["per_context"]) == 1
    assert result["per_context"][0]["context_id"] == "compras"
    assert result["per_context"][0]["context_source"] == "contexts_json"
