"""BLEU-1..4 por muestra, por contexto y de corpus."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable

try:
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu
except ImportError:  # pragma: no cover - se informa al usar
    SmoothingFunction = None  # type: ignore[assignment]
    corpus_bleu = None  # type: ignore[assignment]
    sentence_bleu = None  # type: ignore[assignment]

WEIGHTS = {
    "bleu_1": (1.0, 0.0, 0.0, 0.0),
    "bleu_2": (0.5, 0.5, 0.0, 0.0),
    "bleu_3": (1 / 3, 1 / 3, 1 / 3, 0.0),
    "bleu_4": (0.25, 0.25, 0.25, 0.25),
}
TOKENIZER_NAME = "class_label_lowercase_underscore_to_space"


def tokenize(text: str) -> list[str]:
    normalized = re.sub(r"[_\-]+", " ", str(text).strip().lower())
    return [token for token in normalized.split() if token]


def _require_nltk() -> None:
    if sentence_bleu is None or corpus_bleu is None or SmoothingFunction is None:
        raise ImportError("BLEU requiere nltk: pip install nltk")


def sentence_scores(reference: str, hypothesis: str) -> dict[str, float]:
    _require_nltk()
    ref_tokens = tokenize(reference)
    hyp_tokens = tokenize(hypothesis)
    if not ref_tokens or not hyp_tokens:
        return {name: 0.0 for name in WEIGHTS}
    smooth = SmoothingFunction().method4
    return {
        name: float(
            sentence_bleu([ref_tokens], hyp_tokens, weights=weights, smoothing_function=smooth)
        )
        for name, weights in WEIGHTS.items()
    }


def corpus_scores(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    _require_nltk()
    refs = [tokenize(text) for text in references]
    hyps = [tokenize(text) for text in hypotheses]
    pairs = [
        ([ref], hyp)
        for ref, hyp in zip(refs, hyps, strict=False)
        if ref and hyp
    ]
    if not pairs:
        return {name: 0.0 for name in WEIGHTS}
    smooth = SmoothingFunction().method4
    return {
        name: float(
            corpus_bleu(
                [ref for ref, _ in pairs],
                [hyp for _, hyp in pairs],
                weights=weights,
                smoothing_function=smooth,
            )
        )
        for name, weights in WEIGHTS.items()
    }


def build_bleu_metrics(
    records: Iterable[object],
    predictions: dict[str, str],
    contexts: dict[str, str] | None = None,
) -> dict:
    """Construye el bloque ``bleu`` de ``metrics.json``.

    ``records`` debe exponer ``sample_id``, ``class_label``, ``subset`` y opcionalmente
    ``context_id``.
    """

    per_sample: list[dict] = []
    grouped_refs: dict[str, list[str]] = defaultdict(list)
    grouped_hyps: dict[str, list[str]] = defaultdict(list)
    context_source = "contexts_json" if contexts else "subset"
    class_values: dict[str, list[float]] = defaultdict(list)

    for record in records:
        sample_id = str(getattr(record, "sample_id"))
        reference = str(getattr(record, "class_label"))
        hypothesis = str(predictions.get(sample_id, ""))
        scores = sentence_scores(reference, hypothesis)
        per_sample.append(
            {
                "sample_id": sample_id,
                "reference": reference,
                "hypothesis": hypothesis,
                **scores,
            }
        )
        context_id = (
            (contexts or {}).get(sample_id)
            or getattr(record, "context_id", None)
            or str(getattr(record, "subset"))
        )
        if contexts is None and getattr(record, "context_id", None) is None:
            context_source = "subset"
        grouped_refs[str(context_id)].append(reference)
        grouped_hyps[str(context_id)].append(hypothesis)
        class_values[reference].append(scores["bleu_1"])

    per_context = [
        {
            "context_id": context_id,
            "context_source": context_source,
            "samples": len(grouped_refs[context_id]),
            **corpus_scores(grouped_refs[context_id], grouped_hyps[context_id]),
        }
        for context_id in sorted(grouped_refs)
    ]

    all_refs = [item["reference"] for item in per_sample]
    all_hyps = [item["hypothesis"] for item in per_sample]
    return {
        "smoothing": "method4",
        "tokenizer": TOKENIZER_NAME,
        "per_sample": per_sample,
        "per_context": per_context,
        "corpus": corpus_scores(all_refs, all_hyps),
        "per_class_bleu": {
            label: float(sum(values) / len(values))
            for label, values in sorted(class_values.items())
            if values
        },
    }
