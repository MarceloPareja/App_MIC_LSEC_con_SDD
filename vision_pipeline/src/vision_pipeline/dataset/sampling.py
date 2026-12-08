"""Estrategias deterministas de muestreo de frames clave (4 variantes)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .config import VARIANTS, SamplingConfig

VariantName = Literal["uniform", "motion", "quality", "histogram"]
MIN_FRAMES = 10
MAX_FRAMES = 15


class InsufficientFramesError(ValueError):
    """El video no aporta al menos 10 frames válidos."""


@dataclass(slots=True)
class FrameScore:
    frame_index: int
    motion: float = 0.0
    quality: float = 0.0
    histogram: float = 0.0
    histogram_vector: list[float] = field(default_factory=list)


def _uniform_indices(count: int, target: int) -> list[int]:
    if target >= count:
        return list(range(count))
    if target <= 1:
        return [count // 2]
    step = (count - 1) / (target - 1)
    indices = sorted({round(position * step) for position in range(target)})
    if len(indices) < target:
        used = set(indices)
        for index in range(count):
            if index not in used:
                indices.append(index)
                used.add(index)
                if len(indices) == target:
                    break
        indices.sort()
    return indices


def select_uniform(scores: list[FrameScore], target: int) -> list[int]:
    if len(scores) < MIN_FRAMES:
        raise InsufficientFramesError("insufficient_frames")
    effective = min(target, len(scores))
    positions = _uniform_indices(len(scores), effective)
    return [scores[position].frame_index for position in positions]


def _respects_gap(candidate: int, selected: list[int], gap: int) -> bool:
    return all(abs(candidate - other) >= gap for other in selected)


def _greedy_by(
    scores: list[FrameScore],
    target: int,
    key: str,
    min_gap: int,
) -> list[int]:
    ordered = sorted(
        range(len(scores)),
        key=lambda index: (-float(getattr(scores[index], key)), scores[index].frame_index),
    )
    selected: list[int] = []
    for index in ordered:
        if len(selected) >= target:
            break
        if _respects_gap(scores[index].frame_index, selected, min_gap):
            selected.append(scores[index].frame_index)
    if len(selected) < target:
        for index in ordered:
            if len(selected) >= target:
                break
            if scores[index].frame_index not in selected:
                selected.append(scores[index].frame_index)
    return sorted(selected)


def select_motion(scores: list[FrameScore], target: int, min_gap: int = 2) -> list[int]:
    if len(scores) < MIN_FRAMES:
        raise InsufficientFramesError("insufficient_frames")
    return _greedy_by(scores, min(target, MAX_FRAMES), "motion", min_gap)


def select_quality(scores: list[FrameScore], target: int, min_gap: int = 2) -> list[int]:
    if len(scores) < MIN_FRAMES:
        raise InsufficientFramesError("insufficient_frames")
    return _greedy_by(scores, min(target, MAX_FRAMES), "quality", min_gap)


def _distance(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    size = min(len(left), len(right))
    return sum(abs(left[index] - right[index]) for index in range(size)) / size


def select_histogram(
    scores: list[FrameScore],
    target: int,
    min_gap: int = 2,
) -> list[int]:
    if len(scores) < MIN_FRAMES:
        raise InsufficientFramesError("insufficient_frames")
    effective = min(target, len(scores))
    by_index = {score.frame_index: score for score in scores}
    selected = [scores[len(scores) // 2].frame_index]
    while len(selected) < effective:
        best_index: int | None = None
        best_score = -1.0
        for score in scores:
            if score.frame_index in selected:
                continue
            if not _respects_gap(score.frame_index, selected, min_gap):
                continue
            nearest = min(
                _distance(score.histogram_vector, by_index[chosen].histogram_vector)
                for chosen in selected
            )
            if nearest > best_score:
                best_score = nearest
                best_index = score.frame_index
        if best_index is None:
            remaining = [s.frame_index for s in scores if s.frame_index not in selected]
            if not remaining:
                break
            selected.append(remaining[0])
        else:
            selected.append(best_index)
    return sorted(selected)


def select_frames(
    variant: VariantName,
    scores: list[FrameScore],
    config: SamplingConfig,
) -> list[int]:
    """Selecciona índices para una variante; lanza si no hay 10 frames válidos."""

    if variant not in VARIANTS:
        raise ValueError(f"Variante desconocida: {variant!r}")
    target = config.target_frames
    if variant == "uniform":
        return select_uniform(scores, target)
    if variant == "motion":
        return select_motion(scores, target, config.min_gap_frames)
    if variant == "quality":
        return select_quality(scores, target, config.min_gap_frames)
    return select_histogram(scores, target, config.min_gap_frames)
