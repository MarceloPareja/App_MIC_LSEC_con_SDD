"""Enfoque suave mediante unsharp mask."""

from __future__ import annotations

import cv2
import numpy as np

from ..config import FilterConfig
from .base import FilterContext, VideoFilter
from .registry import register_filter


@register_filter
class FocusFilter(VideoFilter):
    name = "focus"

    def __init__(self, config: FilterConfig) -> None:
        super().__init__(config)
        self.amount = float(config.params.get("amount", 0.6))
        if self.amount <= 0:
            raise ValueError("focus.amount debe ser > 0")
        self.radius = int(config.params.get("radius", 3))
        if self.radius <= 0:
            raise ValueError("focus.radius debe ser > 0")
        self.sigma = float(config.params.get("sigma", 0.0))
        if self.sigma < 0:
            raise ValueError("focus.sigma debe ser >= 0")

    def apply(self, frame: np.ndarray, context: FilterContext) -> np.ndarray:
        kernel = (self.radius * 2 + 1, self.radius * 2 + 1)
        blurred = cv2.GaussianBlur(
            frame, kernel, sigmaX=self.sigma, sigmaY=self.sigma
        ).astype(np.float32)
        sharpened = frame.astype(np.float32) + self.amount * (
            frame.astype(np.float32) - blurred
        )
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "amount": self.amount,
            "radius": self.radius,
            "sigma": self.sigma,
        }
