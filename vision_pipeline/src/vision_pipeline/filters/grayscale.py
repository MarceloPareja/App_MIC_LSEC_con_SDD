"""Escala de grises con ecualización adaptativa (CLAHE) y salida BGR."""

from __future__ import annotations

import cv2
import numpy as np

from ..config import FilterConfig
from .base import FilterContext, VideoFilter
from .registry import register_filter


@register_filter
class GrayscaleFilter(VideoFilter):
    name = "grayscale"

    def __init__(self, config: FilterConfig) -> None:
        super().__init__(config)
        self.clip_limit = float(config.params.get("clip_limit", 2.0))
        if self.clip_limit <= 0:
            raise ValueError("grayscale.clip_limit debe ser > 0")
        self.tile_grid = int(config.params.get("tile_grid", 8))
        if self.tile_grid <= 0:
            raise ValueError("grayscale.tile_grid debe ser > 0")
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit, tileGridSize=(self.tile_grid, self.tile_grid)
        )

    def apply(self, frame: np.ndarray, context: FilterContext) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        enhanced = self._clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "clip_limit": self.clip_limit,
            "tile_grid": self.tile_grid,
        }
