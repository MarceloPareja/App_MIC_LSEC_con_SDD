"""Realce cromático sobre el canal de saturación (HSV)."""

from __future__ import annotations

import cv2
import numpy as np

from ..config import FilterConfig
from .base import FilterContext, VideoFilter
from .registry import register_filter


@register_filter
class SaturationFilter(VideoFilter):
    name = "saturation"

    def __init__(self, config: FilterConfig) -> None:
        super().__init__(config)
        self.factor = float(config.params.get("factor", 1.25))
        if self.factor <= 0:
            raise ValueError("saturation.factor debe ser > 0")

    def apply(self, frame: np.ndarray, context: FilterContext) -> np.ndarray:
        if frame.ndim != 3 or frame.shape[2] != 3:
            return frame
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = hsv[..., 1].astype(np.float32) * self.factor
        hsv[..., 1] = np.clip(saturation, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def describe(self) -> dict[str, object]:
        return {"name": self.name, "factor": self.factor}
