"""Acondicionamiento reproducible de frames (rotación, crop, máscara y filtros)."""

from __future__ import annotations

import cv2
import numpy as np

from ..filters import FilterContext, build_filter_chain
from ..filters.base import VideoFilter
from ..filters.person_mask import MaskProvider, create_mask_provider
from ..geometry import Transform, build_transform
from .config import DatasetConfig


def normalize_orientation(
    frame: np.ndarray,
    rotation: int,
    *,
    mirror: bool = False,
) -> np.ndarray:
    """Aplica rotación declarada (0, 90, 180, 270) y espejado horizontal."""

    if rotation % 360 == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rotation % 360 == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif rotation % 360 == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if mirror:
        frame = cv2.flip(frame, 1)
    return frame


def read_rotation(capture: cv2.VideoCapture) -> int:
    """Lee los metadatos de orientación del video si OpenCV los expone."""

    prop = getattr(cv2, "CAP_PROP_ORIENTATION_META", None)
    if prop is None:
        return 0
    try:
        value = round(float(capture.get(prop) or 0.0))
    except (TypeError, ValueError):
        return 0
    return value % 360 if value % 360 in {0, 90, 180, 270} else 0


class VideoConditioner:
    """Cadena idéntica para el análisis y la exportación de ``processed.mp4``."""

    def __init__(
        self,
        config: DatasetConfig,
        source_size: tuple[int, int],
        *,
        rotation: int = 0,
        mirror: bool | None = None,
    ) -> None:
        self.config = config
        self.rotation = rotation
        self.mirror = config.mirror if mirror is None else mirror
        self.transform: Transform = build_transform(source_size, config.crop)
        self.filters: list[VideoFilter] = build_filter_chain(config.filters)
        self.mask_provider: MaskProvider = create_mask_provider(config.mask)
        self._mask: np.ndarray | None = None
        self._mask_index = -1
        self._landmarks: dict = {}

    def set_landmarks(self, landmarks: dict) -> None:
        """Landmarks de referencia (frame analizado anterior) para la máscara."""

        self._landmarks = landmarks

    def setup(self) -> None:
        context = FilterContext(
            frame_index=0,
            timestamp_ms=0.0,
            output_size=self.config.crop.output_size,
        )
        for video_filter in self.filters:
            video_filter.setup(context)

    def apply(self, frame: np.ndarray, index: int, timestamp_ms: float) -> np.ndarray:
        frame = normalize_orientation(frame, self.rotation, mirror=self.mirror)
        conditioned = self.transform.apply(frame)

        if (
            self._mask is None
            or self._mask_index < 0
            or index - self._mask_index >= self.config.mask.every_n
        ):
            self._mask = self.mask_provider.get(
                conditioned,
                self._landmarks,  # type: ignore[arg-type]
                timestamp_ms,
                self.config.crop.output_size,
            )
            self._mask_index = index

        context = FilterContext(
            frame_index=index,
            timestamp_ms=timestamp_ms,
            output_size=self.config.crop.output_size,
            mask=self._mask,
        )
        for video_filter in self.filters:
            conditioned = video_filter.apply(conditioned, context)
        return conditioned

    def close(self) -> None:
        self.mask_provider.close()
        for video_filter in self.filters:
            video_filter.close()
