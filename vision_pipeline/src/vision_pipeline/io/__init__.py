"""Escritura de salidas de video e imagen del pipeline."""

from __future__ import annotations

from .frame_writer import VideoFrameWriter, save_frame_image

__all__ = ["VideoFrameWriter", "save_frame_image"]
