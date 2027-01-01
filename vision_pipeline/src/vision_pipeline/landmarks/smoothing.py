"""Suavizado temporal de landmarks (EMA configurable)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .schema import Landmark, Landmarks

if TYPE_CHECKING:
    from ..geometry import Transform


class LandmarkSmoother:
    """EMA por landmark. ``alpha=0`` desactiva el suavizado.

    Un valor alto de ``smoothing`` prioriza el estado anterior (más estable,
    más latencia); un valor bajo prioriza la detección actual.
    """

    def __init__(self, alpha: float = 0.5) -> None:
        if not 0.0 <= alpha < 1.0:
            raise ValueError("smoothing debe estar en [0, 1)")
        self.alpha = alpha
        self._previous: dict[str, tuple[float, float, float, float]] = {}

    def reproyectar(self, origen: Transform, destino: Transform) -> None:
        """Expresa el estado anterior en las coordenadas del recorte actual."""
        if origen == destino:
            return
        escala_origen = origen.resized_size[0] / origen.crop[2] / origen.output_size[0]
        escala_destino = destino.resized_size[0] / destino.crop[2] / destino.output_size[0]
        for nombre, (x, y, z, visibilidad) in self._previous.items():
            x_origen, y_origen = origen.normalized_to_source(x, y)
            x_nuevo, y_nuevo = destino.source_to_normalized(x_origen, y_origen)
            self._previous[nombre] = (
                x_nuevo, y_nuevo, z * escala_destino / escala_origen, visibilidad
            )

    def apply(self, groups: Landmarks) -> Landmarks:
        if self.alpha <= 0:
            return groups

        smoothed: Landmarks = {}
        for group, landmarks in groups.items():
            smoothed[group] = [self._smooth(landmark) for landmark in landmarks]
        return smoothed

    def _smooth(self, landmark: Landmark) -> Landmark:
        previous = self._previous.get(landmark.name)
        if previous is None:
            result = Landmark(
                name=landmark.name,
                x=landmark.x,
                y=landmark.y,
                z=landmark.z,
                visibility=landmark.visibility,
                presence=landmark.presence,
                world=landmark.world,
            )
        else:
            alpha = self.alpha
            result = Landmark(
                name=landmark.name,
                x=alpha * previous[0] + (1.0 - alpha) * landmark.x,
                y=alpha * previous[1] + (1.0 - alpha) * landmark.y,
                z=alpha * previous[2] + (1.0 - alpha) * landmark.z,
                visibility=alpha * previous[3] + (1.0 - alpha) * landmark.visibility,
                presence=landmark.presence,
                world=landmark.world,
            )
        self._previous[landmark.name] = (
            result.x,
            result.y,
            result.z,
            result.visibility,
        )
        return result
