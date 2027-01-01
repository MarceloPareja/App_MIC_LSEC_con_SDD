"""Acondicionamiento reproducible de frames (rotación, crop, máscara y filtros)."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from ..config import CropConfig
from ..filters import FilterContext, build_filter_chain
from ..filters.base import VideoFilter
from ..filters.person_mask import MaskProvider, create_mask_provider
from ..geometry import (
    Transform,
    build_transform,
    calcular_ventana_adaptable,
    clasificar_proporcion,
    dimensiones_visibles,
    full_frame_transform,
    transform_from_crop,
    ventana_contiene_landmarks,
)
from ..landmarks.schema import Landmark
from .config import DatasetConfig

PROPORCIONES_OBJETIVO = {"16:9", "9:16"}


def normalize_orientation(
    frame: np.ndarray,
    rotation: int,
    *,
    mirror: bool = False,
) -> np.ndarray:
    """Aplica rotación declarada (0, 90, 180, 270) y espejado horizontal."""

    normalizada = rotation % 360
    if normalizada not in {0, 90, 180, 270}:
        raise ValueError(
            f"Orientación inválida: {rotation!r}. La rotación debe ser 0, 90, 180 o 270."
        )
    if normalizada == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif normalizada == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif normalizada == 270:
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
        raw = capture.get(prop)
        if raw is None:
            return 0
        value = round(float(raw))
    except (TypeError, ValueError):
        return 0
    normalizada = value % 360
    if normalizada not in {0, 90, 180, 270}:
        raise ValueError(
            f"Orientación inválida: metadato de rotación {value!r} no admitido "
            "(se espera 0, 90, 180 o 270)."
        )
    return normalizada


class AcondicionadorGeometria:
    """Encuadre reproducible sin filtros (orientación, espejado y crop)."""

    def __init__(
        self,
        crop_config: CropConfig,
        source_size: tuple[int, int],
        *,
        rotation: int = 0,
        mirror: bool = False,
    ) -> None:
        self.crop_config = crop_config
        self.rotation = rotation
        self.mirror = mirror
        self.source_size = source_size
        self.visible_size = dimensiones_visibles(
            source_size[0], source_size[1], rotation
        )
        if crop_config.mode == "rect":
            self.proporcion = "otra"
        else:
            self.proporcion = clasificar_proporcion(*self.visible_size)
        self.adaptativo = self.proporcion in PROPORCIONES_OBJETIVO
        self._adaptive_crop_config = (
            crop_config
            if crop_config.letterbox
            else crop_config.model_copy(update={"letterbox": True})
        )
        if self.adaptativo:
            self.transform: Transform = full_frame_transform(
                self.visible_size, self._adaptive_crop_config
            )
            self.mode = "full_frame_fallback"
            self._crop_center = (
                self.visible_size[0] / 2.0,
                self.visible_size[1] / 2.0,
            )
            self._crop_side = float(min(self.visible_size))
        else:
            self.transform = build_transform(self.visible_size, crop_config)
            self.mode = "legacy_center"
        self.source_landmarks_frame: int | None = None
        self._landmarks: dict = {}
        self._landmarks_frame: int | None = None
        self._landmarks_transform: Transform | None = None
        self._ema_inicializado: bool = False
        self._vista_anterior: np.ndarray | None = None
        self._fixed_record: tuple[
            tuple[int, int, int, int], str, int | None
        ] | None = None

    @property
    def ema_inicializado(self) -> bool:
        """Indica si el encuadre adaptativo ya fue inicializado con referencias válidas."""

        return self._ema_inicializado

    def semilla_transform(self) -> Transform:
        """Transformación de cuadro completo usada para la detección semilla."""

        return full_frame_transform(self.visible_size, self._adaptive_crop_config)

    def encuadrar_semilla(self, frame: np.ndarray) -> np.ndarray:
        """Genera una vista RGB orientada a cuadro completo sin mutar estado ni filtrar."""

        oriented = normalize_orientation(frame, self.rotation, mirror=self.mirror)
        return self.semilla_transform().apply(oriented)

    def detectar_movimiento_externo(self, frame: np.ndarray) -> bool:
        """Detecta cambios relevantes fuera del recorte para renovar las referencias."""
        orientado = normalize_orientation(frame, self.rotation, mirror=self.mirror)
        reducido = cv2.resize(orientado, (160, 90), interpolation=cv2.INTER_AREA)
        gris = cv2.cvtColor(reducido, cv2.COLOR_BGR2GRAY)
        anterior = self._vista_anterior
        self._vista_anterior = gris
        if anterior is None or not self._ema_inicializado:
            return False
        x, y, ancho, alto = self.transform.crop
        origen_ancho, origen_alto = self.visible_size
        izquierda = max(0, int(x * 160 / origen_ancho) - 2)
        derecha = min(160, int(np.ceil((x + ancho) * 160 / origen_ancho)) + 2)
        arriba = max(0, int(y * 90 / origen_alto) - 2)
        abajo = min(90, int(np.ceil((y + alto) * 90 / origen_alto)) + 2)
        cambios = cv2.absdiff(gris, anterior) > 25
        cambios[arriba:abajo, izquierda:derecha] = False
        return int(np.count_nonzero(cambios)) >= 22

    def set_landmarks(
        self,
        landmarks: dict,
        *,
        frame_index: int | None = None,
        referencia_transform: Transform | None = None,
    ) -> None:
        """Landmarks de referencia (semilla o cuadro previo) para máscara y encuadre."""

        self._landmarks = landmarks
        self._landmarks_frame = frame_index
        self._landmarks_transform = referencia_transform

    def set_recorded_transform(
        self,
        crop_rect: tuple[int, int, int, int],
        mode: str,
        source_landmarks_frame: int | None,
    ) -> None:
        """Fija una transformación ya registrada para reproducir la exportación."""

        self._fixed_record = (crop_rect, mode, source_landmarks_frame)

    def _reset_full_frame(self) -> None:
        self.transform = full_frame_transform(
            self.visible_size, self._adaptive_crop_config
        )
        self.mode = "full_frame_fallback"
        self.source_landmarks_frame = None
        self._crop_center = (
            self.visible_size[0] / 2.0,
            self.visible_size[1] / 2.0,
        )
        self._crop_side = float(min(self.visible_size))

    def _proyectar_ventana_suavizada(
        self, cx: float, cy: float, lado: float
    ) -> tuple[int, int, int, int]:
        vis_w, vis_h = self.visible_size
        lado_int = max(1, min(int(round(lado)), max(vis_w, vis_h)))
        if vis_w >= vis_h:
            if lado_int <= vis_h:
                w_rect = h_rect = lado_int
            elif lado_int <= vis_w:
                w_rect, h_rect = lado_int, vis_h
            else:
                w_rect, h_rect = vis_w, vis_h
        else:
            if lado_int <= vis_w:
                w_rect = h_rect = lado_int
            elif lado_int <= vis_h:
                w_rect, h_rect = vis_w, lado_int
            else:
                w_rect, h_rect = vis_w, vis_h
        x_int = max(0, min(int(round(cx - w_rect / 2.0)), vis_w - w_rect))
        y_int = max(0, min(int(round(cy - h_rect / 2.0)), vis_h - h_rect))
        return (x_int, y_int, w_rect, h_rect)

    @staticmethod
    def _reproyectar_landmarks(
        landmarks: dict, origen: Transform, destino: Transform
    ) -> dict:
        if not landmarks or origen == destino:
            return landmarks
        convertidos: dict = {}
        for grupo, items in landmarks.items():
            nuevos = []
            for item in items:
                if isinstance(item, Landmark):
                    sx, sy = origen.normalized_to_source(item.x, item.y)
                    dx, dy = destino.source_to_normalized(sx, sy)
                    nuevos.append(replace(item, x=dx, y=dy))
                elif isinstance(item, dict) and "x" in item and "y" in item:
                    sx, sy = origen.normalized_to_source(
                        float(item["x"]), float(item["y"])
                    )
                    dx, dy = destino.source_to_normalized(sx, sy)
                    copia = dict(item)
                    copia["x"], copia["y"] = dx, dy
                    nuevos.append(copia)
                else:
                    nuevos.append(item)
            convertidos[grupo] = nuevos
        return convertidos

    def _update_adaptive_transform(self) -> None:
        ref_transform = self._landmarks_transform or self.transform
        rect = (
            calcular_ventana_adaptable(
                self.visible_size,
                self._landmarks,
                ref_transform,
                tamano_salida=self.crop_config.output_size,
                margen=self.crop_config.adaptive_margin,
                max_relleno_vertical_px=self.crop_config.vertical_pad_max_px,
            )
            if self._landmarks
            else None
        )
        if rect is None:
            if self._ema_inicializado:
                # FR-008: Sostener el último encuadre suavizado válido en fallos intermedios.
                self.mode = "adaptive_signer"
            else:
                self._reset_full_frame()
            self._landmarks = self._reproyectar_landmarks(
                self._landmarks, ref_transform, self.transform
            )
            self._landmarks_transform = None
            return

        x, y, width, height = rect
        centro_x = x + width / 2.0
        centro_y = y + height / 2.0
        lado = float(max(width, height))
        if not self._ema_inicializado:
            # FR-007 / FR-008: Inicialización directa en el primer cuadro válido (0 o k > 0).
            suavizado = (x, y, width, height)
            self._ema_inicializado = True
        else:
            alpha = self.crop_config.adaptive_smoothing
            nuevo_cx = self._crop_center[0] + alpha * (centro_x - self._crop_center[0])
            nuevo_cy = self._crop_center[1] + alpha * (centro_y - self._crop_center[1])
            nuevo_lado = self._crop_side + alpha * (lado - self._crop_side)
            suavizado = self._proyectar_ventana_suavizada(
                nuevo_cx, nuevo_cy, nuevo_lado
            )
            if not ventana_contiene_landmarks(
                self.visible_size,
                self._landmarks,
                ref_transform,
                suavizado,
            ):
                # Si un movimiento rápido supera la ventana suavizada, usar la ventana objetivo.
                suavizado = (x, y, width, height)

        self._crop_center = (
            suavizado[0] + suavizado[2] / 2.0,
            suavizado[1] + suavizado[3] / 2.0,
        )
        self._crop_side = float(max(suavizado[2], suavizado[3]))
        nuevo_transform = transform_from_crop(
            self.visible_size, suavizado, self._adaptive_crop_config
        )
        self._landmarks = self._reproyectar_landmarks(
            self._landmarks, ref_transform, nuevo_transform
        )
        self._landmarks_transform = None
        self.transform = nuevo_transform
        self.mode = "adaptive_signer"
        self.source_landmarks_frame = self._landmarks_frame

    def encuadrar(self, frame: np.ndarray) -> np.ndarray:
        """Aplica orientación, espejado y crop sin filtros visuales."""

        frame = normalize_orientation(frame, self.rotation, mirror=self.mirror)
        if self._fixed_record is not None:
            crop_rect, mode, source_frame = self._fixed_record
            ref_transform = self._landmarks_transform or self.transform
            cfg_recorte = (
                self._adaptive_crop_config
                if mode in {"adaptive_signer", "full_frame_fallback"}
                else self.crop_config
            )
            self.transform = transform_from_crop(
                self.visible_size, crop_rect, cfg_recorte
            )
            self._landmarks = self._reproyectar_landmarks(
                self._landmarks, ref_transform, self.transform
            )
            self._landmarks_transform = None
            self.mode = mode
            self.source_landmarks_frame = source_frame
        elif self.adaptativo:
            self._update_adaptive_transform()
        return self.transform.apply(frame)

    def to_record(self, frame_index: int, timestamp_ms: float) -> dict[str, object]:
        """Registro de la transformación aplicada al cuadro indicado."""

        return {
            "frame_index": int(frame_index),
            "timestamp_ms": round(float(timestamp_ms), 3),
            "crop_rect": [int(value) for value in self.transform.crop],
            "output_size": [int(value) for value in self.transform.output_size],
            "scale": round(float(self.transform.scale), 6),
            "pad": [int(value) for value in self.transform.pad],
            "source_landmarks_frame": self.source_landmarks_frame,
            "mode": self.mode,
        }


class VideoConditioner(AcondicionadorGeometria):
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
        super().__init__(
            config.crop,
            source_size,
            rotation=rotation,
            mirror=config.mirror if mirror is None else mirror,
        )
        self.filters: list[VideoFilter] = build_filter_chain(config.filters)
        self.mask_provider: MaskProvider = create_mask_provider(config.mask)
        self._mask: np.ndarray | None = None
        self._mask_index = -1
        self._transformacion_mascara: Transform | None = None

    def setup(self) -> None:
        context = FilterContext(
            frame_index=0,
            timestamp_ms=0.0,
            output_size=self.config.crop.output_size,
        )
        for video_filter in self.filters:
            video_filter.setup(context)

    def _apply_filters(
        self, conditioned: np.ndarray, index: int, timestamp_ms: float
    ) -> np.ndarray:
        cambio_recorte = self._transformacion_mascara != self.transform
        if cambio_recorte:
            self.mask_provider.reiniciar_suavizado()
        if (
            self._mask is None
            or self._mask_index < 0
            or cambio_recorte
            or index - self._mask_index >= self.config.mask.every_n
        ):
            self._mask = self.mask_provider.get(
                conditioned,
                self._landmarks,  # type: ignore[arg-type]
                timestamp_ms,
                self.config.crop.output_size,
            )
            self._mask_index = index
            self._transformacion_mascara = self.transform

        context = FilterContext(
            frame_index=index,
            timestamp_ms=timestamp_ms,
            output_size=self.config.crop.output_size,
            mask=self._mask,
        )
        for video_filter in self.filters:
            conditioned = video_filter.apply(conditioned, context)
        return conditioned

    def apply(self, frame: np.ndarray, index: int, timestamp_ms: float) -> np.ndarray:
        conditioned = self.encuadrar(frame)
        return self._apply_filters(conditioned, index, timestamp_ms)

    def close(self) -> None:
        self.mask_provider.close()
        for video_filter in self.filters:
            video_filter.close()
