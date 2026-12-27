"""Utilidades de geometría: recorte central, letterbox y mapeo de coordenadas."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import cv2
import numpy as np

from .config import CropConfig

ROTACIONES_VALIDAS = (0, 90, 180, 270)
TOLERANCIA_PROPORCION = 0.02
ASPECTOS_OBJETIVO: dict[str, float] = {"16:9": 16 / 9, "9:16": 9 / 16}


def dimensiones_visibles(
    width: int, height: int, rotation: int = 0
) -> tuple[int, int]:
    """Dimensiones visibles tras normalizar la rotación declarada (90°/270° intercambian)."""

    if width <= 0 or height <= 0:
        raise ValueError("Las dimensiones de origen deben ser positivas")
    normalizada = rotation % 360
    if normalizada not in ROTACIONES_VALIDAS:
        raise ValueError(
            f"Orientación inválida: {rotation!r}. La rotación debe ser 0, 90, 180 o 270."
        )
    if normalizada in (90, 270):
        return height, width
    return width, height


def clasificar_proporcion(
    width: int,
    height: int,
    tolerancia: float = TOLERANCIA_PROPORCION,
) -> str:
    """Clasifica 16:9 o 9:16 con tolerancia relativa; cualquier otra proporción es ``otra``."""

    if width <= 0 or height <= 0:
        raise ValueError("Las dimensiones de origen deben ser positivas")
    if tolerancia < 0:
        raise ValueError("La tolerancia de proporción no puede ser negativa")
    ratio = width / height
    for nombre, objetivo in ASPECTOS_OBJETIVO.items():
        if abs(ratio - objetivo) / objetivo <= tolerancia:
            return nombre
    return "otra"


def orientacion_visible(width: int, height: int) -> str:
    """Orientación visible: landscape, portrait u other."""

    if width <= 0 or height <= 0:
        raise ValueError("Las dimensiones de origen deben ser positivas")
    if width > height:
        return "landscape"
    if height > width:
        return "portrait"
    return "other"


def parse_aspect(aspect: str | None) -> float | None:
    """Convierte ``"16:9"`` en ``16 / 9``. Devuelve ``None`` si no se define."""

    if aspect is None:
        return None
    text = aspect.strip().replace("x", ":").replace("X", ":")
    try:
        width, height = text.split(":", maxsplit=1)
        ratio = float(Fraction(width.strip())) / float(Fraction(height.strip()))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"Aspecto inválido: {aspect!r}. Usa el formato '16:9'.") from exc
    if ratio <= 0:
        raise ValueError(f"Aspecto inválido: {aspect!r}")
    return ratio


def center_crop_rect(
    source_width: int,
    source_height: int,
    target_aspect: float,
) -> tuple[int, int, int, int]:
    """Rectángulo central con el aspecto pedido, lo más grande posible."""

    if source_width <= 0 or source_height <= 0:
        raise ValueError("Las dimensiones de origen deben ser positivas")
    source_aspect = source_width / source_height
    if source_aspect > target_aspect:
        height = source_height
        width = int(round(height * target_aspect))
    else:
        width = source_width
        height = int(round(width / target_aspect))
    width = max(1, min(width, source_width))
    height = max(1, min(height, source_height))
    x = (source_width - width) // 2
    y = (source_height - height) // 2
    return x, y, width, height


def _clamp_rect(
    rect: tuple[int, int, int, int],
    source_width: int,
    source_height: int,
) -> tuple[int, int, int, int]:
    x, y, width, height = rect
    x = max(0, min(x, source_width - 1))
    y = max(0, min(y, source_height - 1))
    width = max(1, min(width, source_width - x))
    height = max(1, min(height, source_height - y))
    return x, y, width, height


@dataclass(frozen=True, slots=True)
class Transform:
    """Transformación frame original -> frame de salida (letterbox)."""

    crop: tuple[int, int, int, int]
    output_size: tuple[int, int]
    resized_size: tuple[int, int]
    scale: float
    pad: tuple[int, int]
    source_size: tuple[int, int] = (1, 1)

    def apply(self, frame: np.ndarray) -> np.ndarray:
        x, y, width, height = self.crop
        cropped = frame[y : y + height, x : x + width]
        if cropped.size == 0:
            raise ValueError(f"Recorte vacío: {self.crop} sobre frame {frame.shape}")

        interpolation = (
            cv2.INTER_AREA
            if self.resized_size[0] < width or self.resized_size[1] < height
            else cv2.INTER_LINEAR
        )
        resized = cv2.resize(cropped, self.resized_size, interpolation=interpolation)

        out_width, out_height = self.output_size
        if self.resized_size == self.output_size:
            return np.ascontiguousarray(resized)

        canvas = np.zeros((out_height, out_width, frame.shape[2]), dtype=frame.dtype)
        pad_x, pad_y = self.pad
        canvas[
            pad_y : pad_y + self.resized_size[1],
            pad_x : pad_x + self.resized_size[0],
        ] = resized
        return canvas

    def to_dict(self) -> dict[str, object]:
        return {
            "crop": list(self.crop),
            "output": list(self.output_size),
            "scale": round(self.scale, 6),
            "pad": list(self.pad),
        }

    def normalized_to_source(self, x: float, y: float) -> tuple[float, float]:
        """Convierte coordenadas normalizadas del frame de salida al original."""

        out_width, out_height = self.output_size
        resized_width, resized_height = self.resized_size
        pad_x, pad_y = self.pad

        pixel_x = x * out_width - pad_x
        pixel_y = y * out_height - pad_y
        crop_x, crop_y, crop_width, crop_height = self.crop
        source_width, source_height = self.source_size
        scale_x = resized_width / max(crop_width, 1)
        scale_y = resized_height / max(crop_height, 1)
        return (
            (crop_x + pixel_x / max(scale_x, 1e-9)) / source_width,
            (crop_y + pixel_y / max(scale_y, 1e-9)) / source_height,
        )


def transform_from_crop(
    source_size: tuple[int, int],
    crop: tuple[int, int, int, int],
    crop_config: CropConfig,
) -> Transform:
    """Construye un transformado uniforme a partir de un rectángulo de origen."""

    source_width, source_height = source_size
    output_width, output_height = crop_config.output_size
    crop = _clamp_rect(crop, source_width, source_height)
    _, _, crop_width, crop_height = crop
    if crop_config.letterbox:
        scale = min(output_width / crop_width, output_height / crop_height)
        resized_width = max(1, int(round(crop_width * scale)))
        resized_height = max(1, int(round(crop_height * scale)))
        pad_x = (output_width - resized_width) // 2
        pad_y = (output_height - resized_height) // 2
    else:
        resized_width, resized_height = output_width, output_height
        scale = min(output_width / crop_width, output_height / crop_height)
        pad_x = pad_y = 0
    return Transform(
        crop=crop,
        output_size=(output_width, output_height),
        resized_size=(resized_width, resized_height),
        scale=scale,
        pad=(pad_x, pad_y),
        source_size=(source_width, source_height),
    )


def build_transform(
    source_size: tuple[int, int],
    crop_config: CropConfig,
) -> Transform:
    """Calcula el recorte y el escalado/letterbox hacia la resolución de salida."""

    source_width, source_height = source_size
    output_width, output_height = crop_config.output_size

    if crop_config.mode == "rect":
        assert crop_config.rect is not None
        crop = _clamp_rect(crop_config.rect, source_width, source_height)
    else:
        target_aspect = parse_aspect(crop_config.aspect) or (output_width / output_height)
        crop = center_crop_rect(source_width, source_height, target_aspect)
    return transform_from_crop(source_size, crop, crop_config)


def full_frame_transform(
    source_size: tuple[int, int],
    crop_config: CropConfig,
) -> Transform:
    """Conserva todo el cuadro y lo ajusta al lienzo de salida con letterbox."""

    source_width, source_height = source_size
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Las dimensiones de origen deben ser positivas")
    crop = (0, 0, source_width, source_height)
    return transform_from_crop(source_size, crop, crop_config)


def _valor_punto(punto: object, campo: str, defecto: float | None = None) -> float | None:
    if isinstance(punto, dict):
        valor = punto.get(campo, defecto)
    else:
        valor = getattr(punto, campo, defecto)
    if valor is None:
        return None
    return float(valor)


def _puntos_fiables(
    landmarks: dict,
    confianza_minima: float,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]] | None:
    """Devuelve (todos los puntos, solo manos) en coordenadas normalizadas de salida."""

    pose = landmarks.get("pose") or []
    mano_izquierda = landmarks.get("left_hand") or []
    mano_derecha = landmarks.get("right_hand") or []
    if not pose or not mano_izquierda or not mano_derecha:
        return None
    todos: list[tuple[float, float]] = []
    manos: list[tuple[float, float]] = []
    for grupo, items in (
        ("pose", pose),
        ("left_hand", mano_izquierda),
        ("right_hand", mano_derecha),
    ):
        for punto in items:
            if bool(_valor_punto(punto, "out_of_frame", 0.0) or 0.0):
                return None
            x = _valor_punto(punto, "x")
            y = _valor_punto(punto, "y")
            if x is None or y is None:
                return None
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                return None
            visibilidad = _valor_punto(punto, "visibility", 1.0)
            presencia = _valor_punto(punto, "presence")
            if visibilidad is not None and visibilidad < confianza_minima:
                return None
            if presencia is not None and presencia < confianza_minima:
                return None
            todos.append((x, y))
            if grupo in {"left_hand", "right_hand"}:
                manos.append((x, y))
    return todos, manos


def ventana_contiene_landmarks(
    source_size: tuple[int, int],
    landmarks: dict,
    transform: Transform,
    rect: tuple[int, int, int, int],
    *,
    margen: float = 0.0,
    confianza_minima: float = 0.5,
) -> bool:
    """Indica si todos los landmarks fiables caen dentro del rectángulo de origen."""

    datos = _puntos_fiables(landmarks, confianza_minima)
    if datos is None:
        return False
    todos, _ = datos
    source_width, source_height = source_size
    x, y, width, height = rect
    margen_px = margen * max(width, height)
    for punto in todos:
        nx, ny = transform.normalized_to_source(punto[0], punto[1])
        px, py = nx * source_width, ny * source_height
        if not (
            x + margen_px <= px <= x + width - margen_px
            and y + margen_px <= py <= y + height - margen_px
        ):
            return False
    return True


def calcular_ventana_adaptable(
    source_size: tuple[int, int],
    landmarks: dict,
    transform: Transform,
    *,
    tamano_salida: tuple[int, int] = (640, 640),
    margen: float = 0.15,
    confianza_minima: float = 0.5,
) -> tuple[int, int, int, int] | None:
    """Ventana cuadrada que contiene pose, brazos y manos, o ``None`` si no es segura."""

    if source_size[0] <= 0 or source_size[1] <= 0:
        return None
    if tamano_salida[0] <= 0 or tamano_salida[1] <= 0:
        return None
    if margen < 0:
        return None
    datos = _puntos_fiables(landmarks, confianza_minima)
    if datos is None:
        return None
    todos, manos = datos
    source_width, source_height = source_size

    def a_origen(punto: tuple[float, float]) -> tuple[float, float]:
        nx, ny = transform.normalized_to_source(punto[0], punto[1])
        return nx * source_width, ny * source_height

    puntos_origen = [a_origen(punto) for punto in todos]
    manos_origen = [a_origen(punto) for punto in manos]
    if any(
        x < 0.0 or y < 0.0 or x > source_width or y > source_height
        for x, y in puntos_origen
    ):
        return None
    xs = [x for x, _ in puntos_origen]
    ys = [y for _, y in puntos_origen]
    ancho = max(xs) - min(xs)
    alto = max(ys) - min(ys)
    if margen >= 0.5:
        return None
    lado = max(ancho, alto) / (1.0 - 2.0 * margen) + 2.0
    lado = max(lado, 1.0)
    if lado > min(source_width, source_height):
        return None
    centro_x = (max(xs) + min(xs)) / 2.0
    centro_y = (max(ys) + min(ys)) / 2.0
    x = centro_x - lado / 2.0
    y = centro_y - lado / 2.0
    x = min(max(0.0, x), source_width - lado)
    y = min(max(0.0, y), source_height - lado)
    rect = (
        int(round(x)),
        int(round(y)),
        max(1, int(round(lado))),
        max(1, int(round(lado))),
    )
    rx, ry, rw, rh = rect
    if rx < 0 or ry < 0 or rx + rw > source_width or ry + rh > source_height:
        return None
    margen_px = margen * max(rw, rh)
    for px, py in manos_origen:
        if not (
            rx + margen_px - 1e-6 <= px <= rx + rw - margen_px + 1e-6
            and ry + margen_px - 1e-6 <= py <= ry + rh - margen_px + 1e-6
        ):
            return None
    for px, py in puntos_origen:
        if not (rx <= px <= rx + rw and ry <= py <= ry + rh):
            return None
    return rect
