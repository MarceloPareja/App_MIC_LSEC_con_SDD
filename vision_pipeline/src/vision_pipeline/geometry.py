"""Utilidades de geometría: recorte central, letterbox y mapeo de coordenadas."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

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

    def source_to_normalized(self, nx: float, ny: float) -> tuple[float, float]:
        """Convierte coordenadas normalizadas del cuadro original al de salida."""

        out_width, out_height = self.output_size
        resized_width, resized_height = self.resized_size
        pad_x, pad_y = self.pad
        crop_x, crop_y, crop_width, crop_height = self.crop
        source_width, source_height = self.source_size
        scale_x = resized_width / max(crop_width, 1)
        scale_y = resized_height / max(crop_height, 1)
        pixel_x = (nx * source_width - crop_x) * scale_x
        pixel_y = (ny * source_height - crop_y) * scale_y
        return (
            (pixel_x + pad_x) / max(out_width, 1),
            (pixel_y + pad_y) / max(out_height, 1),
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


_NOMBRES_HOMBRO_IZQUIERDO = frozenset({"left_shoulder", "hombro_izquierdo"})
_NOMBRES_HOMBRO_DERECHO = frozenset({"right_shoulder", "hombro_derecho"})
_NOMBRES_CABEZA = frozenset(
    {
        "nose",
        "left_eye_inner",
        "left_eye",
        "left_eye_outer",
        "right_eye_inner",
        "right_eye",
        "right_eye_outer",
        "left_ear",
        "right_ear",
        "mouth_left",
        "mouth_right",
        "nariz",
        "ojo_izquierdo",
        "ojo_derecho",
        "oreja_izquierda",
        "oreja_derecha",
    }
)
_NOMBRES_CADERA = frozenset(
    {"left_hip", "right_hip", "cadera_izquierda", "cadera_derecha"}
)
_NOMBRES_CODO_IZQUIERDO = frozenset({"left_elbow", "codo_izquierdo"})
_NOMBRES_CODO_DERECHO = frozenset({"right_elbow", "codo_derecho"})
_NOMBRES_MUNECA_IZQUIERDA = frozenset({"left_wrist", "muneca_izquierda"})
_NOMBRES_MUNECA_DERECHA = frozenset({"right_wrist", "muneca_derecha"})


@dataclass(frozen=True, slots=True)
class ReferenciaAnatomicaTrenSuperior:
    """Referencias anatómicas del tren superior en píxeles del cuadro visible."""

    hombro_izquierdo: tuple[float, float]
    hombro_derecho: tuple[float, float]
    ancho_hombros: float
    centro_hombros: tuple[float, float]
    y_cabeza_superior: float
    y_cadera_inferior: float
    alcance_horizontal: float
    puntos_criticos: tuple[tuple[float, float], ...]


def _nombre_punto(punto: object) -> str:
    if isinstance(punto, dict):
        valor = punto.get("name", "")
    else:
        valor = getattr(punto, "name", "")
    return str(valor or "")


def _punto_normalizado_valido(
    punto: object,
    confianza_minima: float,
) -> tuple[float, float] | None:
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
    return (x, y)


def extraer_referencias_tren_superior(
    source_size: tuple[int, int],
    landmarks: dict,
    transform: Transform,
    *,
    margen: float = 0.15,
    confianza_minima: float = 0.5,
) -> ReferenciaAnatomicaTrenSuperior | None:
    """Extrae referencias del tren superior exigiendo ambos hombros visibles (FR-002)."""

    source_width, source_height = source_size
    if source_width <= 0 or source_height <= 0:
        return None
    pose = landmarks.get("pose") or []
    if not pose:
        return None

    def a_origen(punto_norm: tuple[float, float]) -> tuple[float, float]:
        nx, ny = transform.normalized_to_source(punto_norm[0], punto_norm[1])
        return nx * source_width, ny * source_height

    def dentro_origen(px: float, py: float) -> bool:
        return -1e-3 <= px <= source_width + 1e-3 and -1e-3 <= py <= source_height + 1e-3

    hombro_izq: tuple[float, float] | None = None
    hombro_der: tuple[float, float] | None = None
    cabeza_pts: list[tuple[float, float]] = []
    cadera_pts: list[tuple[float, float]] = []
    codo_izq: tuple[float, float] | None = None
    codo_der: tuple[float, float] | None = None
    muneca_izq: tuple[float, float] | None = None
    muneca_der: tuple[float, float] | None = None

    for item in pose:
        coords = _punto_normalizado_valido(item, confianza_minima)
        if coords is None:
            continue
        px, py = a_origen(coords)
        if not dentro_origen(px, py):
            continue
        px = min(max(0.0, px), float(source_width))
        py = min(max(0.0, py), float(source_height))
        nombre = _nombre_punto(item)
        if nombre in _NOMBRES_HOMBRO_IZQUIERDO:
            hombro_izq = (px, py)
        elif nombre in _NOMBRES_HOMBRO_DERECHO:
            hombro_der = (px, py)
        elif nombre in _NOMBRES_CABEZA:
            cabeza_pts.append((px, py))
        elif nombre in _NOMBRES_CADERA:
            cadera_pts.append((px, py))
        elif nombre in _NOMBRES_CODO_IZQUIERDO:
            codo_izq = (px, py)
        elif nombre in _NOMBRES_CODO_DERECHO:
            codo_der = (px, py)
        elif nombre in _NOMBRES_MUNECA_IZQUIERDA:
            muneca_izq = (px, py)
        elif nombre in _NOMBRES_MUNECA_DERECHA:
            muneca_der = (px, py)

    if hombro_izq is None or hombro_der is None:
        return None
    ancho_hombros = math.hypot(
        hombro_der[0] - hombro_izq[0], hombro_der[1] - hombro_izq[1]
    )
    if ancho_hombros <= 1.0:
        return None

    cx = (hombro_izq[0] + hombro_der[0]) / 2.0
    cy = (hombro_izq[1] + hombro_der[1]) / 2.0

    confianza_mano = min(confianza_minima, 0.3)
    manos_pts: list[tuple[float, float]] = []
    for grupo_mano in ("left_hand", "right_hand"):
        for item in landmarks.get(grupo_mano) or []:
            coords = _punto_normalizado_valido(item, confianza_mano)
            if coords is None:
                continue
            px, py = a_origen(coords)
            if dentro_origen(px, py):
                manos_pts.append(
                    (
                        min(max(0.0, px), float(source_width)),
                        min(max(0.0, py), float(source_height)),
                    )
                )

    for item in landmarks.get("face") or []:
        coords = _punto_normalizado_valido(item, confianza_minima)
        if coords is None:
            continue
        px, py = a_origen(coords)
        if dentro_origen(px, py):
            cabeza_pts.append(
                (
                    min(max(0.0, px), float(source_width)),
                    min(max(0.0, py), float(source_height)),
                )
            )

    puntos_criticos: list[tuple[float, float]] = [hombro_izq, hombro_der]
    puntos_criticos.extend(cabeza_pts)
    if muneca_izq is not None:
        puntos_criticos.append(muneca_izq)
    if muneca_der is not None:
        puntos_criticos.append(muneca_der)
    puntos_criticos.extend(manos_pts)

    margen_eff = max(0.0, margen)
    holgura_mano = max(margen_eff, 0.12) * ancho_hombros

    if cabeza_pts:
        min_y_cabeza = min(py for _, py in cabeza_pts)
        y_cabeza_superior = min(
            min_y_cabeza - (0.75 + margen_eff) * ancho_hombros,
            cy - 1.15 * ancho_hombros,
        )
    else:
        y_cabeza_superior = cy - (1.25 + margen_eff) * ancho_hombros

    if cadera_pts:
        max_y_cadera = max(py for _, py in cadera_pts)
        y_cadera_inferior = max_y_cadera + (0.45 + 0.5 * margen_eff) * ancho_hombros
    else:
        y_cadera_inferior = cy + 1.50 * ancho_hombros

    extremidades_y = [
        py
        for _, py in ([p for p in (muneca_izq, muneca_der) if p is not None] + manos_pts)
    ]
    if extremidades_y:
        y_cabeza_superior = min(y_cabeza_superior, min(extremidades_y) - holgura_mano)
        y_cadera_inferior = max(y_cadera_inferior, max(extremidades_y) + holgura_mano)

    longitud_brazo = 1.40 * ancho_hombros
    for hombro, codo, muneca in (
        (hombro_izq, codo_izq, muneca_izq),
        (hombro_der, codo_der, muneca_der),
    ):
        if codo is not None and muneca is not None:
            seg = math.hypot(codo[0] - hombro[0], codo[1] - hombro[1]) + math.hypot(
                muneca[0] - codo[0], muneca[1] - codo[1]
            )
            longitud_brazo = max(longitud_brazo, min(seg, 2.20 * ancho_hombros))
        elif muneca is not None:
            seg = math.hypot(muneca[0] - hombro[0], muneca[1] - hombro[1])
            longitud_brazo = max(longitud_brazo, min(seg, 2.20 * ancho_hombros))
        elif codo is not None:
            seg = 1.85 * math.hypot(codo[0] - hombro[0], codo[1] - hombro[1])
            longitud_brazo = max(longitud_brazo, min(seg, 2.00 * ancho_hombros))

    alcance_base = 0.25 * ancho_hombros + longitud_brazo
    alcance_observado = max(abs(px - cx) for px, _ in puntos_criticos) + holgura_mano
    alcance_horizontal = max(alcance_base, alcance_observado)

    return ReferenciaAnatomicaTrenSuperior(
        hombro_izquierdo=hombro_izq,
        hombro_derecho=hombro_der,
        ancho_hombros=ancho_hombros,
        centro_hombros=(cx, cy),
        y_cabeza_superior=y_cabeza_superior,
        y_cadera_inferior=y_cadera_inferior,
        alcance_horizontal=alcance_horizontal,
        puntos_criticos=tuple(puntos_criticos),
    )


def _valor_punto(punto: object, campo: str, defecto: float | None = None) -> float | None:
    if isinstance(punto, dict):
        valor = punto.get(campo, defecto)
    else:
        valor = getattr(punto, campo, defecto)
    if valor is None:
        return None
    return float(valor)


def ventana_contiene_landmarks(
    source_size: tuple[int, int],
    landmarks: dict,
    transform: Transform,
    rect: tuple[int, int, int, int],
    *,
    margen: float = 0.0,
    confianza_minima: float = 0.5,
) -> bool:
    """Indica si los puntos críticos visibles del tren superior caen dentro del rectángulo."""

    ref = extraer_referencias_tren_superior(
        source_size,
        landmarks,
        transform,
        margen=0.0,
        confianza_minima=confianza_minima,
    )
    if ref is None:
        return False
    x, y, width, height = rect
    margen_px = margen * max(width, height)
    for px, py in ref.puntos_criticos:
        if not (
            x + margen_px - 1e-6 <= px <= x + width - margen_px + 1e-6
            and y + margen_px - 1e-6 <= py <= y + height - margen_px + 1e-6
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
    max_relleno_vertical_px: int = 30,
) -> tuple[int, int, int, int] | None:
    """Calcula ventana anatómica del tren superior con relleno simétrico en un solo eje."""

    source_width, source_height = source_size
    if source_width <= 0 or source_height <= 0:
        return None
    if tamano_salida[0] <= 0 or tamano_salida[1] <= 0:
        return None
    if margen < 0 or max_relleno_vertical_px < 0:
        return None

    ref = extraer_referencias_tren_superior(
        source_size,
        landmarks,
        transform,
        margen=margen,
        confianza_minima=confianza_minima,
    )
    if ref is None:
        return None

    alto_req = max(1.0, ref.y_cadera_inferior - ref.y_cabeza_superior)
    ancho_req = max(1.0, 2.0 * ref.alcance_horizontal)
    lado = max(alto_req, ancho_req)
    lado_int = max(1, int(round(lado)))
    cx = ref.centro_hombros[0]
    cy = (ref.y_cabeza_superior + ref.y_cadera_inferior) / 2.0

    if source_width >= source_height:
        if lado_int <= source_height:
            x = max(0, min(int(round(cx - lado_int / 2.0)), source_width - lado_int))
            y = max(0, min(int(round(cy - lado_int / 2.0)), source_height - lado_int))
            return (x, y, lado_int, lado_int)
        if lado_int <= source_width:
            x = max(0, min(int(round(cx - lado_int / 2.0)), source_width - lado_int))
            return (x, 0, lado_int, source_height)
        return (0, 0, source_width, source_height)

    # Videos verticales (alto > ancho): desplazar primero; si requiere ampliación
    # vertical y horizontal simultánea (lado > alto > ancho), ocupar toda la altura
    # para formar el cuadrado trabajando únicamente con relleno horizontal.
    if lado_int <= source_width:
        x = max(0, min(int(round(cx - lado_int / 2.0)), source_width - lado_int))
        y = max(0, min(int(round(cy - lado_int / 2.0)), source_height - lado_int))
        return (x, y, lado_int, lado_int)
    if lado_int <= source_height:
        y = max(0, min(int(round(cy - lado_int / 2.0)), source_height - lado_int))
        return (0, y, source_width, lado_int)
    return (0, 0, source_width, source_height)
