"""Recortes de regiones de manos y cara sin renderizar esqueletos."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .datos import (
    ErrorModoRegiones,
    Punto,
    Secuencia,
    cargar_configuracion,
)
from .preparacion import seleccionar_indices, validar_secuencia

REGIONES_POR_DEFECTO = ("left_hand", "right_hand", "face")
VERSION_PREPROCESAMIENTO = "gray-pad-v1"


def _puntos_validos(puntos: list[Punto]) -> list[Punto]:
    return [p for p in puntos if p.es_valido(0.0)]


def _caja_region(
    puntos: list[Punto],
    ancho: int,
    alto: int,
    margen: float,
) -> tuple[int, int, int, int] | None:
    """Calcula una caja envolvente en píxeles expandida por margen relativo."""

    validos = _puntos_validos(puntos)
    if not validos:
        return None
    xs = [p.x * ancho for p in validos]
    ys = [p.y * alto for p in validos]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    ancho_caja = max(x1 - x0, 1.0)
    alto_caja = max(y1 - y0, 1.0)
    dx = ancho_caja * margen
    dy = alto_caja * margen
    x0 = int(math.floor(max(0.0, x0 - dx)))
    y0 = int(math.floor(max(0.0, y0 - dy)))
    x1 = int(math.ceil(min(float(ancho), x1 + dx)))
    y1 = int(math.ceil(min(float(alto), y1 + dy)))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _recortar_y_rellenar(
    imagen: np.ndarray,
    caja: tuple[int, int, int, int],
    tamano: int,
) -> np.ndarray:
    """Recorta, rellena a cuadrado sin deformar y redimensiona a ``tamano``."""

    import cv2

    x0, y0, x1, y1 = caja
    recorte = imagen[y0:y1, x0:x1]
    alto, ancho = recorte.shape[:2]
    lado = max(alto, ancho)
    lienzo = np.zeros((lado, lado), dtype=np.uint8)
    desplazamiento_y = (lado - alto) // 2
    desplazamiento_x = (lado - ancho) // 2
    lienzo[
        desplazamiento_y : desplazamiento_y + alto,
        desplazamiento_x : desplazamiento_x + ancho,
    ] = recorte
    return cv2.resize(lienzo, (tamano, tamano), interpolation=cv2.INTER_AREA)


def _leer_gris(ruta_imagen: str | None, contexto: str) -> np.ndarray:
    import cv2

    if not ruta_imagen:
        raise ErrorModoRegiones(f"{contexto}: imagen alineada ausente para el modo regiones")
    ruta = Path(ruta_imagen)
    if not ruta.is_file():
        raise ErrorModoRegiones(
            f"{contexto}: no existe la imagen alineada {ruta} requerida por el modo regiones"
        )
    imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    if imagen is None:
        raise ErrorModoRegiones(
            f"{contexto}: no se pudo leer la imagen alineada {ruta}"
        )
    return cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)


def recortar_regiones(
    secuencia: Secuencia,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve regiones float32 [10, 3, 32, 32, 1] y máscara [10, 3].

    Las regiones se extraen de imágenes de keyframes sin esqueleto dibujado y
    alineadas con los puntos. Una región ausente se rellena con ceros y máscara
    cero; una imagen ausente o renderizada es un error del modo regiones.
    """

    datos = config if config is not None else cargar_configuracion()
    validar_secuencia(secuencia, datos)
    if secuencia.renderizada:
        raise ErrorModoRegiones(
            "La secuencia contiene imágenes renderizadas con esqueleto; "
            "se requiere una copia anterior al renderizado"
        )
    regiones_cfg = datos.get("regiones", {})
    tamano = int(regiones_cfg.get("tamano", 32))
    margen = float(regiones_cfg.get("margen", 0.25))
    nombres = tuple(regiones_cfg.get("nombres", REGIONES_POR_DEFECTO))
    if tamano <= 0:
        raise ErrorModoRegiones("regiones.tamano debe ser positivo")
    if margen < 0:
        raise ErrorModoRegiones("regiones.margen no puede ser negativo")
    if set(nombres) != set(REGIONES_POR_DEFECTO) or len(nombres) != 3:
        raise ErrorModoRegiones(
            "regiones.nombres debe contener exactamente left_hand, right_hand y face"
        )
    pasos = int(datos.get("pasos_temporales", 10))
    indices = seleccionar_indices(len(secuencia.cuadros), pasos)
    regiones = np.zeros((pasos, len(nombres), tamano, tamano, 1), dtype=np.float32)
    mascara = np.zeros((pasos, len(nombres)), dtype=np.float32)
    for paso, indice in enumerate(indices):
        cuadro = secuencia.cuadros[indice]
        if cuadro.renderizada:
            raise ErrorModoRegiones(
                f"Cuadro {cuadro.indice}: imagen marcada como renderizada con esqueleto"
            )
        gris = _leer_gris(cuadro.imagen, f"Cuadro {cuadro.indice}")
        for posicion_region, nombre in enumerate(nombres):
            puntos = cuadro.grupos.get(nombre, [])
            caja = _caja_region(puntos, cuadro.ancho, cuadro.alto, margen)
            if caja is None:
                # Mano o cara ausente: relleno cero y máscara cero.
                continue
            recorte = _recortar_y_rellenar(gris, caja, tamano)
            regiones[paso, posicion_region, :, :, 0] = (
                recorte.astype(np.float32) / 255.0
            )
            mascara[paso, posicion_region] = 1.0
    return regiones, mascara
