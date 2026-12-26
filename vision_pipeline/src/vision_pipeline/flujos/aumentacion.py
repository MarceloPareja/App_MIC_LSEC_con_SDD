"""Aumentación geométrica determinista de secuencias de keypoints.

Las transformaciones se aplican sobre copias de ``Secuencia`` antes de
``preparar_secuencia`` y solo a muestras de entrenamiento. No modifica el
dataset original ni introduce evidencia nueva en puntos ausentes.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from ..clasificacion.datos import Cuadro, Punto, Secuencia
from .comun import hash_canonico

TECNICAS_DISPONIBLES = (
    "espejado_horizontal",
    "rotacion_ligera",
    "traslacion",
    "escala",
)
TECNICAS_POSPUESTAS = ("rotacion_perspectiva", "rotacion_articulaciones")

_PARES_LADOS = {
    "left_shoulder": "right_shoulder",
    "right_shoulder": "left_shoulder",
    "left_elbow": "right_elbow",
    "right_elbow": "left_elbow",
    "left_wrist": "right_wrist",
    "right_wrist": "left_wrist",
    "left_hip": "right_hip",
    "right_hip": "left_hip",
}


@dataclass
class MuestraAumentada:
    """Copia aumentada de una secuencia con su trazabilidad."""

    secuencia: Secuencia
    tecnicas: tuple[str, ...]
    sub_semilla: int
    identidad_original: str


def validar_tecnicas(tecnicas: list[str] | tuple[str, ...]) -> list[str]:
    """Valida técnicas únicas del catálogo y rechaza las pospuestas."""

    lista = list(tecnicas)
    if len(set(lista)) != len(lista):
        raise ValueError("Las técnicas de aumentación no pueden repetirse")
    for tecnica in lista:
        if tecnica in TECNICAS_POSPUESTAS:
            raise ValueError(
                f"Técnica de aumentación pospuesta y no disponible en esta versión: {tecnica!r}"
            )
        if tecnica not in TECNICAS_DISPONIBLES:
            raise ValueError(
                f"Técnica de aumentación desconocida: {tecnica!r}; "
                f"admitidas: {', '.join(TECNICAS_DISPONIBLES)}"
            )
    return lista


def parametros_efectivos(
    tecnicas: list[str] | tuple[str, ...],
    parametros: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, float]]:
    """Devuelve parámetros validados con valores por defecto explícitos."""

    datos = dict(parametros or {})
    efectivos: dict[str, dict[str, float]] = {}
    for tecnica in validar_tecnicas(tecnicas):
        valores = dict(datos.get(tecnica, {}))
        if tecnica == "espejado_horizontal":
            if valores:
                raise ValueError("espejado_horizontal no admite parámetros")
            efectivos[tecnica] = {}
        elif tecnica == "rotacion_ligera":
            extras = set(valores) - {"angulo_max_grados"}
            if extras:
                raise ValueError(
                    f"Parámetros no permitidos en rotacion_ligera: {sorted(extras)}"
                )
            angulo = float(valores.get("angulo_max_grados", 14.0))
            if not math.isfinite(angulo) or not (0 < angulo < 15):
                raise ValueError("rotacion_ligera.angulo_max_grados debe estar en (0, 15)")
            efectivos[tecnica] = {"angulo_max_grados": angulo}
        elif tecnica == "traslacion":
            extras = set(valores) - {"max_px_x", "max_px_y"}
            if extras:
                raise ValueError(
                    f"Parámetros no permitidos en traslacion: {sorted(extras)}"
                )
            x = float(valores.get("max_px_x", 15.0))
            y = float(valores.get("max_px_y", 15.0))
            if not (math.isfinite(x) and 0 < x <= 15):
                raise ValueError("traslacion.max_px_x debe estar en (0, 15]")
            if not (math.isfinite(y) and 0 < y <= 15):
                raise ValueError("traslacion.max_px_y debe estar en (0, 15]")
            efectivos[tecnica] = {"max_px_x": x, "max_px_y": y}
        elif tecnica == "escala":
            extras = set(valores) - {"factor_min", "factor_max"}
            if extras:
                raise ValueError(f"Parámetros no permitidos en escala: {sorted(extras)}")
            minimo = float(valores.get("factor_min", 0.85))
            maximo = float(valores.get("factor_max", 1.15))
            if not (
                math.isfinite(minimo)
                and math.isfinite(maximo)
                and 0.85 <= minimo <= 1.0 <= maximo <= 1.15
            ):
                raise ValueError(
                    "escala exige 0.85 <= factor_min <= 1 <= factor_max <= 1.15"
                )
            efectivos[tecnica] = {"factor_min": minimo, "factor_max": maximo}
    return efectivos


def derivar_sub_semilla(
    semilla: int,
    tecnicas: tuple[str, ...] | list[str],
    identidad: str,
    parametros: dict[str, Any],
) -> int:
    """Sub-semilla determinista a partir de semilla, subconjunto, muestra y parámetros."""

    material = {
        "semilla": int(semilla),
        "tecnicas": list(tecnicas),
        "identidad": str(identidad),
        "parametros": parametros,
    }
    digest = hash_canonico(material)
    return int(digest[:16], 16)


def _swap_name(nombre: str) -> str:
    if nombre in _PARES_LADOS:
        return _PARES_LADOS[nombre]
    if nombre.startswith("left_"):
        return "right_" + nombre[len("left_") :]
    if nombre.startswith("right_"):
        return "left_" + nombre[len("right_") :]
    return nombre


def _centro_hombros(cuadro: Cuadro) -> tuple[float, float]:
    puntos = {p.nombre: p for p in cuadro.grupos.get("pose", [])}
    izq = puntos.get("left_shoulder")
    der = puntos.get("right_shoulder")
    if izq is not None and der is not None and not izq.ausente and not der.ausente:
        return ((izq.x + der.x) / 2.0, (izq.y + der.y) / 2.0)
    return (0.5, 0.5)


def _transformar_punto(
    punto: Punto,
    tecnica: str,
    *,
    cuadro: Cuadro,
    valores: dict[str, float],
    muestras: dict[str, float],
    centro: tuple[float, float],
) -> Punto:
    if punto.ausente:
        return punto.model_copy(deep=True)
    x, y = float(punto.x), float(punto.y)
    cx, cy = centro
    if tecnica == "espejado_horizontal":
        x = 1.0 - x
    elif tecnica == "rotacion_ligera":
        angulo = math.radians(muestras["angulo"])
        ancho = max(1, int(cuadro.ancho))
        alto = max(1, int(cuadro.alto))
        aspecto = ancho / alto
        dx = (x - cx) * aspecto
        dy = y - cy
        cos_a, sin_a = math.cos(angulo), math.sin(angulo)
        x = cx + (dx * cos_a - dy * sin_a) / aspecto
        y = cy + (dx * sin_a + dy * cos_a)
    elif tecnica == "traslacion":
        x = x + muestras["dx_px"] / max(1, int(cuadro.ancho))
        y = y + muestras["dy_px"] / max(1, int(cuadro.alto))
    elif tecnica == "escala":
        factor = muestras["factor"]
        x = cx + (x - cx) * factor
        y = cy + (y - cy) * factor
    fuera = x < 0.0 or x > 1.0 or y < 0.0 or y > 1.0
    actualizado = punto.model_copy(
        update={
            "x": float(x),
            "y": float(y),
            "fuera_de_cuadro": bool(punto.fuera_de_cuadro or fuera),
        }
    )
    return actualizado


def _aplicar_espejado(cuadro: Cuadro) -> Cuadro:
    grupos: dict[str, list[Punto]] = {}
    for grupo, puntos in cuadro.grupos.items():
        nuevo_grupo = grupo
        if grupo == "left_hand":
            nuevo_grupo = "right_hand"
        elif grupo == "right_hand":
            nuevo_grupo = "left_hand"
        transformados = []
        for punto in puntos:
            nombre = punto.nombre
            if nuevo_grupo == "face" or nombre.startswith("face_"):
                nuevo_nombre = nombre
            else:
                nuevo_nombre = _swap_name(nombre)
            if punto.ausente:
                transformados.append(punto.model_copy(update={"nombre": nuevo_nombre}))
                continue
            x = 1.0 - float(punto.x)
            transformados.append(
                punto.model_copy(update={"nombre": nuevo_nombre, "x": float(x)})
            )
        grupos[nuevo_grupo] = transformados
    return cuadro.model_copy(update={"grupos": grupos})


def _aplicar_tecnica(
    cuadro: Cuadro,
    tecnica: str,
    valores: dict[str, float],
    muestras: dict[str, float],
) -> Cuadro:
    if tecnica == "espejado_horizontal":
        return _aplicar_espejado(cuadro)
    centro = _centro_hombros(cuadro)
    grupos: dict[str, list[Punto]] = {}
    for grupo, puntos in cuadro.grupos.items():
        grupos[grupo] = [
            _transformar_punto(
                punto,
                tecnica,
                cuadro=cuadro,
                valores=valores,
                muestras=muestras,
                centro=centro,
            )
            for punto in puntos
        ]
    return cuadro.model_copy(update={"grupos": grupos})


def _muestrear_parametros(
    tecnica: str, valores: dict[str, float], rng: random.Random
) -> dict[str, float]:
    if tecnica == "rotacion_ligera":
        maximo = float(valores.get("angulo_max_grados", 14.0))
        return {"angulo": rng.uniform(-maximo, maximo)}
    if tecnica == "traslacion":
        max_x = float(valores.get("max_px_x", 15.0))
        max_y = float(valores.get("max_px_y", 15.0))
        return {
            "dx_px": rng.uniform(-max_x, max_x),
            "dy_px": rng.uniform(-max_y, max_y),
        }
    if tecnica == "escala":
        minimo = float(valores.get("factor_min", 0.85))
        maximo = float(valores.get("factor_max", 1.15))
        return {"factor": rng.uniform(minimo, maximo)}
    return {}


def aplicar_subconjunto(
    secuencia: Secuencia,
    tecnicas: tuple[str, ...] | list[str],
    parametros: dict[str, dict[str, Any]] | None,
    *,
    sub_semilla: int,
) -> Secuencia:
    """Aplica una lista ordenada de técnicas a una copia de la secuencia."""

    efectivos = parametros_efectivos(tecnicas, parametros)
    rng = random.Random(int(sub_semilla))
    # Se muestrea un parámetro por técnica para toda la secuencia, preservando
    # la coherencia temporal de la transformación.
    muestras = {
        tecnica: _muestrear_parametros(tecnica, efectivos[tecnica], rng)
        for tecnica in tecnicas
    }
    cuadros: list[Cuadro] = []
    for cuadro in secuencia.cuadros:
        actual = cuadro.model_copy(deep=True)
        for tecnica in tecnicas:
            actual = _aplicar_tecnica(
                actual, tecnica, efectivos[tecnica], muestras[tecnica]
            )
        cuadros.append(actual)
    sufijo = "+".join(tecnicas)
    nombre = f"{secuencia.secuencia_id}__aum_{sufijo}"
    return secuencia.model_copy(
        update={
            "secuencia_id": nombre,
            "cuadros": cuadros,
            "aumentada": True,
            "tecnicas_aumentacion": list(tecnicas),
            "secuencia_original_id": secuencia.secuencia_id,
        }
    )


def generar_aumentadas(
    secuencia: Secuencia,
    tecnicas: list[str] | tuple[str, ...],
    parametros: dict[str, dict[str, Any]] | None = None,
    *,
    semilla: int = 42,
    identidad: str | None = None,
) -> list[MuestraAumentada]:
    """Genera ``2^k - 1`` copias, una por subconjunto no vacío en orden."""

    lista = validar_tecnicas(tecnicas)
    if not lista:
        return []
    efectivos = parametros_efectivos(lista, parametros)
    identidad_muestra = str(
        identidad
        or secuencia.secuencia_id
        or secuencia.sample_id
        or ""
    )
    resultado: list[MuestraAumentada] = []
    k = len(lista)
    for mascara in range(1, 1 << k):
        subconjunto = tuple(
            lista[i] for i in range(k) if mascara & (1 << i)
        )
        sub_parametros = {t: efectivos[t] for t in subconjunto}
        sub_semilla = derivar_sub_semilla(
            semilla, subconjunto, identidad_muestra, sub_parametros
        )
        copia = aplicar_subconjunto(
            secuencia,
            subconjunto,
            parametros,
            sub_semilla=sub_semilla,
        )
        resultado.append(
            MuestraAumentada(
                secuencia=copia,
                tecnicas=subconjunto,
                sub_semilla=sub_semilla,
                identidad_original=identidad_muestra,
            )
        )
    return resultado
