"""Selección temporal, normalización por hombros y máscaras de cobertura."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .datos import (
    Cuadro,
    ErrorSecuenciaInvalida,
    Punto,
    Secuencia,
    cargar_configuracion,
    orden_puntos_estandar,
)

GRUPOS_BASE = ("pose", "face", "left_hand", "right_hand")
NOMBRES_POSE = {
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
}


@dataclass
class SecuenciaPreparada:
    """Tensor float32 [10, 450] y máscaras asociadas a una secuencia."""

    secuencia_id: str
    tensor: np.ndarray
    mascara: np.ndarray
    cobertura: float
    cobertura_por_grupo: dict[str, float]
    indices_seleccionados: list[int]
    estado: str = "valida"
    motivo: str | None = None
    puntos_ordenados: list[str] = field(default_factory=list)

    def tensor_lote(self) -> np.ndarray:
        return self.tensor[np.newaxis, :, :].astype(np.float32)


def seleccionar_indices(cantidad: int, pasos: int = 10) -> list[int]:
    """Selecciona ``pasos`` índices con redondeo de i*(N-1)/(pasos-1)."""

    if cantidad < 2:
        raise ErrorSecuenciaInvalida("Se requieren al menos dos cuadros para interpolar pasos")
    if pasos < 2:
        raise ErrorSecuenciaInvalida("pasos debe ser >= 2")
    if pasos > cantidad:
        raise ErrorSecuenciaInvalida(
            f"No se pueden seleccionar {pasos} pasos de {cantidad} cuadros sin duplicar"
        )
    return [int(math.floor(i * (cantidad - 1) / (pasos - 1) + 0.5)) for i in range(pasos)]


def _validar_grupos(cuadro: Cuadro) -> None:
    if not isinstance(cuadro.grupos, dict):
        raise ErrorSecuenciaInvalida(
            f"Cuadro {cuadro.indice}: grupos debe ser un objeto"
        )
    for grupo in GRUPOS_BASE:
        if grupo not in cuadro.grupos:
            raise ErrorSecuenciaInvalida(
                f"Cuadro {cuadro.indice}: falta el grupo Holistic {grupo}"
            )
        if not isinstance(cuadro.grupos[grupo], list):
            raise ErrorSecuenciaInvalida(
                f"Cuadro {cuadro.indice}: el grupo {grupo} debe ser una lista"
            )


def validar_secuencia(
    secuencia: Secuencia, config: dict[str, Any] | None = None
) -> None:
    """Valida estructura, orden temporal, dimensión y finitud de la secuencia."""

    datos = config if config is not None else cargar_configuracion()
    minimo = int(datos.get("cuadros_minimos", 10))
    maximo = int(datos.get("cuadros_maximos", 15))
    pasos = int(datos.get("pasos_temporales", 10))
    if not secuencia.secuencia_id:
        raise ErrorSecuenciaInvalida("La secuencia requiere secuencia_id")
    if not secuencia.cuadros:
        raise ErrorSecuenciaInvalida("La secuencia está vacía")
    if len(secuencia.cuadros) < minimo:
        raise ErrorSecuenciaInvalida(
            f"Secuencia insuficiente: {len(secuencia.cuadros)} cuadros; se requieren al menos {minimo}"
        )
    if len(secuencia.cuadros) > maximo:
        raise ErrorSecuenciaInvalida(
            f"Secuencia inválida: {len(secuencia.cuadros)} cuadros; el máximo es {maximo}"
        )
    if len(secuencia.cuadros) < pasos:
        raise ErrorSecuenciaInvalida(
            f"Secuencia insuficiente: se requieren {pasos} pasos temporales"
        )
    indices: set[int] = set()
    tiempo_anterior: float | None = None
    for posicion, cuadro in enumerate(secuencia.cuadros):
        if isinstance(cuadro.indice, bool) or not isinstance(cuadro.indice, int):
            raise ErrorSecuenciaInvalida(f"Cuadro {posicion}: índice debe ser entero")
        if cuadro.indice < 0:
            raise ErrorSecuenciaInvalida(f"Cuadro {posicion}: índice negativo")
        if cuadro.indice in indices:
            raise ErrorSecuenciaInvalida(f"Índice de cuadro duplicado: {cuadro.indice}")
        indices.add(cuadro.indice)
        if not math.isfinite(cuadro.tiempo_ms):
            raise ErrorSecuenciaInvalida(
                f"Cuadro {cuadro.indice}: timestamp_ms no es finito"
            )
        if tiempo_anterior is not None and cuadro.tiempo_ms <= tiempo_anterior:
            raise ErrorSecuenciaInvalida(
                "Los tiempos de los cuadros deben ser estrictamente crecientes"
            )
        tiempo_anterior = cuadro.tiempo_ms
        if cuadro.ancho <= 0 or cuadro.alto <= 0:
            raise ErrorSecuenciaInvalida(
                f"Cuadro {cuadro.indice}: dimensiones procesadas inválidas"
            )
        _validar_grupos(cuadro)
        for grupo, puntos in cuadro.grupos.items():
            if not isinstance(grupo, str):
                raise ErrorSecuenciaInvalida("Nombre de grupo inválido")
            nombres: set[str] = set()
            for punto in puntos:
                if not isinstance(punto, Punto):
                    raise ErrorSecuenciaInvalida(
                        f"Cuadro {cuadro.indice}: punto inválido en {grupo}"
                    )
                if punto.nombre in nombres:
                    raise ErrorSecuenciaInvalida(
                        f"Cuadro {cuadro.indice}: nombre duplicado {punto.nombre} en {grupo}"
                    )
                nombres.add(punto.nombre)
                for campo in ("x", "y", "z", "visibilidad"):
                    valor = getattr(punto, campo)
                    if not isinstance(valor, (int, float)) or not math.isfinite(valor):
                        raise ErrorSecuenciaInvalida(
                            f"Cuadro {cuadro.indice}: valor no finito en {punto.nombre}.{campo}"
                        )
                if punto.presencia is not None and not math.isfinite(punto.presencia):
                    raise ErrorSecuenciaInvalida(
                        f"Cuadro {cuadro.indice}: presencia no finita en {punto.nombre}"
                    )


def _grupo_de_nombre(nombre: str) -> str:
    if nombre.startswith("left_hand_"):
        return "left_hand"
    if nombre.startswith("right_hand_"):
        return "right_hand"
    if nombre.startswith("face_"):
        return "face"
    return "pose"


def _mapa_puntos(cuadro: Cuadro) -> dict[str, Punto]:
    mapa: dict[str, Punto] = {}
    for grupo in GRUPOS_BASE:
        for punto in cuadro.grupos.get(grupo, []):
            mapa[punto.nombre] = punto
    return mapa


def _escala_hombros(
    cuadro: Cuadro, config: dict[str, Any]
) -> tuple[float, float, float, bool]:
    """Devuelve centro (cx, cy), escala en píxeles y si hay hombros válidos."""

    normalizacion = config.get("normalizacion", {})
    visibilidad_min = float(normalizacion.get("mascara_visibilidad_minima", 0.0))
    epsilon = float(normalizacion.get("epsilon_escala", 1e-6))
    mapa = _mapa_puntos(cuadro)
    izquierdo = mapa.get("left_shoulder")
    derecho = mapa.get("right_shoulder")
    if (
        izquierdo is None
        or derecho is None
        or not izquierdo.es_valido(visibilidad_min)
        or not derecho.es_valido(visibilidad_min)
    ):
        return 0.0, 0.0, 0.0, False
    xi, yi = izquierdo.x * cuadro.ancho, izquierdo.y * cuadro.alto
    xd, yd = derecho.x * cuadro.ancho, derecho.y * cuadro.alto
    escala = math.hypot(xi - xd, yi - yd)
    if not math.isfinite(escala) or escala <= epsilon:
        return 0.0, 0.0, 0.0, False
    return (xi + xd) / 2.0, (yi + yd) / 2.0, escala, True


def preparar_secuencia(
    secuencia: Secuencia,
    config: dict[str, Any] | None = None,
    orden_puntos: dict[str, list[str]] | None = None,
) -> SecuenciaPreparada:
    """Convierte una secuencia en tensor y máscaras normalizados y deterministas."""

    datos = config if config is not None else cargar_configuracion()
    if orden_puntos is None:
        orden = orden_puntos_estandar(datos)
    else:
        orden = {
            "manos_brazos": list(orden_puntos["manos_brazos"]),
            "cara_torso": list(orden_puntos["cara_torso"]),
        }
        if len(orden["manos_brazos"]) != 48 or len(orden["cara_torso"]) != 42:
            raise ErrorSecuenciaInvalida(
                "orden_puntos debe contener 48 puntos de manos/brazos y 42 de cara/torso"
            )
    validar_secuencia(secuencia, datos)
    pasos = int(datos.get("pasos_temporales", 10))
    valores_por_punto = int(datos.get("valores_por_punto", 5))
    if valores_por_punto != 5:
        raise ErrorSecuenciaInvalida("El contrato exige cinco valores por punto")
    nombres = orden["manos_brazos"] + orden["cara_torso"]
    if (
        len(set(orden["manos_brazos"])) != len(orden["manos_brazos"])
        or len(set(orden["cara_torso"])) != len(orden["cara_torso"])
    ):
        raise ErrorSecuenciaInvalida("orden_puntos contiene nombres duplicados dentro de un grupo")
    cantidad_puntos = len(nombres)
    dimension = cantidad_puntos * valores_por_punto
    if dimension != 450:
        raise ErrorSecuenciaInvalida(
            f"Dimensión de entrada inválida: {dimension}; se esperan 450 valores por paso"
        )
    indices = seleccionar_indices(len(secuencia.cuadros), pasos)
    tensor = np.zeros((pasos, dimension), dtype=np.float32)
    mascara = np.zeros((pasos, cantidad_puntos), dtype=np.float32)
    normalizacion = datos.get("normalizacion", {})
    visibilidad_min = float(normalizacion.get("mascara_visibilidad_minima", 0.0))

    # Conteos únicos por grupo para cobertura (pose usa 8 puntos del contrato).
    nombres_pose = [n for n in nombres if _grupo_de_nombre(n) == "pose"]
    pose_unicos = list(dict.fromkeys(nombres_pose))
    nombres_por_grupo = {
        "pose": pose_unicos,
        "face": [n for n in nombres if _grupo_de_nombre(n) == "face"],
        "left_hand": [n for n in nombres if _grupo_de_nombre(n) == "left_hand"],
        "right_hand": [n for n in nombres if _grupo_de_nombre(n) == "right_hand"],
    }
    grupo_de = {nombre: _grupo_de_nombre(nombre) for nombre in nombres}
    validos_unicos: dict[str, set[str]] = {g: set() for g in GRUPOS_BASE}
    total_validos_tensor = 0
    pasos_con_hombros = 0

    for paso, indice in enumerate(indices):
        cuadro = secuencia.cuadros[indice]
        cx, cy, escala, hombros_validos = _escala_hombros(cuadro, datos)
        if hombros_validos:
            pasos_con_hombros += 1
        mapa = _mapa_puntos(cuadro)
        for posicion_punto, nombre in enumerate(nombres):
            punto = mapa.get(nombre)
            if punto is None or not hombros_validos or not punto.es_valido(visibilidad_min):
                # Ausente o sin evidencia geométrica: cinco ceros y máscara cero.
                continue
            x_norm = (punto.x * cuadro.ancho - cx) / escala
            y_norm = (punto.y * cuadro.alto - cy) / escala
            # z conserva la convención relativa del grupo; se lleva a unidades
            # de altura y se divide por la distancia de hombros.
            z_norm = punto.z * (cuadro.ancho / cuadro.alto) / (escala / cuadro.alto)
            if not (math.isfinite(x_norm) and math.isfinite(y_norm) and math.isfinite(z_norm)):
                raise ErrorSecuenciaInvalida(
                    f"Cuadro {cuadro.indice}: normalización no finita en {nombre}"
                )
            inicio = posicion_punto * valores_por_punto
            tensor[paso, inicio : inicio + 5] = np.array(
                [x_norm, y_norm, z_norm, punto.visibilidad, 1.0], dtype=np.float32
            )
            mascara[paso, posicion_punto] = 1.0
            total_validos_tensor += 1
            validos_unicos[grupo_de[nombre]].add(nombre)

    # La cobertura por grupo debe considerar validez por paso, no solo nombres.
    conteo_grupo = {g: 0 for g in GRUPOS_BASE}
    for paso, indice in enumerate(indices):
        cuadro = secuencia.cuadros[indice]
        mapa = _mapa_puntos(cuadro)
        _, _, _, hombros_validos = _escala_hombros(cuadro, datos)
        if not hombros_validos:
            continue
        for grupo in GRUPOS_BASE:
            for nombre in nombres_por_grupo[grupo]:
                punto = mapa.get(nombre)
                if punto is not None and punto.es_valido(visibilidad_min):
                    conteo_grupo[grupo] += 1
    coberturas: dict[str, float] = {}
    for grupo in GRUPOS_BASE:
        esperado = len(nombres_por_grupo[grupo]) * pasos
        coberturas[grupo] = (
            float(conteo_grupo[grupo] / esperado) if esperado > 0 else 0.0
        )
    esperado_manos = (len(nombres_por_grupo["left_hand"]) + len(nombres_por_grupo["right_hand"])) * pasos
    coberturas["manos"] = (
        float((conteo_grupo["left_hand"] + conteo_grupo["right_hand"]) / esperado_manos)
        if esperado_manos > 0
        else 0.0
    )
    coberturas["hombros"] = float(pasos_con_hombros / pasos)
    cobertura_global = (
        float(total_validos_tensor / (cantidad_puntos * pasos))
        if cantidad_puntos > 0
        else 0.0
    )
    coberturas["global"] = cobertura_global
    return SecuenciaPreparada(
        secuencia_id=secuencia.secuencia_id,
        tensor=tensor,
        mascara=mascara,
        cobertura=cobertura_global,
        cobertura_por_grupo=coberturas,
        indices_seleccionados=indices,
        puntos_ordenados=nombres,
    )
