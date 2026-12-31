"""Aumentación dirigida on-the-fly sincronizada para keyframes y keypoints."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from pydantic import BaseModel, Field

from .config import ConfiguracionAumentacion
from .dataset import Keypoint3D, SampleRecord
from .preprocessing import IDX_LEFT_SHOULDER, IDX_RIGHT_SHOULDER


@dataclass(frozen=True)
class EspecificacionSintetica:
    """Elemento del plan de entrenamiento de una época."""

    sample_id: str
    class_label: str
    es_sintetica: bool
    indice_replica: int
    sub_semilla: int


class RegistroAumentacionPliegue(BaseModel):
    """Estadísticas de aumentación acumuladas para un pliegue."""

    pliegue: int = Field(ge=0)
    objetivo_por_clase: int = Field(ge=2)
    sinteticas_por_clase_por_epoca: dict[str, int] = Field(default_factory=dict)
    total_sinteticas_generadas: int = Field(default=0, ge=0)
    frecuencia_tecnicas: dict[str, int] = Field(default_factory=dict)


def derivar_sub_semilla(
    seed: int,
    *,
    pliegue: int,
    epoca: int,
    sample_id: str,
    indice_replica: int,
) -> int:
    """Deriva una sub-semilla determinista de 64 bits."""

    clave = f"{int(seed)}|{int(pliegue)}|{int(epoca)}|{sample_id}|{int(indice_replica)}"
    digest = hashlib.sha256(clave.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def planificar_epoca(
    muestras_entrenamiento: list[SampleRecord],
    config: ConfiguracionAumentacion,
    *,
    seed: int,
    pliegue: int,
    epoca: int,
) -> list[EspecificacionSintetica]:
    """Construye la lista barajada de muestras base y sintéticas para una época.

    Para cada clase con ``n < objetivo_por_clase``, genera exactamente
    ``objetivo_por_clase - n`` especificaciones sintéticas a partir de las muestras
    base de entrenamiento del pliegue.
    """

    por_clase: dict[str, list[SampleRecord]] = defaultdict(list)
    for muestra in muestras_entrenamiento:
        por_clase[muestra.class_label].append(muestra)

    plan: list[EspecificacionSintetica] = []
    for label in sorted(por_clase):
        base = sorted(por_clase[label], key=lambda s: s.sample_id)
        for muestra in base:
            plan.append(
                EspecificacionSintetica(
                    sample_id=muestra.sample_id,
                    class_label=label,
                    es_sintetica=False,
                    indice_replica=0,
                    sub_semilla=derivar_sub_semilla(
                        seed,
                        pliegue=pliegue,
                        epoca=epoca,
                        sample_id=muestra.sample_id,
                        indice_replica=0,
                    ),
                )
            )
        if not config.activa:
            continue
        deficit = max(0, int(config.objetivo_por_clase) - len(base))
        if deficit <= 0:
            continue
        rng_clase = random.Random(
            derivar_sub_semilla(
                seed,
                pliegue=pliegue,
                epoca=epoca,
                sample_id=f"__clase__:{label}",
                indice_replica=0,
            )
        )
        for replica in range(1, deficit + 1):
            origen = rng_clase.choice(base)
            plan.append(
                EspecificacionSintetica(
                    sample_id=origen.sample_id,
                    class_label=label,
                    es_sintetica=True,
                    indice_replica=replica,
                    sub_semilla=derivar_sub_semilla(
                        seed,
                        pliegue=pliegue,
                        epoca=epoca,
                        sample_id=origen.sample_id,
                        indice_replica=replica,
                    ),
                )
            )

    rng_barajado = random.Random(
        derivar_sub_semilla(
            seed,
            pliegue=pliegue,
            epoca=epoca,
            sample_id="__barajado__",
            indice_replica=0,
        )
    )
    rng_barajado.shuffle(plan)
    return plan


def _centro_hombros(grupos: dict[str, list[Keypoint3D]]) -> tuple[float, float]:
    pose = {p.name: p for p in grupos.get("pose", [])}
    izq = pose.get("left_shoulder")
    der = pose.get("right_shoulder")
    if (
        izq is not None
        and der is not None
        and not izq.out_of_frame
        and not der.out_of_frame
        and izq.visibility > 0.0
        and der.visibility > 0.0
    ):
        return ((float(izq.x) + float(der.x)) / 2.0, (float(izq.y) + float(der.y)) / 2.0)
    return (0.5, 0.5)


def _aplicar_afin(
    imagenes: np.ndarray,
    grupos_frames: list[dict[str, list[Keypoint3D]]],
    matriz: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, list[Keypoint3D]]]]:
    n_frames, height, width = imagenes.shape
    salida_img = np.empty_like(imagenes)
    for idx in range(n_frames):
        salida_img[idx] = cv2.warpAffine(
            imagenes[idx],
            matriz,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    denom_x = max(1.0, float(width - 1))
    denom_y = max(1.0, float(height - 1))
    a, b, tx = float(matriz[0, 0]), float(matriz[0, 1]), float(matriz[0, 2])
    c, d, ty = float(matriz[1, 0]), float(matriz[1, 1]), float(matriz[1, 2])

    salida_grupos: list[dict[str, list[Keypoint3D]]] = []
    for grupos in grupos_frames:
        nuevos_grupos: dict[str, list[Keypoint3D]] = {}
        for nombre_grupo, puntos in grupos.items():
            nuevos_puntos: list[Keypoint3D] = []
            for punto in puntos:
                if punto.out_of_frame:
                    nuevos_puntos.append(punto.model_copy())
                    continue
                px = float(punto.x) * denom_x
                py = float(punto.y) * denom_y
                nx = (a * px + b * py + tx) / denom_x
                ny = (c * px + d * py + ty) / denom_y
                fuera = nx < 0.0 or nx > 1.0 or ny < 0.0 or ny > 1.0
                nuevos_puntos.append(
                    punto.model_copy(
                        update={
                            "x": float(nx),
                            "y": float(ny),
                            "out_of_frame": bool(punto.out_of_frame or fuera),
                        }
                    )
                )
            nuevos_grupos[nombre_grupo] = nuevos_puntos
        salida_grupos.append(nuevos_grupos)

    return np.clip(salida_img, 0.0, 1.0), salida_grupos


def _aplicar_ruido_gaussiano(
    imagenes: np.ndarray,
    grupos_frames: list[dict[str, list[Keypoint3D]]],
    rng_np: np.random.Generator,
    sigma_img_max: float,
    sigma_kp_max: float,
) -> tuple[np.ndarray, list[dict[str, list[Keypoint3D]]]]:
    sigma_img = float(rng_np.uniform(0.25 * sigma_img_max, sigma_img_max))
    ruido_img = rng_np.normal(0.0, sigma_img, size=imagenes.shape).astype(np.float32)
    salida_img = np.clip(imagenes + ruido_img, 0.0, 1.0)

    sigma_kp = float(rng_np.uniform(0.25 * sigma_kp_max, sigma_kp_max))
    salida_grupos: list[dict[str, list[Keypoint3D]]] = []
    for grupos in grupos_frames:
        nuevos_grupos: dict[str, list[Keypoint3D]] = {}
        for nombre_grupo, puntos in grupos.items():
            nuevos_puntos: list[Keypoint3D] = []
            for punto in puntos:
                if punto.out_of_frame:
                    nuevos_puntos.append(punto.model_copy())
                    continue
                dx = float(rng_np.normal(0.0, sigma_kp))
                dy = float(rng_np.normal(0.0, sigma_kp))
                nx = float(np.clip(float(punto.x) + dx, 0.0, 1.0))
                ny = float(np.clip(float(punto.y) + dy, 0.0, 1.0))
                nuevos_puntos.append(punto.model_copy(update={"x": nx, "y": ny}))
            nuevos_grupos[nombre_grupo] = nuevos_puntos
        salida_grupos.append(nuevos_grupos)

    return salida_img, salida_grupos


def _aplicar_cambio_contraste(
    imagenes: np.ndarray,
    rng_np: np.random.Generator,
    contraste_min: float,
    contraste_max: float,
) -> np.ndarray:
    alpha = float(rng_np.uniform(contraste_min, contraste_max))
    return np.clip(0.5 + alpha * (imagenes - 0.5), 0.0, 1.0).astype(np.float32)


def _centro_hombros_tensor(keypoints_crudos: np.ndarray) -> tuple[float, float]:
    if keypoints_crudos.shape[0] == 0:
        return (0.5, 0.5)
    izq = keypoints_crudos[0, IDX_LEFT_SHOULDER]
    der = keypoints_crudos[0, IDX_RIGHT_SHOULDER]
    if izq[4] < 0.5 and der[4] < 0.5 and izq[3] > 0.0 and der[3] > 0.0:
        return ((float(izq[0]) + float(der[0])) / 2.0, (float(izq[1]) + float(der[1])) / 2.0)
    return (0.5, 0.5)


def _aplicar_afin_tensor(
    imagenes: np.ndarray,
    keypoints_crudos: np.ndarray,
    matriz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_frames, height, width = imagenes.shape
    salida_img = np.empty_like(imagenes)
    for idx in range(n_frames):
        salida_img[idx] = cv2.warpAffine(
            imagenes[idx],
            matriz,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    denom_x = max(1.0, float(width - 1))
    denom_y = max(1.0, float(height - 1))
    a, b, tx = float(matriz[0, 0]), float(matriz[0, 1]), float(matriz[0, 2])
    c, d, ty = float(matriz[1, 0]), float(matriz[1, 1]), float(matriz[1, 2])

    salida_kp = keypoints_crudos.copy()
    en_cuadro = salida_kp[:, :, 4] < 0.5
    px = salida_kp[:, :, 0] * denom_x
    py = salida_kp[:, :, 1] * denom_y
    nx = (a * px + b * py + tx) / denom_x
    ny = (c * px + d * py + ty) / denom_y
    fuera = (nx < 0.0) | (nx > 1.0) | (ny < 0.0) | (ny > 1.0)

    salida_kp[:, :, 0] = np.where(en_cuadro, nx, salida_kp[:, :, 0])
    salida_kp[:, :, 1] = np.where(en_cuadro, ny, salida_kp[:, :, 1])
    salida_kp[:, :, 4] = np.where(en_cuadro & fuera, 1.0, salida_kp[:, :, 4])

    return np.clip(salida_img, 0.0, 1.0), salida_kp


def _aplicar_ruido_gaussiano_tensor(
    imagenes: np.ndarray,
    keypoints_crudos: np.ndarray,
    rng_np: np.random.Generator,
    sigma_img_max: float,
    sigma_kp_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    sigma_img = float(rng_np.uniform(0.25 * sigma_img_max, sigma_img_max))
    ruido_img = rng_np.normal(0.0, sigma_img, size=imagenes.shape).astype(np.float32)
    salida_img = np.clip(imagenes + ruido_img, 0.0, 1.0)

    sigma_kp = float(rng_np.uniform(0.25 * sigma_kp_max, sigma_kp_max))
    ruido_xy = rng_np.normal(
        0.0, sigma_kp, size=(keypoints_crudos.shape[0], keypoints_crudos.shape[1], 2)
    ).astype(np.float32)
    salida_kp = keypoints_crudos.copy()
    en_cuadro = salida_kp[:, :, 4] < 0.5
    salida_kp[:, :, 0] = np.where(
        en_cuadro, np.clip(salida_kp[:, :, 0] + ruido_xy[:, :, 0], 0.0, 1.0), salida_kp[:, :, 0]
    )
    salida_kp[:, :, 1] = np.where(
        en_cuadro, np.clip(salida_kp[:, :, 1] + ruido_xy[:, :, 1], 0.0, 1.0), salida_kp[:, :, 1]
    )
    return salida_img, salida_kp


def aplicar_pool_aleatorio_tensor(
    imagenes_uint8: np.ndarray,
    keypoints_crudos: np.ndarray,
    config: ConfiguracionAumentacion,
    sub_semilla: int,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Versión vectorizada de ``aplicar_pool_aleatorio`` sobre tensores ``(T, 57, 5)``."""

    rng_py = random.Random(int(sub_semilla))
    rng_np = np.random.default_rng(int(sub_semilla))

    imagenes = (imagenes_uint8.astype(np.float32) / 255.0).copy()
    kp_actuales = np.asarray(keypoints_crudos, dtype=np.float32).copy()

    disponibles = list(config.tecnicas)
    limite = min(int(config.max_transformaciones), len(disponibles))
    cantidad = rng_py.randint(1, limite)
    seleccionadas = tuple(rng_py.sample(disponibles, k=cantidad))

    _, height, width = imagenes.shape
    cx, cy = _centro_hombros_tensor(kp_actuales)
    centro_px = (cx * max(1.0, float(width - 1)), cy * max(1.0, float(height - 1)))

    for tecnica in seleccionadas:
        if tecnica == "rotacion_ligera":
            angulo = float(rng_np.uniform(-config.angulo_max_grados, config.angulo_max_grados))
            matriz = cv2.getRotationMatrix2D(centro_px, angulo, 1.0).astype(np.float32)
            imagenes, kp_actuales = _aplicar_afin_tensor(imagenes, kp_actuales, matriz)
        elif tecnica == "traslacion":
            dx = float(rng_np.uniform(-config.max_px_x, config.max_px_x))
            dy = float(rng_np.uniform(-config.max_px_y, config.max_px_y))
            matriz = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            imagenes, kp_actuales = _aplicar_afin_tensor(imagenes, kp_actuales, matriz)
        elif tecnica == "escala":
            factor = float(rng_np.uniform(config.escala_min, config.escala_max))
            matriz = cv2.getRotationMatrix2D(centro_px, 0.0, factor).astype(np.float32)
            imagenes, kp_actuales = _aplicar_afin_tensor(imagenes, kp_actuales, matriz)
        elif tecnica == "ruido_gaussiano":
            imagenes, kp_actuales = _aplicar_ruido_gaussiano_tensor(
                imagenes,
                kp_actuales,
                rng_np,
                config.ruido_imagen_sigma_max,
                config.ruido_keypoints_sigma_max,
            )
        elif tecnica == "cambio_contraste":
            imagenes = _aplicar_cambio_contraste(
                imagenes, rng_np, config.contraste_min, config.contraste_max
            )

    return np.clip(imagenes, 0.0, 1.0).astype(np.float32), kp_actuales, seleccionadas


def aplicar_pool_aleatorio(
    imagenes_uint8: np.ndarray,
    grupos_frames: np.ndarray | list[dict[str, list[Keypoint3D]]],
    config: ConfiguracionAumentacion,
    sub_semilla: int,
) -> tuple[np.ndarray, np.ndarray | list[dict[str, list[Keypoint3D]]], tuple[str, ...]]:
    """Aplica de 1 a ``max_transformaciones`` técnicas distintas del pool aleatorio.

    Acepta tanto tensores NumPy ``(T, 57, 5)`` (ruta rápida vectorizada) como listas de
    grupos ``Keypoint3D`` para compatibilidad con código y pruebas previas.
    """

    if isinstance(grupos_frames, np.ndarray):
        return aplicar_pool_aleatorio_tensor(imagenes_uint8, grupos_frames, config, sub_semilla)

    rng_py = random.Random(int(sub_semilla))
    rng_np = np.random.default_rng(int(sub_semilla))

    imagenes = (imagenes_uint8.astype(np.float32) / 255.0).copy()
    grupos_actuales: list[dict[str, list[Keypoint3D]]] = [
        {g: [p.model_copy() for p in pts] for g, pts in frame_g.items()}
        for frame_g in grupos_frames
    ]

    disponibles = list(config.tecnicas)
    limite = min(int(config.max_transformaciones), len(disponibles))
    cantidad = rng_py.randint(1, limite)
    seleccionadas = tuple(rng_py.sample(disponibles, k=cantidad))

    _, height, width = imagenes.shape
    cx, cy = _centro_hombros(grupos_actuales[0]) if grupos_actuales else (0.5, 0.5)
    centro_px = (cx * max(1.0, float(width - 1)), cy * max(1.0, float(height - 1)))

    for tecnica in seleccionadas:
        if tecnica == "rotacion_ligera":
            angulo = float(rng_np.uniform(-config.angulo_max_grados, config.angulo_max_grados))
            matriz = cv2.getRotationMatrix2D(centro_px, angulo, 1.0).astype(np.float32)
            imagenes, grupos_actuales = _aplicar_afin(imagenes, grupos_actuales, matriz)
        elif tecnica == "traslacion":
            dx = float(rng_np.uniform(-config.max_px_x, config.max_px_x))
            dy = float(rng_np.uniform(-config.max_px_y, config.max_px_y))
            matriz = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            imagenes, grupos_actuales = _aplicar_afin(imagenes, grupos_actuales, matriz)
        elif tecnica == "escala":
            factor = float(rng_np.uniform(config.escala_min, config.escala_max))
            matriz = cv2.getRotationMatrix2D(centro_px, 0.0, factor).astype(np.float32)
            imagenes, grupos_actuales = _aplicar_afin(imagenes, grupos_actuales, matriz)
        elif tecnica == "ruido_gaussiano":
            imagenes, grupos_actuales = _aplicar_ruido_gaussiano(
                imagenes,
                grupos_actuales,
                rng_np,
                config.ruido_imagen_sigma_max,
                config.ruido_keypoints_sigma_max,
            )
        elif tecnica == "cambio_contraste":
            imagenes = _aplicar_cambio_contraste(
                imagenes, rng_np, config.contraste_min, config.contraste_max
            )

    return np.clip(imagenes, 0.0, 1.0).astype(np.float32), grupos_actuales, seleccionadas
