"""Utilidades sintéticas compartidas por las pruebas del clasificador."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from vision_pipeline.clasificacion.datos import (
    Cuadro,
    Paquete,
    Punto,
    Secuencia,
    calcular_hash_paquete,
    cargar_configuracion,
    dimension_entrada_estandar,
    orden_puntos_estandar,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "clasificacion.json"
CONFIG = cargar_configuracion(CONFIG_PATH)
ORDEN = orden_puntos_estandar(CONFIG)
NUM_PUNTOS = len(ORDEN["manos_brazos"]) + len(ORDEN["cara_torso"])
DIMENSION = dimension_entrada_estandar(CONFIG)


def punto(
    nombre: str,
    x: float,
    y: float,
    z: float = 0.0,
    visibilidad: float = 1.0,
    presencia: float = 1.0,
    ausente: bool = False,
    fuera: bool = False,
) -> Punto:
    return Punto(
        nombre=nombre,
        x=x,
        y=y,
        z=z,
        visibilidad=visibilidad,
        presencia=presencia,
        ausente=ausente,
        fuera_de_cuadro=fuera,
    )


def grupos_sinteticos(
    *,
    hombros: bool = True,
    cara: bool = True,
    mano_izquierda: bool = True,
    mano_derecha: bool = True,
    desplazamiento: float = 0.0,
) -> dict[str, list[Punto]]:
    pose_base = {
        "nose": (0.5, 0.22),
        "left_eye_inner": (0.52, 0.19),
        "left_eye": (0.54, 0.19),
        "left_eye_outer": (0.56, 0.19),
        "right_eye_inner": (0.48, 0.19),
        "right_eye": (0.46, 0.19),
        "right_eye_outer": (0.44, 0.19),
        "left_shoulder": (0.4, 0.3),
        "right_shoulder": (0.6, 0.3),
        "left_elbow": (0.3, 0.5),
        "right_elbow": (0.7, 0.5),
        "left_wrist": (0.25, 0.7),
        "right_wrist": (0.75, 0.7),
        "left_hip": (0.42, 0.7),
        "right_hip": (0.58, 0.7),
    }
    pose: list[Punto] = []
    for nombre, (x, y) in pose_base.items():
        if not hombros and nombre in ("left_shoulder", "right_shoulder"):
            continue
        pose.append(
            punto(nombre, min(1.0, x + desplazamiento), y, z=-0.2, visibilidad=1.0)
        )
    face_names = [n for n in ORDEN["cara_torso"] if n.startswith("face_")]
    face: list[Punto] = []
    if cara:
        for i, nombre in enumerate(face_names):
            x = 0.46 + 0.002 * (i % 10) + desplazamiento
            y = 0.2 + 0.003 * (i // 10)
            face.append(punto(nombre, x, y, z=0.1, visibilidad=1.0))
    left: list[Punto] = []
    if mano_izquierda:
        for i in range(21):
            left.append(
                punto(
                    f"left_hand_{i}",
                    min(1.0, 0.2 + 0.005 * (i % 7) + desplazamiento),
                    0.4 + 0.005 * (i // 7),
                    z=0.05,
                    visibilidad=1.0,
                )
            )
    right: list[Punto] = []
    if mano_derecha:
        for i in range(21):
            right.append(
                punto(
                    f"right_hand_{i}",
                    min(1.0, 0.7 + 0.005 * (i % 7) + desplazamiento),
                    0.4 + 0.005 * (i // 7),
                    z=0.05,
                    visibilidad=1.0,
                )
            )
    return {"pose": pose, "face": face, "left_hand": left, "right_hand": right}


def crear_cuadro(
    indice: int,
    *,
    ancho: int = 100,
    alto: int = 100,
    tiempo_ms: float | None = None,
    imagen: str | None = None,
    renderizada: bool = False,
    grupos: dict[str, list[Punto]] | None = None,
    **kwargs: Any,
) -> Cuadro:
    return Cuadro(
        indice=indice,
        tiempo_ms=float(indice * 33.0 if tiempo_ms is None else tiempo_ms),
        ancho=ancho,
        alto=alto,
        grupos=grupos if grupos is not None else grupos_sinteticos(**kwargs),
        imagen=imagen,
        renderizada=renderizada,
    )


def crear_secuencia(
    n: int = 12,
    *,
    nombre: str = "seq-001",
    **kwargs: Any,
) -> Secuencia:
    cuadros = []
    for i in range(n):
        opciones = dict(kwargs)
        if "desplazamiento" not in opciones:
            opciones["desplazamiento"] = 0.01 * i
        cuadros.append(crear_cuadro(i, **opciones))
    return Secuencia(
        secuencia_id=nombre,
        sample_id=nombre,
        subset="lexical_level",
        class_label="A",
        variante="uniform",
        cuadros=cuadros,
    )


def serializar_cuadro_keypoints(cuadro: Cuadro) -> dict[str, Any]:
    def serializar_punto(p: Punto) -> dict[str, Any]:
        return {
            "name": p.nombre,
            "x": p.x,
            "y": p.y,
            "z": p.z,
            "visibility": p.visibilidad,
            "presence": p.presencia if p.presencia is not None else 1.0,
            "out_of_frame": p.fuera_de_cuadro or p.ausente,
        }

    return {
        "frame_index": cuadro.indice,
        "timestamp_ms": cuadro.tiempo_ms,
        "image": cuadro.imagen,
        "groups": {
            grupo: [serializar_punto(p) for p in puntos]
            for grupo, puntos in cuadro.grupos.items()
        },
    }


def escribir_keypoints(
    ruta: Path,
    secuencia: Secuencia,
    *,
    sample_id: str | None = None,
    subset: str | None = None,
    class_label: str | None = None,
    variant: str | None = None,
) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    documento = {
        "schema_version": "1.0",
        "sample_id": sample_id or secuencia.sample_id or secuencia.secuencia_id,
        "subset": subset or secuencia.subset,
        "class_label": class_label or secuencia.class_label,
        "variant": variant or secuencia.variante,
        "frames": [serializar_cuadro_keypoints(c) for c in secuencia.cuadros],
    }
    ruta.write_text(json.dumps(documento, ensure_ascii=False), encoding="utf-8")
    return ruta


def escribir_metadata(
    ruta: Path,
    *,
    sample_id: str,
    subset: str,
    class_label: str,
    variant: str,
    output_size: tuple[int, int] = (100, 100),
    video_path: str | None = "origen.mp4",
    video_sha256: str | None = None,
    version: str = "1.0",
    extra: dict[str, Any] | None = None,
) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    documento: dict[str, Any] = {
        "schema_version": version,
        "sample_id": sample_id,
        "subset": subset,
        "class_label": class_label,
        "class_slug": class_label.lower(),
        "label_source": "manifest",
        "variant": variant,
        "origin": "full_video",
        "video": {"path": video_path, "sha256": video_sha256},
        "preprocess": {
            "filters": ["gaussian", "saturation", "grayscale", "focus"],
            "output_size": list(output_size),
            "grayscale": True,
        },
    }
    if version == "1.1":
        documento["framing"] = {"mode": "center", "crop": [0, 0, 100, 100]}
    if extra:
        documento.update(extra)
    ruta.write_text(json.dumps(documento, ensure_ascii=False), encoding="utf-8")
    return ruta


def crear_paquete_sintetico(
    directorio: Path,
    *,
    vocabulario: list[str] | None = None,
    modo: str = "puntos",
    umbral_confianza: float = 0.6,
    cobertura_minima: float = 0.5,
    cobertura_grupos: dict[str, float] | None = None,
    version_modelo: str = "glosas-1",
    bytes_modelo: bytes = b"modelo-tflite-sintetico",
    tamano_region: int = 32,
) -> Path:
    directorio.mkdir(parents=True, exist_ok=True)
    vocab = list(vocabulario or ["A", "B"])
    (directorio / "modelo.tflite").write_bytes(bytes_modelo)
    entradas = [
        {"nombre": "puntos", "forma": [1, 10, DIMENSION], "tipo": "float32"},
    ]
    if modo == "regiones":
        entradas.extend(
            [
                {
                    "nombre": "regiones",
                    "forma": [1, 10, 3, tamano_region, tamano_region, 1],
                    "tipo": "float32",
                },
                {"nombre": "mascara_regiones", "forma": [1, 10, 3], "tipo": "float32"},
            ]
        )
    metadata: dict[str, Any] = {
        "esquema": "clasificacion.paquete/1.0",
        "version_modelo": version_modelo,
        "modo": modo,
        "vocabulario": vocab,
        "orden_puntos": {k: list(v) for k, v in ORDEN.items()},
        "contrato_version": "1.0",
        "pasos_temporales": 10,
        "valores_por_punto": 5,
        "dimension_entrada": DIMENSION,
        "umbral_confianza": umbral_confianza,
        "cobertura_minima": cobertura_minima,
        "cobertura_minima_grupos": dict(
            cobertura_grupos
            if cobertura_grupos is not None
            else {"pose": 0.5, "face": 0.3, "manos": 0.1, "hombros": 0.5}
        ),
        "modelo": "modelo.tflite",
        "sha256_modelo": hashlib.sha256(bytes_modelo).hexdigest(),
        "firma_entrada": entradas,
        "firma_salida": [
            {"nombre": "probabilidades", "forma": [1, len(vocab)], "tipo": "float32"}
        ],
        "multiplicadores": [
            {"id": f"manos_brazos_{i}", "seccion": "manos_brazos", "valor": 0.0}
            for i in range(7)
        ]
        + [
            {"id": f"cara_torso_{i}", "seccion": "cara_torso", "valor": 0.0}
            for i in range(3)
        ],
        "red": {"unidades_manos_brazos": 7, "unidades_cara_torso": 3},
        "regiones": (
            {**CONFIG["regiones"], "tamano": tamano_region}
            if modo == "regiones"
            else None
        ),
        "preprocesamiento_version": "gray-pad-v1",
    }
    metadata["hash_paquete"] = calcular_hash_paquete(bytes_modelo, metadata)
    # Validar el contrato de metadatos con el modelo Pydantic.
    Paquete.model_validate(metadata)
    (directorio / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return directorio


def actualizar_metadata(
    directorio: Path,
    *,
    rehash: bool = True,
    reemplazar: dict[str, Any] | None = None,
    **cambios: Any,
) -> dict[str, Any]:
    """Modifica metadata.json de un paquete y recalcula su hash canónico."""

    ruta = directorio / "metadata.json"
    metadata = json.loads(ruta.read_text(encoding="utf-8"))
    metadata.update(cambios)
    if reemplazar:
        metadata.update(reemplazar)
    if rehash:
        bytes_modelo = (directorio / metadata.get("modelo", "modelo.tflite")).read_bytes()
        metadata["hash_paquete"] = calcular_hash_paquete(bytes_modelo, metadata)
    ruta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


class InterpreteFalso:
    """Intérprete mínimo con la misma interfaz que usa ``ClasificadorLocal``."""

    def __init__(
        self,
        *,
        salida: np.ndarray | None = None,
        modo: str = "puntos",
        vocabulario: list[str] | None = None,
        tamano_region: int = 32,
    ) -> None:
        self.modo = modo
        self.vocabulario = list(vocabulario or ["A", "B"])
        if salida is not None:
            self.salida = np.asarray(salida, dtype=np.float32)
        else:
            probabilidades = np.full(
                (1, len(self.vocabulario)),
                0.2 / max(1, len(self.vocabulario) - 1),
                dtype=np.float32,
            )
            probabilidades[0, 0] = 0.8
            self.salida = probabilidades
        self.entradas: list[dict[str, Any]] = [
            {
                "name": "puntos",
                "shape": [1, 10, DIMENSION],
                "dtype": np.float32,
                "index": 0,
            }
        ]
        if modo == "regiones":
            self.entradas.extend(
                [
                    {
                        "name": "regiones",
                        "shape": [1, 10, 3, tamano_region, tamano_region, 1],
                        "dtype": np.float32,
                        "index": 1,
                    },
                    {
                        "name": "mascara_regiones",
                        "shape": [1, 10, 3],
                        "dtype": np.float32,
                        "index": 2,
                    },
                ]
            )
        self.salidas = [
            {
                "name": "probabilidades",
                "shape": [1, len(self.vocabulario)],
                "dtype": np.float32,
                "index": 99,
            }
        ]
        self.tensores: dict[int, np.ndarray] = {}
        self.llamadas_invoke = 0
        self.llamadas_set = 0
        self.llamadas_get = 0

    def get_input_details(self) -> list[dict[str, Any]]:
        return [dict(d) for d in self.entradas]

    def get_output_details(self) -> list[dict[str, Any]]:
        return [dict(d) for d in self.salidas]

    def set_tensor(self, indice: int, valor: np.ndarray) -> None:
        self.llamadas_set += 1
        self.tensores[indice] = np.asarray(valor).copy()

    def invoke(self) -> None:
        self.llamadas_invoke += 1

    def get_tensor(self, indice: int) -> np.ndarray:
        self.llamadas_get += 1
        if indice == 99:
            return self.salida.copy()
        return self.tensores[indice]


def fabrica_con_registro(interprete: InterpreteFalso):
    registro: dict[str, Any] = {"creados": 0, "rutas": []}

    def fabrica(ruta: Path) -> InterpreteFalso:
        registro["creados"] += 1
        registro["rutas"].append(str(ruta))
        return interprete

    return fabrica, registro
