"""Probador visual de aumentación on-the-fly para ``002-modelo-lstm``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .aumentacion import AlcanceTecnica, aplicar_tecnica, derivar_sub_semilla
from .config import ConfiguracionAumentacion, DatasetConfig, TrainConfig
from .dataset import (
    GROUPS,
    PUNTOS_FACE_LSEC,
    PUNTOS_LEFT_HAND_LSEC,
    PUNTOS_POSE_LSEC,
    PUNTOS_RIGHT_HAND_LSEC,
    FrameRecord,
    Keypoint3D,
    _parsear_grupos,
    discover_samples,
)
from .preprocessing import _nombre_canonico, confianza_efectiva

EXIT_OK = 0
EXIT_INVALID = 2
EXIT_RUNTIME = 3

TOTAL_PUNTOS_LSEC = (
    len(PUNTOS_POSE_LSEC)
    + len(PUNTOS_FACE_LSEC)
    + len(PUNTOS_LEFT_HAND_LSEC - {"wrist"})
    + len(PUNTOS_RIGHT_HAND_LSEC - {"wrist"})
)  # 83 puntos canónicos LSEC

_COLORES_GRUPOS: dict[str, tuple[str, str]] = {
    "pose": ("#1f77b4", "Pose"),
    "face": ("#2ca02c", "Rostro"),
    "left_hand": ("#d62728", "Mano izq."),
    "right_hand": ("#ff7f0e", "Mano der."),
}

_CONEXIONES_POSE: tuple[tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
)

_CONEXIONES_MANO: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

_PATRONES_ARTEFACTOS_PREVIOS: tuple[str, ...] = (
    "*_frame.png",
    "*_comparacion.png",
    "*_keypoints.png",
    "resumen_aumentacion.json",
)


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConfiguracionPruebaAumentacion(_Base):
    """Parámetros validados para ejecutar ``augmentation_tester``."""

    frames_dir: Path | None = None
    keypoints_path: Path | None = None
    dataset_root: Path | None = None
    sample_id: str | None = None
    output_dir: Path | None = None
    seed: int = Field(default=42, ge=0)
    image_size: tuple[int, int] = (224, 224)
    aumentacion: ConfiguracionAumentacion = Field(default_factory=ConfiguracionAumentacion)

    @field_validator("image_size")
    @classmethod
    def _validar_image_size(cls, value: tuple[int, int]) -> tuple[int, int]:
        if len(value) != 2 or int(value[0]) < 32 or int(value[1]) < 32:
            raise ValueError("image_size debe contener ancho y alto >= 32")
        return (int(value[0]), int(value[1]))

    @model_validator(mode="after")
    def _validar_modos_excluyentes(self) -> ConfiguracionPruebaAumentacion:
        tiene_frames = self.frames_dir is not None
        tiene_kp = self.keypoints_path is not None
        tiene_root = self.dataset_root is not None
        tiene_sid = bool(self.sample_id and self.sample_id.strip())

        usa_directo = tiene_frames or tiene_kp
        usa_catalogo = tiene_root or tiene_sid

        if usa_directo and usa_catalogo:
            raise ValueError(
                "Los modos de entrada son mutuamente excluyentes: proporcione "
                "(frames_dir y keypoints_path) O (dataset_root y sample_id), no ambos."
            )
        if not usa_directo and not usa_catalogo:
            raise ValueError(
                "Debe proporcionar un modo de entrada válido: "
                "(frames_dir y keypoints_path) o (dataset_root y sample_id)."
            )
        if usa_directo and not (tiene_frames and tiene_kp):
            raise ValueError(
                "En modo directo debe proporcionar tanto frames_dir como keypoints_path."
            )
        if usa_catalogo and not (tiene_root and tiene_sid):
            raise ValueError(
                "En modo catálogo debe proporcionar tanto dataset_root como sample_id."
            )
        if self.sample_id is not None:
            self.sample_id = self.sample_id.strip()
        return self


class EvaluacionConfianzaFrame(_Base):
    """Puntaje de confianza agregada de un frame sobre los 83 puntos LSEC."""

    frame_index: int = Field(ge=0)
    puntaje_confianza: float = Field(ge=0.0, le=1.0)
    puntos_validos_en_cuadro: int = Field(ge=0, le=TOTAL_PUNTOS_LSEC)
    puntos_fuera_de_cuadro: int = Field(ge=0)
    total_puntos_esperados: int = Field(default=TOTAL_PUNTOS_LSEC)


class ResultadoVariante(_Base):
    """Metadatos y rutas generadas para una técnica individual de aumentación."""

    tecnica: str
    alcance: AlcanceTecnica
    modifico_imagen: bool
    modifico_keypoints: bool
    sub_semilla: int = Field(ge=0)
    ruta_frame: str | None = None
    ruta_plot_keypoints: str | None = None
    keypoints_en_cuadro: int = Field(ge=0)
    keypoints_fuera_de_cuadro: int = Field(ge=0)


class ResumenPruebaAumentacion(_Base):
    """Resumen estructurado serializado a ``resumen_aumentacion.json``."""

    version_esquema: Literal["1.0"] = "1.0"
    sample_id: str
    modo_entrada: Literal["directo", "catalogo"]
    origen_frames: str
    origen_keypoints: str
    seed: int = Field(ge=0)
    image_size: tuple[int, int]
    frame_seleccionado: EvaluacionConfianzaFrame
    confianza_por_frame: list[EvaluacionConfianzaFrame]
    ruta_frame_original: str
    ruta_plot_original: str
    variantes: list[ResultadoVariante]
    advertencias: list[str] = Field(default_factory=list)
    duracion_seg: float = Field(ge=0.0)


def _resolver_imagen_directa(frames_dir: Path, entrada_frame: dict, indice: int) -> Path:
    imagen = entrada_frame.get("image")
    if imagen:
        candidato = Path(str(imagen))
        if candidato.is_absolute() and candidato.is_file():
            return candidato
        en_frames = frames_dir / candidato
        if en_frames.is_file():
            return en_frames
        por_nombre = frames_dir / candidato.name
        if por_nombre.is_file():
            return por_nombre
        en_padre = frames_dir.parent / candidato
        if en_padre.is_file():
            return en_padre
        return por_nombre

    frame_index = int(entrada_frame.get("frame_index", indice))
    for extension in (".jpg", ".png", ".jpeg"):
        candidato = frames_dir / f"frm_{frame_index:06d}{extension}"
        if candidato.is_file():
            return candidato
    return frames_dir / f"frm_{frame_index:06d}.jpg"


def cargar_muestra_entrada(
    config: ConfiguracionPruebaAumentacion,
) -> tuple[str, list[FrameRecord], Literal["directo", "catalogo"], str, str]:
    """Carga y valida los frames y keypoints desde modo directo o modo catálogo."""

    if config.frames_dir is not None and config.keypoints_path is not None:
        frames_dir = Path(config.frames_dir)
        keypoints_path = Path(config.keypoints_path)
        if not frames_dir.is_dir():
            raise FileNotFoundError(f"No existe la carpeta de frames: {frames_dir}")
        if not keypoints_path.is_file():
            raise FileNotFoundError(f"No existe el archivo de keypoints: {keypoints_path}")

        try:
            payload = json.loads(keypoints_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"El archivo de keypoints no es un JSON válido ({keypoints_path}): {exc}") from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("frames"), list):
            raise ValueError(
                f"El archivo de keypoints debe contener un objeto JSON con lista 'frames': {keypoints_path}"
            )

        raw_frames = payload["frames"]
        if not raw_frames:
            raise ValueError(f"El archivo de keypoints no contiene frames utilizables: {keypoints_path}")

        frames: list[FrameRecord] = []
        for idx, item in enumerate(raw_frames):
            if not isinstance(item, dict):
                raise ValueError(f"Entrada de frame inválida en índice {idx} de {keypoints_path}")
            frame_index = int(item.get("frame_index", idx))
            image_path = _resolver_imagen_directa(frames_dir, item, idx)
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Falta la imagen del frame {frame_index} referenciada por {keypoints_path}: {image_path}"
                )
            groups = _parsear_grupos(item.get("groups", {}) or {})
            frames.append(
                FrameRecord(
                    frame_index=frame_index,
                    timestamp_ms=float(item.get("timestamp_ms", 0.0)),
                    image_path=image_path,
                    groups=groups,
                )
            )

        sample_id = str(payload.get("sample_id") or frames_dir.parent.name or "muestra").strip()
        return sample_id, frames, "directo", str(frames_dir), str(keypoints_path)

    # Modo catálogo
    assert config.dataset_root is not None and config.sample_id is not None
    dataset_root = Path(config.dataset_root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"No existe el directorio dataset_root: {dataset_root}")

    discovery = discover_samples(DatasetConfig(dataset_root=dataset_root, variant="all"))
    coincidencias = [m for m in discovery.samples if m.sample_id == config.sample_id]
    if not coincidencias:
        raise FileNotFoundError(
            f"No se encontró el sample_id '{config.sample_id}' dentro de {dataset_root}"
        )
    muestra = coincidencias[0]
    if not muestra.frames:
        raise ValueError(f"La muestra '{muestra.sample_id}' no contiene frames utilizables")
    for frame in muestra.frames:
        if not Path(frame.image_path).is_file():
            raise FileNotFoundError(
                f"Falta la imagen del frame {frame.frame_index} de '{muestra.sample_id}': {frame.image_path}"
            )
    return (
        muestra.sample_id,
        list(muestra.frames),
        "catalogo",
        str(muestra.frames_dir),
        str(muestra.keypoints_path),
    )


def calcular_confianza_frame(
    grupos: dict[str, list[Keypoint3D]],
    frame_index: int = 0,
) -> EvaluacionConfianzaFrame:
    """Calcula el promedio global de confianza sobre los 83 puntos LSEC."""

    suma_confianza = 0.0
    validos_en_cuadro = 0
    fuera_de_cuadro = 0

    for grupo in GROUPS:
        vistos: dict[str, Keypoint3D] = {}
        for punto in grupos.get(grupo, []):
            clave = _nombre_canonico(grupo, punto)
            if clave:
                vistos[clave] = punto
        for punto in vistos.values():
            if punto.out_of_frame:
                fuera_de_cuadro += 1
                continue
            conf = confianza_efectiva(punto)
            suma_confianza += conf
            validos_en_cuadro += 1

    puntaje = float(np.clip(suma_confianza / float(TOTAL_PUNTOS_LSEC), 0.0, 1.0))
    return EvaluacionConfianzaFrame(
        frame_index=int(frame_index),
        puntaje_confianza=puntaje,
        puntos_validos_en_cuadro=min(validos_en_cuadro, TOTAL_PUNTOS_LSEC),
        puntos_fuera_de_cuadro=fuera_de_cuadro,
        total_puntos_esperados=TOTAL_PUNTOS_LSEC,
    )


def seleccionar_mejor_frame(
    frames: Sequence[FrameRecord],
) -> tuple[FrameRecord, EvaluacionConfianzaFrame, list[EvaluacionConfianzaFrame], list[str]]:
    """Elige el frame con mayor confianza de detección (desempate por menor ``frame_index``)."""

    if not frames:
        raise ValueError("No hay frames disponibles para seleccionar")

    evaluaciones: list[tuple[FrameRecord, EvaluacionConfianzaFrame]] = [
        (frame, calcular_confianza_frame(frame.groups, frame_index=frame.frame_index))
        for frame in frames
    ]
    mejor_frame, mejor_eval = min(
        evaluaciones,
        key=lambda par: (-par[1].puntaje_confianza, par[1].frame_index),
    )

    advertencias: list[str] = []
    if mejor_eval.puntaje_confianza <= 0.0:
        advertencias.append(
            "Ningún frame tuvo detecciones confiables (confianza máxima 0.0); "
            f"se seleccionó el frame {mejor_eval.frame_index} por desempate determinista."
        )

    todas = [par[1] for par in evaluaciones]
    return mejor_frame, mejor_eval, todas, advertencias


def _preprocesar_frame_gris(image_path: Path, image_size: tuple[int, int]) -> np.ndarray:
    imagen = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if imagen is None:
        raise FileNotFoundError(f"No se pudo leer la imagen del frame: {image_path}")
    width, height = int(image_size[0]), int(image_size[1])
    return cv2.resize(imagen, (width, height), interpolation=cv2.INTER_AREA)


def _contar_keypoints_cuadro(grupos: dict[str, list[Keypoint3D]]) -> tuple[int, int]:
    en_cuadro = 0
    fuera = 0
    for grupo in GROUPS:
        for punto in grupos.get(grupo, []):
            if punto.out_of_frame:
                fuera += 1
            else:
                en_cuadro += 1
    return en_cuadro, fuera


def _importar_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _dibujar_keypoints_en_eje(ax, grupos: dict[str, list[Keypoint3D]], titulo: str) -> None:
    ax.set_facecolor("white")
    en_cuadro, fuera = _contar_keypoints_cuadro(grupos)

    # Mapear puntos en cuadro por grupo y nombre canónico para trazar conexiones
    mapas: dict[str, dict[str, Keypoint3D]] = {}
    for grupo in GROUPS:
        mapa: dict[str, Keypoint3D] = {}
        for punto in grupos.get(grupo, []):
            if punto.out_of_frame:
                continue
            clave = _nombre_canonico(grupo, punto)
            if clave:
                mapa[clave] = punto
        mapas[grupo] = mapa

    # Conexiones de pose
    pose_mapa = mapas.get("pose", {})
    color_pose = _COLORES_GRUPOS["pose"][0]
    for a, b in _CONEXIONES_POSE:
        pa, pb = pose_mapa.get(a), pose_mapa.get(b)
        if pa is not None and pb is not None:
            ax.plot([pa.x, pb.x], [pa.y, pb.y], color=color_pose, linewidth=1.2, alpha=0.65)

    # Conexiones de manos
    for grupo_mano in ("left_hand", "right_hand"):
        mapa_mano = mapas.get(grupo_mano, {})
        color_mano = _COLORES_GRUPOS[grupo_mano][0]
        for idx_a, idx_b in _CONEXIONES_MANO:
            pa = mapa_mano.get(f"{grupo_mano}_{idx_a}")
            pb = mapa_mano.get(f"{grupo_mano}_{idx_b}")
            if pa is not None and pb is not None:
                ax.plot([pa.x, pb.x], [pa.y, pb.y], color=color_mano, linewidth=1.0, alpha=0.65)

    # Puntos por grupo anatómico
    for grupo in GROUPS:
        color, etiqueta = _COLORES_GRUPOS[grupo]
        puntos = [p for p in grupos.get(grupo, []) if not p.out_of_frame]
        if not puntos:
            continue
        xs = [float(p.x) for p in puntos]
        ys = [float(p.y) for p in puntos]
        tam = 14 if grupo != "face" else 9
        ax.scatter(xs, ys, c=color, s=tam, label=f"{etiqueta} ({len(puntos)})", zorder=3)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(1.0, 0.0)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax.set_xlabel("x normalizado")
    ax.set_ylabel("y normalizado")
    ax.set_title(f"{titulo}\n(en cuadro: {en_cuadro} | fuera: {fuera})", fontsize=9)
    if en_cuadro > 0:
        ax.legend(loc="lower right", fontsize=7, framealpha=0.85)


def _guardar_plot_lado_a_lado(
    ruta: Path,
    imagen_gris: np.ndarray,
    grupos: dict[str, list[Keypoint3D]],
    titulo: str,
) -> None:
    plt = _importar_pyplot()
    fig, (ax_img, ax_kp) = plt.subplots(1, 2, figsize=(9.0, 4.5), facecolor="white")
    ax_img.imshow(imagen_gris, cmap="gray", vmin=0, vmax=255)
    ax_img.set_title(f"Frame: {titulo}", fontsize=9)
    ax_img.set_axis_off()
    _dibujar_keypoints_en_eje(ax_kp, grupos, f"Keypoints: {titulo}")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120, facecolor="white")
    plt.close(fig)


def _guardar_plot_solo_keypoints(
    ruta: Path,
    grupos: dict[str, list[Keypoint3D]],
    titulo: str,
) -> None:
    plt = _importar_pyplot()
    fig, ax_kp = plt.subplots(1, 1, figsize=(5.0, 5.0), facecolor="white")
    _dibujar_keypoints_en_eje(ax_kp, grupos, f"Keypoints: {titulo}")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120, facecolor="white")
    plt.close(fig)


def _limpiar_artefactos_previos(output_dir: Path) -> list[str]:
    if not output_dir.exists():
        return []
    eliminados = 0
    for patron in _PATRONES_ARTEFACTOS_PREVIOS:
        for archivo in output_dir.glob(patron):
            if archivo.is_file():
                archivo.unlink()
                eliminados += 1
    if eliminados > 0:
        return [
            f"El directorio de salida ya contenía artefactos previos; se limpiaron {eliminados} archivo(s) obsoleto(s)."
        ]
    return []


def ejecutar_prueba_aumentacion(
    config: ConfiguracionPruebaAumentacion,
) -> ResumenPruebaAumentacion:
    """Ejecuta la prueba visual de todas las técnicas de aumentación sobre el mejor frame."""

    inicio = time.perf_counter()
    sample_id, frames, modo_entrada, origen_frames, origen_keypoints = cargar_muestra_entrada(
        config
    )
    mejor_frame, eval_mejor, todas_evals, advertencias = seleccionar_mejor_frame(frames)
    frame_gris = _preprocesar_frame_gris(mejor_frame.image_path, config.image_size)
    lote_uint8 = frame_gris[np.newaxis, :, :]

    output_dir = (
        Path(config.output_dir)
        if config.output_dir is not None
        else Path("out") / "augmentation_tester" / sample_id
    )
    advertencias.extend(_limpiar_artefactos_previos(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    nombre_orig_frame = "original_frame.png"
    nombre_orig_plot = "original_comparacion.png"
    cv2.imwrite(str(output_dir / nombre_orig_frame), frame_gris)
    _guardar_plot_lado_a_lado(
        output_dir / nombre_orig_plot,
        frame_gris,
        mejor_frame.groups,
        f"original (frame {mejor_frame.frame_index})",
    )

    variantes: list[ResultadoVariante] = []
    for idx_tec, tecnica in enumerate(config.aumentacion.tecnicas, start=1):
        sub_semilla = derivar_sub_semilla(
            config.seed,
            pliegue=0,
            epoca=0,
            sample_id=f"{sample_id}|frame:{mejor_frame.frame_index}|{tecnica}",
            indice_replica=idx_tec,
        )
        img_aug_f32, grupos_aug_lista, definicion = aplicar_tecnica(
            tecnica,
            lote_uint8,
            [mejor_frame.groups],
            config.aumentacion,
            sub_semilla,
        )
        assert isinstance(grupos_aug_lista, list)
        grupos_aug = grupos_aug_lista[0]
        img_aug_u8 = np.clip(np.rint(img_aug_f32[0] * 255.0), 0.0, 255.0).astype(np.uint8)
        en_cuadro, fuera_cuadro = _contar_keypoints_cuadro(grupos_aug)

        alcance = definicion.alcance
        modifico_imagen = alcance in ("imagen_y_keypoints", "solo_imagen")
        modifico_keypoints = alcance in ("imagen_y_keypoints", "solo_keypoints")

        ruta_frame: str | None = None
        ruta_plot: str | None = None

        if modifico_imagen:
            ruta_frame = f"{tecnica}_frame.png"
            cv2.imwrite(str(output_dir / ruta_frame), img_aug_u8)

        if alcance == "imagen_y_keypoints":
            ruta_plot = f"{tecnica}_comparacion.png"
            _guardar_plot_lado_a_lado(output_dir / ruta_plot, img_aug_u8, grupos_aug, tecnica)
        elif alcance == "solo_keypoints":
            ruta_plot = f"{tecnica}_keypoints.png"
            _guardar_plot_solo_keypoints(output_dir / ruta_plot, grupos_aug, tecnica)
        # Si alcance == "solo_imagen": no se genera ningún plot de keypoints.

        variantes.append(
            ResultadoVariante(
                tecnica=tecnica,
                alcance=alcance,
                modifico_imagen=modifico_imagen,
                modifico_keypoints=modifico_keypoints,
                sub_semilla=sub_semilla,
                ruta_frame=ruta_frame,
                ruta_plot_keypoints=ruta_plot,
                keypoints_en_cuadro=en_cuadro,
                keypoints_fuera_de_cuadro=fuera_cuadro,
            )
        )

    duracion = round(max(0.0, time.perf_counter() - inicio), 4)
    resumen = ResumenPruebaAumentacion(
        sample_id=sample_id,
        modo_entrada=modo_entrada,
        origen_frames=origen_frames,
        origen_keypoints=origen_keypoints,
        seed=config.seed,
        image_size=config.image_size,
        frame_seleccionado=eval_mejor,
        confianza_por_frame=todas_evals,
        ruta_frame_original=nombre_orig_frame,
        ruta_plot_original=nombre_orig_plot,
        variantes=variantes,
        advertencias=advertencias,
        duracion_seg=duracion,
    )

    resumen_path = output_dir / "resumen_aumentacion.json"
    resumen_path.write_text(
        json.dumps(resumen.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return resumen


def construir_config_desde_args(args: argparse.Namespace) -> ConfiguracionPruebaAumentacion:
    """Construye ``ConfiguracionPruebaAumentacion`` a partir de argumentos CLI."""

    train_cfg = (
        TrainConfig.from_file(args.config)
        if getattr(args, "config", None) and Path(args.config).is_file()
        else TrainConfig()
    )
    aug_cfg = train_cfg.aumentacion
    if getattr(args, "tecnicas", None):
        tecnicas = [item.strip() for item in str(args.tecnicas).split(",") if item.strip()]
        aug_cfg = ConfiguracionAumentacion.model_validate(
            {**aug_cfg.model_dump(), "tecnicas": tecnicas}
        )

    image_size = (
        (int(args.image_size), int(args.image_size))
        if getattr(args, "image_size", None) is not None
        else train_cfg.image_size
    )
    seed = int(args.seed) if getattr(args, "seed", None) is not None else train_cfg.seed

    return ConfiguracionPruebaAumentacion(
        frames_dir=Path(args.frames_dir) if getattr(args, "frames_dir", None) else None,
        keypoints_path=Path(args.keypoints) if getattr(args, "keypoints", None) else None,
        dataset_root=Path(args.dataset_root) if getattr(args, "dataset_root", None) else None,
        sample_id=getattr(args, "sample_id", None),
        output_dir=Path(args.output_dir) if getattr(args, "output_dir", None) else None,
        seed=seed,
        image_size=image_size,
        aumentacion=aug_cfg,
    )


def agregar_argumentos_cli(parser: argparse.ArgumentParser) -> None:
    """Registra los argumentos CLI compartidos entre ``cli.py`` y ``__main__``."""

    parser.add_argument("--frames-dir", dest="frames_dir", help="Carpeta con las imágenes de frames.")
    parser.add_argument("--keypoints", help="Ruta al archivo JSON de keypoints del video.")
    parser.add_argument("--dataset-root", dest="dataset_root", help="Ruta raíz de dataset_out.")
    parser.add_argument("--sample-id", dest="sample_id", help="Identificador sample_id en dataset_out.")
    parser.add_argument("--output-dir", dest="output_dir", help="Carpeta destino para las salidas.")
    parser.add_argument("--config", default=None, help="Ruta a configuración JSON de entrenamiento.")
    parser.add_argument("--seed", type=int, default=None, help="Semilla aleatoria determinista.")
    parser.add_argument(
        "--image-size",
        dest="image_size",
        type=int,
        default=None,
        help="Tamaño cuadrado de preprocesamiento (por defecto 224).",
    )
    parser.add_argument(
        "--tecnicas",
        default=None,
        help="Lista separada por comas de técnicas registradas a probar.",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada ejecutable vía ``python -m modelo_lstm.augmentation_tester``."""

    parser = argparse.ArgumentParser(
        prog="python -m modelo_lstm.augmentation_tester",
        description="Genera variantes aumentadas y plots de keypoints sobre el mejor frame de un video.",
    )
    agregar_argumentos_cli(parser)
    args = parser.parse_args(argv)
    try:
        config = construir_config_desde_args(args)
        resumen = ejecutar_prueba_aumentacion(config)
        output_dir = (
            Path(config.output_dir)
            if config.output_dir is not None
            else Path("out") / "augmentation_tester" / resumen.sample_id
        )
        print(
            json.dumps(
                {
                    "sample_id": resumen.sample_id,
                    "frame_seleccionado": resumen.frame_seleccionado.frame_index,
                    "puntaje_confianza": resumen.frame_seleccionado.puntaje_confianza,
                    "output_dir": str(output_dir),
                    "resumen_path": str(output_dir / "resumen_aumentacion.json"),
                    "variantes": len(resumen.variantes),
                    "plots_keypoints": sum(
                        1 for v in resumen.variantes if v.ruta_plot_keypoints is not None
                    ),
                    "duracion_seg": resumen.duracion_seg,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return EXIT_OK
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_INVALID
    except Exception as exc:  # noqa: BLE001
        print(f"Error de ejecución: {exc}", file=sys.stderr)
        return EXIT_RUNTIME


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
