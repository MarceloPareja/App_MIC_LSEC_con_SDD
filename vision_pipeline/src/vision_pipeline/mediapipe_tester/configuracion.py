"""Carga selectiva y validación de configuración compartida para Mediapipe tester."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ..config import CropConfig, FilterConfig, LandmarksConfig, MaskConfig

RUTA_CONFIG_POR_DEFECTO = Path("config/dataset.json")
RUTA_ESQUELETO_POR_DEFECTO = Path("config/skeleton/holistic_lsec.json")
DIRECTORIO_SALIDA_POR_DEFECTO = Path("out/mediapipe_tester")
DIRECTORIOS_DATASET_PROTEGIDOS = ("dataset", "dataset_out", "dataset_augmented")


class ConfiguracionExtraccionTester(BaseModel):
    """Subconjunto validado de ``config/dataset.json`` para extracción de keypoints.

    Ignora deliberadamente ``dataset``, ``sampling``, ``face``, ``debug`` y cualquier
    sección de aumentación o particionado para cumplir FR-002 y FR-003.
    """

    model_config = ConfigDict(extra="ignore")

    ruta_origen: Path
    landmarks: LandmarksConfig
    crop: CropConfig = Field(default_factory=CropConfig)
    mask: MaskConfig = Field(default_factory=MaskConfig)
    mirror: bool = False
    filters: list[FilterConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validar_extraccion(self) -> "ConfiguracionExtraccionTester":
        if not self.landmarks.enabled:
            raise ValueError(
                "La extracción de keypoints está deshabilitada (landmarks.enabled=false) "
                "en la configuración indicada."
            )
        if self.landmarks.model != "holistic":
            raise ValueError(
                "Mediapipe tester requiere landmarks.model='holistic' para coincidir "
                f"con la extracción del dataset (actual: {self.landmarks.model!r})."
            )
        for filtro in self.filters:
            if not filtro.name.strip():
                raise ValueError("filters[].name no puede estar vacío.")
        return self

    @property
    def nombres_filtros_activos(self) -> list[str]:
        return [filtro.name for filtro in self.filters if filtro.enabled]


class SolicitudPruebaMediapipe(BaseModel):
    """Parámetros validados para ejecutar una sesión de Mediapipe tester."""

    model_config = ConfigDict(extra="forbid")

    modo: Literal["camara", "video"]
    indice_camara: int | None = None
    ruta_video: Path | None = None
    ruta_config: Path = RUTA_CONFIG_POR_DEFECTO
    ruta_esqueleto: Path = RUTA_ESQUELETO_POR_DEFECTO
    ruta_salida: Path | None = None
    max_fotogramas: int | None = None
    mostrar_ventana: bool | None = None

    @model_validator(mode="after")
    def _validar_solicitud(self) -> "SolicitudPruebaMediapipe":
        if self.max_fotogramas is not None and self.max_fotogramas <= 0:
            raise ValueError("--max-fotogramas debe ser un entero mayor que 0.")

        if self.modo == "camara":
            if self.indice_camara is None:
                self.indice_camara = 0
            if self.indice_camara < 0:
                raise ValueError("El índice de cámara debe ser un entero >= 0.")
            if self.ruta_video is not None:
                raise ValueError("No se puede indicar ruta de video en modo cámara.")
            if self.ruta_salida is not None:
                raise ValueError(
                    "La opción --salida solo aplica al modo video grabado, no al modo cámara."
                )
            if self.mostrar_ventana is None:
                self.mostrar_ventana = True
        else:
            if self.ruta_video is None:
                raise ValueError("Debes indicar --video en modo video grabado.")
            if self.indice_camara is not None:
                raise ValueError("No se puede indicar índice de cámara en modo video.")
            if self.mostrar_ventana is None:
                self.mostrar_ventana = False

        return self


def _es_subruta(candidata: Path, raiz: Path) -> bool:
    try:
        candidata.resolve().relative_to(raiz.resolve())
        return True
    except ValueError:
        return False


def _directorios_dataset_protegidos(
    ruta_config: Path,
    base_dir: Path,
    payload_crudo: dict | None = None,
) -> list[Path]:
    protegidos: list[Path] = []
    # Directorios convencionales respecto a CWD y al padre del proyecto.
    for ancla in (base_dir, base_dir.parent, ruta_config.resolve().parent.parent):
        for nombre in DIRECTORIOS_DATASET_PROTEGIDOS:
            protegidos.append((ancla / nombre).resolve())

    # Rutas declaradas explícitamente en dataset.root / dataset.output_root si existen.
    if isinstance(payload_crudo, dict) and isinstance(payload_crudo.get("dataset"), dict):
        bloque_dataset = payload_crudo["dataset"]
        for clave in ("root", "output_root"):
            valor = bloque_dataset.get(clave)
            if isinstance(valor, str) and valor.strip():
                ruta = Path(valor)
                if not ruta.is_absolute():
                    ruta = (base_dir / ruta).resolve()
                else:
                    ruta = ruta.resolve()
                protegidos.append(ruta)

    # Deduplicar preservando orden.
    unicos: list[Path] = []
    vistos: set[Path] = set()
    for ruta in protegidos:
        if ruta not in vistos:
            vistos.add(ruta)
            unicos.append(ruta)
    return unicos


def resolver_ruta_salida(
    ruta_video: Path,
    ruta_salida: Path | None,
    *,
    ruta_config: Path = RUTA_CONFIG_POR_DEFECTO,
    base_dir: Path | None = None,
    payload_crudo: dict | None = None,
) -> Path:
    """Resuelve y valida la ruta del video procesado en modo video grabado."""

    base = (base_dir or Path.cwd()).resolve()
    video_resuelto = (
        ruta_video.resolve() if ruta_video.is_absolute() else (base / ruta_video).resolve()
    )

    if ruta_salida is None:
        destino = (
            base / DIRECTORIO_SALIDA_POR_DEFECTO / f"{video_resuelto.stem}_procesado.mp4"
        ).resolve()
    else:
        destino = (
            ruta_salida.resolve()
            if ruta_salida.is_absolute()
            else (base / ruta_salida).resolve()
        )

    if destino == video_resuelto:
        raise ValueError(
            "La ruta de salida no puede coincidir con el video de entrada para evitar "
            f"sobrescribir el archivo original: {video_resuelto}"
        )

    for protegido in _directorios_dataset_protegidos(ruta_config, base, payload_crudo):
        if _es_subruta(destino, protegido):
            raise ValueError(
                "La ruta de salida no puede ubicarse dentro de un directorio del dataset "
                f"de entrenamiento ({protegido}): {destino}"
            )

    return destino


def cargar_configuracion_extraccion(
    ruta: str | Path = RUTA_CONFIG_POR_DEFECTO,
) -> tuple[ConfiguracionExtraccionTester, dict]:
    """Carga y valida únicamente la sección de extracción de ``config/dataset.json``."""

    ruta_config = Path(ruta)
    if not ruta_config.is_file():
        raise FileNotFoundError(
            f"No existe el archivo de configuración del dataset: {ruta_config}"
        )
    try:
        contenido = ruta_config.read_text(encoding="utf-8")
        payload = json.loads(contenido)
    except OSError as exc:
        raise RuntimeError(
            f"No se pudo leer el archivo de configuración {ruta_config}: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"El archivo de configuración {ruta_config} no contiene JSON válido: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise ValueError(
            f"La configuración {ruta_config} debe ser un objeto JSON en la raíz."
        )
    if "landmarks" not in payload or not isinstance(payload.get("landmarks"), dict):
        raise ValueError(
            f"La configuración {ruta_config} no define la sección obligatoria 'landmarks'."
        )

    datos_selectivos = {
        "ruta_origen": ruta_config,
        "landmarks": payload["landmarks"],
        "crop": payload.get("crop", {}),
        "mask": payload.get("mask", {}),
        "mirror": payload.get("mirror", False),
        "filters": payload.get("filters", []),
    }
    try:
        configuracion = ConfiguracionExtraccionTester.model_validate(datos_selectivos)
    except ValidationError as exc:
        raise ValueError(
            f"Configuración de extracción inválida en {ruta_config}: {exc}"
        ) from exc

    return configuracion, payload


def validar_solicitud_prueba(
    solicitud: SolicitudPruebaMediapipe,
    *,
    base_dir: Path | None = None,
) -> tuple[ConfiguracionExtraccionTester, Path | None]:
    """Valida configuración, archivo de video (si aplica) y ruta de salida."""

    configuracion, payload_crudo = cargar_configuracion_extraccion(solicitud.ruta_config)

    if solicitud.modo == "video":
        assert solicitud.ruta_video is not None
        base = (base_dir or Path.cwd()).resolve()
        video_path = (
            solicitud.ruta_video
            if solicitud.ruta_video.is_absolute()
            else (base / solicitud.ruta_video)
        )
        if not video_path.is_file():
            raise FileNotFoundError(
                f"No existe el video de entrada especificado: {solicitud.ruta_video}"
            )
        if video_path.stat().st_size == 0:
            raise ValueError(
                f"El video de entrada está vacío y no puede procesarse: {solicitud.ruta_video}"
            )
        destino = resolver_ruta_salida(
            video_path,
            solicitud.ruta_salida,
            ruta_config=solicitud.ruta_config,
            base_dir=base,
            payload_crudo=payload_crudo,
        )
        return configuracion, destino

    return configuracion, None
