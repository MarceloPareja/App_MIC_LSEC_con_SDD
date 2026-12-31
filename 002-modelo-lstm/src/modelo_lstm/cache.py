"""Caché en memoria de muestras base (keyframes uint8 + keypoints) con política LRU."""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np

from .config import ConfiguracionCache
from .dataset import SampleRecord
from .preprocessing import grupos_a_tensor_crudo
from .sequences import select_indices

logger = logging.getLogger(__name__)


@dataclass
class MuestraCacheada:
    """Representación compacta en RAM de una muestra base sin aumentación."""

    sample_id: str
    class_label: str
    imagenes_gris: np.ndarray  # (T_real, H, W) uint8
    keypoints_crudos: np.ndarray  # (T_real, 57, 5) float32
    bytes_estimados: int


class CacheMuestrasBase:
    """Caché LRU acotada por memoria para keyframes y keypoints base.

    Nunca almacena secuencias sintéticas: únicamente guarda los datos base ya leídos
    y redimensionados en ``uint8`` para evitar relecturas de disco entre épocas.
    """

    def __init__(
        self,
        image_size: tuple[int, int],
        max_frames: int,
        config: ConfiguracionCache | None = None,
        *,
        limite_bytes_override: int | None = None,
    ) -> None:
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.max_frames = int(max_frames)
        self.config = config or ConfiguracionCache()
        self.limite_bytes = (
            int(limite_bytes_override)
            if limite_bytes_override is not None
            else int(self.config.limite_memoria_mb) * 1024 * 1024
        )
        self._almacen: OrderedDict[str, MuestraCacheada] = OrderedDict()
        self.bytes_actuales: int = 0
        self.lecturas_disco: int = 0
        self.aciertos_cache: int = 0
        self.desalojos: int = 0
        self.advertencia_limite_emitida: bool = False
        self.muestras_omitidas: list[str] = []
        self._omitidas_set: set[str] = set()

    def _leer_muestra_desde_disco(self, sample: SampleRecord) -> MuestraCacheada | None:
        width, height = self.image_size
        indices = select_indices(len(sample.frames), self.max_frames)
        imagenes: list[np.ndarray] = []
        grupos: list[dict[str, list[Keypoint3D]]] = []

        for idx in indices:
            frame = sample.frames[idx]
            image = cv2.imread(str(frame.image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                logger.warning(
                    "No se pudo leer la imagen %s de la muestra %s; muestra omitida.",
                    frame.image_path,
                    sample.sample_id,
                )
                if sample.sample_id not in self._omitidas_set:
                    self._omitidas_set.add(sample.sample_id)
                    self.muestras_omitidas.append(sample.sample_id)
                return None
            resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            imagenes.append(resized.astype(np.uint8))
            grupos.append(frame.groups)

        self.lecturas_disco += 1
        arreglo = np.stack(imagenes, axis=0).astype(np.uint8)
        keypoints_crudos = grupos_a_tensor_crudo(grupos)
        bytes_estimados = int(arreglo.nbytes + keypoints_crudos.nbytes)
        return MuestraCacheada(
            sample_id=sample.sample_id,
            class_label=sample.class_label,
            imagenes_gris=arreglo,
            keypoints_crudos=keypoints_crudos,
            bytes_estimados=bytes_estimados,
        )

    def obtener(self, sample: SampleRecord) -> MuestraCacheada | None:
        """Devuelve la muestra base desde caché o la lee desde disco una vez."""

        if sample.sample_id in self._omitidas_set:
            return None

        if self.config.activa and sample.sample_id in self._almacen:
            self.aciertos_cache += 1
            self._almacen.move_to_end(sample.sample_id)
            return self._almacen[sample.sample_id]

        entrada = self._leer_muestra_desde_disco(sample)
        if entrada is None or not self.config.activa:
            return entrada

        if entrada.bytes_estimados > self.limite_bytes:
            if not self.advertencia_limite_emitida:
                self.advertencia_limite_emitida = True
                logger.warning(
                    "El límite de memoria de caché (%d MB) es insuficiente para almacenar el "
                    "dataset completo; se continuará con carga bajo demanda sin superar el límite.",
                    self.config.limite_memoria_mb,
                )
            return entrada

        while self._almacen and (self.bytes_actuales + entrada.bytes_estimados > self.limite_bytes):
            if not self.advertencia_limite_emitida:
                self.advertencia_limite_emitida = True
                logger.warning(
                    "El tamaño de caché alcanzó el límite configurado (%d MB); se aplicará "
                    "desalojo LRU para no superar el tope de memoria.",
                    self.config.limite_memoria_mb,
                )
            _, vieja = self._almacen.popitem(last=False)
            self.bytes_actuales -= vieja.bytes_estimados
            self.desalojos += 1

        self._almacen[sample.sample_id] = entrada
        self.bytes_actuales += entrada.bytes_estimados
        return entrada
