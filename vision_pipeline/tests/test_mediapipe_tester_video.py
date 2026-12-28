"""Pruebas unitarias y de integración del modo video grabado en Mediapipe tester (US1)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_pipeline.landmarks.schema import Landmark, Landmarks
from vision_pipeline.mediapipe_tester import (
    EjecutorMediapipeTester,
    SolicitudPruebaMediapipe,
)

RAIZ_VP = Path(__file__).resolve().parents[1]
CONFIG_DATASET = RAIZ_VP / "config" / "dataset.json"
ESQUELETO_HOLISTIC = RAIZ_VP / "config" / "skeleton" / "holistic_lsec.json"


def _crear_video_sintetico(ruta: Path, *, num_frames: int = 8, size: tuple[int, int] = (320, 240)) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(ruta),
        cv2.VideoWriter_fourcc(*"mp4v"),
        15.0,
        size,
    )
    assert writer.isOpened(), f"No se pudo crear video sintético en {ruta}"
    try:
        for idx in range(num_frames):
            frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            frame[:, :, 0] = 30 + idx * 10
            frame[:, :, 1] = 120
            frame[:, :, 2] = 200
            cv2.rectangle(frame, (80 + idx * 4, 60), (200 + idx * 4, 180), (20, 220, 40), -1)
            writer.write(frame)
    finally:
        writer.release()
    return ruta


def _landmarks_ejemplo() -> Landmarks:
    return {
        "pose": [
            Landmark(name="left_shoulder", x=0.4, y=0.4, z=0.0, visibility=0.95),
            Landmark(name="right_shoulder", x=0.6, y=0.4, z=0.0, visibility=0.95),
            Landmark(name="left_elbow", x=0.35, y=0.6, z=0.0, visibility=0.9),
            Landmark(name="right_elbow", x=0.65, y=0.6, z=0.0, visibility=0.9),
            Landmark(name="left_wrist", x=0.32, y=0.75, z=0.0, visibility=0.9),
            Landmark(name="right_wrist", x=0.68, y=0.75, z=0.0, visibility=0.9),
        ],
        "left_hand": [
            Landmark(name=f"left_hand_{i}", x=0.32 + i * 0.002, y=0.75, z=0.0, visibility=0.9)
            for i in range(21)
        ],
        "right_hand": [
            Landmark(name=f"right_hand_{i}", x=0.68 - i * 0.002, y=0.75, z=0.0, visibility=0.9)
            for i in range(21)
        ],
        "face": [
            Landmark(name="face_1", x=0.5, y=0.25, z=0.0, visibility=0.9),
        ],
    }


class _DetectorFalso:
    """Detector determinista que registra los frames recibidos y simula frames sin persona."""

    def __init__(self, *, sin_deteccion_en: set[int] | None = None) -> None:
        self.llamadas: int = 0
        self.frames_recibidos: list[np.ndarray] = []
        self.sin_deteccion_en = sin_deteccion_en or set()
        self.cerrado = False

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: float) -> Landmarks:
        indice = self.llamadas
        self.llamadas += 1
        self.frames_recibidos.append(frame_bgr.copy())
        if indice in self.sin_deteccion_en:
            return {}
        return _landmarks_ejemplo()

    def close(self) -> None:
        self.cerrado = True


def _contar_frames_video(ruta: Path) -> int:
    cap = cv2.VideoCapture(str(ruta))
    assert cap.isOpened(), f"Video de salida ilegible: {ruta}"
    total = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            total += 1
    finally:
        cap.release()
    return total


def test_video_grabado_genera_salida_con_filtros_esqueleto_y_todos_los_fotogramas(
    tmp_path: Path,
) -> None:
    video_entrada = _crear_video_sintetico(tmp_path / "muestra.mp4", num_frames=10)
    detector = _DetectorFalso(sin_deteccion_en={3, 7})
    ventanas_mostradas: list[str] = []

    solicitud = SolicitudPruebaMediapipe(
        modo="video",
        ruta_video=video_entrada,
        ruta_config=CONFIG_DATASET,
        ruta_esqueleto=ESQUELETO_HOLISTIC,
    )
    ejecutor = EjecutorMediapipeTester(
        fabrica_detector=lambda _cfg: detector,
        mostrar_frame=lambda nombre, _img: ventanas_mostradas.append(nombre),
        verificar_entorno=lambda: None,
    )

    resultado = ejecutor.ejecutar(solicitud, base_dir=tmp_path)

    assert resultado.modo == "video"
    assert resultado.video_salida is not None
    salida = Path(resultado.video_salida)
    assert salida.is_file()
    assert salida.parent == (tmp_path / "out" / "mediapipe_tester").resolve()
    assert salida.name == "muestra_procesado.mp4"
    # Conserva el 100 % de los fotogramas de la entrada (sin muestreo de keyframes ni aumentación).
    assert resultado.fotogramas_procesados == 10
    assert resultado.fotogramas_con_deteccion == 8
    assert resultado.fotogramas_sin_deteccion == 2
    assert _contar_frames_video(salida) == 10
    # Aplica los 4 filtros habilitados de config/dataset.json.
    assert resultado.filtros_aplicados == ["gaussian", "saturation", "grayscale", "focus"]
    # Sin ventana de vista previa por defecto en modo video.
    assert ventanas_mostradas == []
    # MediaPipe analiza frames sin aplicar grayscale destructivo (los canales BGR difieren).
    primer_analisis = detector.frames_recibidos[0]
    assert primer_analisis.shape[:2] == (256, 256)
    assert not np.array_equal(primer_analisis[:, :, 0], primer_analisis[:, :, 2])
    # Detector cerrado y métricas pobladas.
    assert detector.cerrado is True
    assert resultado.duracion_s >= 0.0
    assert resultado.fps_medio > 0.0
    assert resultado.latencia_p95_ms >= 0.0
    assert resultado.interrumpido is False
    # No crea ni modifica directorios del dataset.
    assert not (tmp_path / "dataset").exists()
    assert not (tmp_path / "dataset_out").exists()
    assert not (tmp_path / "dataset_augmented").exists()


def test_video_grabado_respeta_ruta_salida_y_max_fotogramas(tmp_path: Path) -> None:
    video_entrada = _crear_video_sintetico(tmp_path / "clip.mp4", num_frames=12)
    salida_custom = tmp_path / "salidas" / "mi_prueba.mp4"
    detector = _DetectorFalso()

    solicitud = SolicitudPruebaMediapipe(
        modo="video",
        ruta_video=video_entrada,
        ruta_config=CONFIG_DATASET,
        ruta_esqueleto=ESQUELETO_HOLISTIC,
        ruta_salida=salida_custom,
        max_fotogramas=5,
    )
    ejecutor = EjecutorMediapipeTester(
        fabrica_detector=lambda _cfg: detector,
        verificar_entorno=lambda: None,
    )

    resultado = ejecutor.ejecutar(solicitud, base_dir=tmp_path)

    assert Path(resultado.video_salida or "") == salida_custom.resolve()
    assert resultado.fotogramas_procesados == 5
    assert _contar_frames_video(salida_custom) == 5


def test_video_grabado_aplica_esqueleto_sobre_fotograma_filtrado(tmp_path: Path) -> None:
    """Con filtro grayscale activo, los píxeles del esqueleto conservan color RGB->BGR."""

    video_entrada = _crear_video_sintetico(tmp_path / "color.mp4", num_frames=3)
    detector = _DetectorFalso()
    config_sin_blur = json.loads(CONFIG_DATASET.read_text(encoding="utf-8"))
    config_sin_blur["filters"] = [
        {"name": "grayscale", "enabled": True, "clip_limit": 2.0},
    ]
    ruta_cfg = tmp_path / "dataset_gray.json"
    ruta_cfg.write_text(json.dumps(config_sin_blur), encoding="utf-8")

    solicitud = SolicitudPruebaMediapipe(
        modo="video",
        ruta_video=video_entrada,
        ruta_config=ruta_cfg,
        ruta_esqueleto=ESQUELETO_HOLISTIC,
    )
    ejecutor = EjecutorMediapipeTester(
        fabrica_detector=lambda _cfg: detector,
        verificar_entorno=lambda: None,
    )

    resultado = ejecutor.ejecutar(solicitud, base_dir=tmp_path)
    assert resultado.filtros_aplicados == ["grayscale"]

    cap = cv2.VideoCapture(str(resultado.video_salida))
    try:
        ok, frame = cap.read()
        assert ok and frame is not None
        # Al dibujar el esqueleto DESPUÉS del filtro grayscale, existen píxeles con color.
        diff_canales = np.abs(frame[:, :, 0].astype(np.int16) - frame[:, :, 2].astype(np.int16))
        assert int(diff_canales.max()) > 10
    finally:
        cap.release()
