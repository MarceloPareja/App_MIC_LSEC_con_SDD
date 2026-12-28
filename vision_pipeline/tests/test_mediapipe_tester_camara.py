"""Pruebas unitarias y de integración del modo cámara en vivo en Mediapipe tester (US2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vision_pipeline.capture import CapturedFrame, SourceInfo
from vision_pipeline.landmarks.schema import Landmark, Landmarks
from vision_pipeline.mediapipe_tester import (
    EjecutorMediapipeTester,
    SolicitudPruebaMediapipe,
)

RAIZ_VP = Path(__file__).resolve().parents[1]
CONFIG_DATASET = RAIZ_VP / "config" / "dataset.json"
ESQUELETO_HOLISTIC = RAIZ_VP / "config" / "skeleton" / "holistic_lsec.json"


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


class _FuenteCamaraFalsa:
    """Simula una cámara en vivo con fotogramas sintéticos y desconexión opcional."""

    def __init__(
        self,
        *,
        num_frames: int = 6,
        disponible: bool = True,
        size: tuple[int, int] = (320, 240),
    ) -> None:
        self.num_frames = num_frames
        self.disponible = disponible
        self.size = size
        self.indice = 0
        self.detenida = False
        self.drop_policy_recibida: str | None = None

    def start(self) -> SourceInfo:
        if not self.disponible:
            raise RuntimeError("No se pudo abrir la fuente de video: 0")
        return SourceInfo(
            type="camera",
            path=None,
            width=self.size[0],
            height=self.size[1],
            fps=30.0,
            effective_fps=30.0,
        )

    def read(self, timeout: float = 5.0) -> CapturedFrame | None:
        if self.indice >= self.num_frames:
            return None
        frame = np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
        # Mitad izquierda azul, mitad derecha roja para verificar espejado y ausencia de grayscale.
        frame[:, : self.size[0] // 2] = (200, 40, 20)
        frame[:, self.size[0] // 2 :] = (20, 40, 200)
        item = CapturedFrame(
            index=self.indice,
            timestamp_ms=self.indice * 33.333,
            frame=frame,
            source_index=self.indice,
        )
        self.indice += 1
        return item

    def stop(self) -> None:
        self.detenida = True


class _DetectorFalso:
    def __init__(self, *, sin_deteccion_en: set[int] | None = None) -> None:
        self.llamadas = 0
        self.sin_deteccion_en = sin_deteccion_en or set()
        self.cerrado = False

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: float) -> Landmarks:
        idx = self.llamadas
        self.llamadas += 1
        if idx in self.sin_deteccion_en:
            return {}
        return _landmarks_ejemplo()

    def close(self) -> None:
        self.cerrado = True


def test_camara_en_vivo_aplica_encuadre_sin_filtros_y_cierra_con_q(tmp_path: Path) -> None:
    fuente = _FuenteCamaraFalsa(num_frames=10)
    detector = _DetectorFalso(sin_deteccion_en={1, 2})
    frames_mostrados: list[np.ndarray] = []
    ventanas_cerradas = False

    def _fabrica_fuente(cfg, *, drop_policy: str = "oldest"):
        fuente.drop_policy_recibida = drop_policy
        return fuente

    def _esperar_tecla(_ms: int) -> int:
        # Simula pulsar 'q' en el cuarto fotograma.
        return ord("q") if len(frames_mostrados) >= 4 else -1

    def _cerrar() -> None:
        nonlocal ventanas_cerradas
        ventanas_cerradas = True

    solicitud = SolicitudPruebaMediapipe(
        modo="camara",
        indice_camara=0,
        ruta_config=CONFIG_DATASET,
        ruta_esqueleto=ESQUELETO_HOLISTIC,
    )
    ejecutor = EjecutorMediapipeTester(
        fabrica_fuente=_fabrica_fuente,
        fabrica_detector=lambda _cfg: detector,
        mostrar_frame=lambda _nombre, img: frames_mostrados.append(img.copy()),
        esperar_tecla=_esperar_tecla,
        ventana_visible=lambda _nombre: True,
        cerrar_ventanas=_cerrar,
        verificar_entorno=lambda: None,
    )

    resultado = ejecutor.ejecutar(solicitud, base_dir=tmp_path)

    assert fuente.drop_policy_recibida == "oldest"
    assert resultado.modo == "camara"
    assert resultado.entrada == "camara:0"
    assert resultado.video_salida is None
    assert resultado.filtros_aplicados == []
    assert resultado.fotogramas_procesados == 4
    assert resultado.fotogramas_con_deteccion == 2
    assert resultado.fotogramas_sin_deteccion == 2
    assert resultado.interrumpido is False
    assert resultado.fps_medio > 0.0
    assert resultado.latencia_p95_ms >= 0.0
    # Tamaño de salida de config/dataset.json (640x640) y en color (sin filtro grayscale).
    assert frames_mostrados[0].shape[:2] == (640, 640)
    assert not np.array_equal(frames_mostrados[0][:, :, 0], frames_mostrados[0][:, :, 2])
    # Recursos liberados y sin archivos de salida creados.
    assert fuente.detenida is True
    assert detector.cerrado is True
    assert ventanas_cerradas is True
    assert not (tmp_path / "out").exists()


def test_camara_en_vivo_aplica_espejado_del_dataset(tmp_path: Path) -> None:
    cfg_dict = json.loads(CONFIG_DATASET.read_text(encoding="utf-8"))
    cfg_dict["mirror"] = True
    ruta_cfg = tmp_path / "dataset_mirror.json"
    ruta_cfg.write_text(json.dumps(cfg_dict), encoding="utf-8")

    fuente = _FuenteCamaraFalsa(num_frames=2)
    detector = _DetectorFalso(sin_deteccion_en={0, 1})
    frames_mostrados: list[np.ndarray] = []

    solicitud = SolicitudPruebaMediapipe(
        modo="camara",
        indice_camara=0,
        ruta_config=ruta_cfg,
        ruta_esqueleto=ESQUELETO_HOLISTIC,
    )
    ejecutor = EjecutorMediapipeTester(
        fabrica_fuente=lambda _cfg, **_kw: fuente,
        fabrica_detector=lambda _cfg: detector,
        mostrar_frame=lambda _nombre, img: frames_mostrados.append(img.copy()),
        esperar_tecla=lambda _ms: -1,
        ventana_visible=lambda _nombre: True,
        cerrar_ventanas=lambda: None,
        verificar_entorno=lambda: None,
    )

    ejecutor.ejecutar(solicitud, base_dir=tmp_path)
    # Con mirror=True, la mitad izquierda (antes azul [200,40,20]) pasa a roja [20,40,200].
    pixel_izq = frames_mostrados[0][320, 100]
    assert int(pixel_izq[2]) > int(pixel_izq[0])


def test_camara_no_disponible_informa_error_claro(tmp_path: Path) -> None:
    fuente = _FuenteCamaraFalsa(disponible=False)
    solicitud = SolicitudPruebaMediapipe(
        modo="camara",
        indice_camara=0,
        ruta_config=CONFIG_DATASET,
        ruta_esqueleto=ESQUELETO_HOLISTIC,
    )
    ejecutor = EjecutorMediapipeTester(
        fabrica_fuente=lambda _cfg, **_kw: fuente,
        fabrica_detector=lambda _cfg: _DetectorFalso(),
        verificar_entorno=lambda: None,
    )

    with pytest.raises(RuntimeError, match="cámara"):
        ejecutor.ejecutar(solicitud, base_dir=tmp_path)
    assert fuente.detenida is True


def test_camara_desconexion_repentina_marca_interrumpido_y_libera_recursos(
    tmp_path: Path,
) -> None:
    fuente = _FuenteCamaraFalsa(num_frames=3)
    detector = _DetectorFalso()
    solicitud = SolicitudPruebaMediapipe(
        modo="camara",
        indice_camara=0,
        ruta_config=CONFIG_DATASET,
        ruta_esqueleto=ESQUELETO_HOLISTIC,
    )
    ejecutor = EjecutorMediapipeTester(
        fabrica_fuente=lambda _cfg, **_kw: fuente,
        fabrica_detector=lambda _cfg: detector,
        mostrar_frame=lambda _nombre, _img: None,
        esperar_tecla=lambda _ms: -1,
        ventana_visible=lambda _nombre: True,
        cerrar_ventanas=lambda: None,
        verificar_entorno=lambda: None,
    )

    resultado = ejecutor.ejecutar(solicitud, base_dir=tmp_path)
    assert resultado.fotogramas_procesados == 3
    assert resultado.interrumpido is True
    assert fuente.detenida is True
    assert detector.cerrado is True
