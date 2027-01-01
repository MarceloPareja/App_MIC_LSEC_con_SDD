import pytest

from vision_pipeline.config import CropConfig
from vision_pipeline.geometry import transform_from_crop
from vision_pipeline.landmarks.schema import Landmark
from vision_pipeline.landmarks.smoothing import LandmarkSmoother


def test_suavizado_reproyecta_punto_fijo_al_cambiar_recorte() -> None:
    config = CropConfig()
    anterior = transform_from_crop((1280, 720), (300, 60, 600, 600), config)
    actual = transform_from_crop((1280, 720), (360, 80, 500, 500), config)
    origen = (640 / 1280, 360 / 720)
    x_anterior, y_anterior = anterior.source_to_normalized(*origen)
    x_actual, y_actual = actual.source_to_normalized(*origen)
    suavizador = LandmarkSmoother(0.5)
    suavizador.apply({"pose": [Landmark("nose", x_anterior, y_anterior)]})
    suavizador.reproyectar(anterior, actual)
    punto = suavizador.apply({"pose": [Landmark("nose", x_actual, y_actual)]})["pose"][0]
    assert (punto.x, punto.y) == pytest.approx((x_actual, y_actual))
