"""Configuración común de pytest: permite importar sin instalar el paquete."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


@pytest.fixture
def cuadro_16x9() -> np.ndarray:
    """Cuadro sintético horizontal 16:9 con un rectángulo central."""

    frame = np.full((180, 320, 3), 40, dtype=np.uint8)
    frame[40:140, 110:210] = (180, 190, 200)
    return frame


@pytest.fixture
def cuadro_9x16() -> np.ndarray:
    """Cuadro sintético vertical 9:16 con un rectángulo central."""

    frame = np.full((320, 180, 3), 40, dtype=np.uint8)
    frame[80:240, 50:130] = (180, 190, 200)
    return frame


@pytest.fixture
def secuencia_landmarks() -> list[dict[str, list[dict[str, float]]]]:
    """Secuencia determinista de pose y manos con desplazamiento horizontal."""

    sequence = []
    for index in range(12):
        dx = 0.02 * index
        sequence.append(
            {
                "pose": [
                    {"name": "hombro_izq", "x": 0.40 + dx, "y": 0.35, "z": 0.0},
                    {"name": "hombro_der", "x": 0.60 + dx, "y": 0.35, "z": 0.0},
                    {"name": "cadera_izq", "x": 0.42 + dx, "y": 0.75, "z": 0.0},
                    {"name": "cadera_der", "x": 0.58 + dx, "y": 0.75, "z": 0.0},
                    {"name": "nariz", "x": 0.50 + dx, "y": 0.22, "z": 0.0},
                ],
                "left_hand": [
                    {"name": "mano_izq_0", "x": 0.32 + dx, "y": 0.45, "z": 0.0}
                ],
                "right_hand": [
                    {"name": "mano_der_0", "x": 0.68 + dx, "y": 0.45, "z": 0.0}
                ],
            }
        )
    return sequence
