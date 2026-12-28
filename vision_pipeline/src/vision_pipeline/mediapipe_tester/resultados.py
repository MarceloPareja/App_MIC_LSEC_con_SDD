"""Modelos de resultado del submódulo Mediapipe tester."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ResultadoPruebaMediapipe(BaseModel):
    """Resumen estructurado emitido al finalizar una sesión de Mediapipe tester."""

    model_config = ConfigDict(extra="forbid")

    modo: Literal["camara", "video"]
    configuracion: str
    esqueleto: str
    entrada: str
    video_salida: str | None = None
    filtros_aplicados: list[str] = Field(default_factory=list)
    fotogramas_procesados: int = 0
    fotogramas_con_deteccion: int = 0
    fotogramas_sin_deteccion: int = 0
    duracion_s: float = 0.0
    fps_medio: float = 0.0
    latencia_p95_ms: float = 0.0
    interrumpido: bool = False

    def resumen_legible(self) -> str:
        """Genera una línea de resumen comprensible en español."""

        estado = " (interrumpido)" if self.interrumpido else ""
        if self.modo == "video":
            return (
                f"Mediapipe tester [video]{estado}: salida={self.video_salida}, "
                f"{self.fotogramas_procesados} fotogramas "
                f"(con detección={self.fotogramas_con_deteccion}, "
                f"sin detección={self.fotogramas_sin_deteccion}), "
                f"duración={self.duracion_s:.3f} s, "
                f"FPS medios={self.fps_medio:.2f}, "
                f"p95={self.latencia_p95_ms:.1f} ms."
            )
        return (
            f"Mediapipe tester [cámara]{estado}: entrada={self.entrada}, "
            f"{self.fotogramas_procesados} fotogramas "
            f"(con detección={self.fotogramas_con_deteccion}, "
            f"sin detección={self.fotogramas_sin_deteccion}), "
            f"duración={self.duracion_s:.3f} s, "
            f"FPS medios={self.fps_medio:.2f}, "
            f"p95={self.latencia_p95_ms:.1f} ms."
        )
