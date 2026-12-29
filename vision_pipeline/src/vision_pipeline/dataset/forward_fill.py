"""Relleno temporal hacia adelante (forward_fill) sobre keyframes seleccionados."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .models import DetectionFlags, FrameKeypoints, Keypoint3D

GRUPOS_ANATOMICOS = ("pose", "face", "left_hand", "right_hand")


@dataclass(slots=True)
class ResumenForwardFill:
    """Conteo trazable de frames, grupos y keypoints completados por forward_fill."""

    frames_evaluados: int = 0
    frames_completados: int = 0
    puntos_completados: int = 0
    grupos_completados: int = 0
    por_grupo: dict[str, int] = field(
        default_factory=lambda: {grupo: 0 for grupo in GRUPOS_ANATOMICOS}
    )

    def acumular(self, otro: "ResumenForwardFill") -> None:
        self.frames_evaluados += otro.frames_evaluados
        self.frames_completados += otro.frames_completados
        self.puntos_completados += otro.puntos_completados
        self.grupos_completados += otro.grupos_completados
        for grupo in GRUPOS_ANATOMICOS:
            self.por_grupo[grupo] = self.por_grupo.get(grupo, 0) + otro.por_grupo.get(grupo, 0)

    def a_diccionario(self) -> dict[str, Any]:
        return {
            "frames_evaluados": self.frames_evaluados,
            "frames_completados": self.frames_completados,
            "puntos_completados": self.puntos_completados,
            "grupos_completados": self.grupos_completados,
            "por_grupo": {grupo: int(self.por_grupo.get(grupo, 0)) for grupo in GRUPOS_ANATOMICOS},
        }


def _confianza_efectiva(punto: Keypoint3D) -> float:
    if punto.presence is not None:
        return min(float(punto.visibility), float(punto.presence))
    return float(punto.visibility)


def _es_keypoint_valido(punto: Keypoint3D, umbral_confianza: float) -> bool:
    if punto.out_of_frame:
        return False
    return _confianza_efectiva(punto) >= umbral_confianza


def aplicar_forward_fill(
    frames: list[FrameKeypoints],
    *,
    umbral_confianza: float = 0.5,
) -> tuple[list[FrameKeypoints], ResumenForwardFill]:
    """Completa puntos faltantes o de baja confianza usando el keyframe anterior más reciente.

    Reglas:
    - Evalúa cada grupo anatómico (`pose`, `face`, `left_hand`, `right_hand`) y cada keypoint
      individual contra `umbral_confianza` y `out_of_frame`.
    - Si un grupo está ausente o vacío y existe historial previo en la misma muestra,
      reconstruye el grupo copiando coordenadas, `visibility` y `presence` de la última
      detección válida de cada punto, fijando `out_of_frame=False` y activando
      `detection.<grupo>=True`.
    - Si no existe historial previo para un punto o grupo, no rellena desde frames futuros.
    - Conserva intactos los keypoints válidamente detectados y el esquema 1.1.
    """

    resumen = ResumenForwardFill(frames_evaluados=len(frames))
    if not frames:
        return [], resumen

    ultimo_valido: dict[str, dict[str, Keypoint3D]] = {
        grupo: {} for grupo in GRUPOS_ANATOMICOS
    }
    resultado: list[FrameKeypoints] = []

    for frame in frames:
        frame_tuvo_relleno = False
        nuevos_grupos: dict[str, list[Keypoint3D]] = {}
        det_actual: dict[str, bool] = {
            grupo: bool(getattr(frame.detection, grupo, False))
            for grupo in GRUPOS_ANATOMICOS
        }

        for grupo in GRUPOS_ANATOMICOS:
            puntos_actuales = list(frame.groups.get(grupo, []))
            historial_grupo = ultimo_valido[grupo]

            # Caso 1: grupo ausente o no detectado en el frame actual
            if not puntos_actuales or not det_actual[grupo]:
                if historial_grupo:
                    reconstruidos = [
                        punto.model_copy(deep=True, update={"out_of_frame": False})
                        for punto in sorted(historial_grupo.values(), key=lambda p: (p.id, p.name))
                    ]
                    nuevos_grupos[grupo] = reconstruidos
                    det_actual[grupo] = True
                    frame_tuvo_relleno = True
                    resumen.grupos_completados += 1
                    resumen.puntos_completados += len(reconstruidos)
                    resumen.por_grupo[grupo] += len(reconstruidos)
                else:
                    nuevos_grupos[grupo] = [p.model_copy(deep=True) for p in puntos_actuales]
                continue

            # Caso 2: grupo presente; evaluar keypoint por keypoint
            nuevos_puntos: list[Keypoint3D] = []
            alguno_valido_o_rellenado = False
            for punto in puntos_actuales:
                if _es_keypoint_valido(punto, umbral_confianza):
                    copia = punto.model_copy(deep=True)
                    historial_grupo[punto.name] = copia
                    nuevos_puntos.append(copia)
                    alguno_valido_o_rellenado = True
                else:
                    previo = historial_grupo.get(punto.name)
                    if previo is not None:
                        relleno = previo.model_copy(deep=True, update={"out_of_frame": False})
                        nuevos_puntos.append(relleno)
                        frame_tuvo_relleno = True
                        alguno_valido_o_rellenado = True
                        resumen.puntos_completados += 1
                        resumen.por_grupo[grupo] += 1
                    else:
                        nuevos_puntos.append(punto.model_copy(deep=True))

            nuevos_grupos[grupo] = nuevos_puntos
            if alguno_valido_o_rellenado:
                det_actual[grupo] = True

        if frame_tuvo_relleno:
            resumen.frames_completados += 1

        resultado.append(
            FrameKeypoints(
                frame_index=frame.frame_index,
                timestamp_ms=frame.timestamp_ms,
                image=frame.image,
                groups=nuevos_grupos,
                scores=frame.scores.model_copy(deep=True),
                detection=DetectionFlags(**det_actual),
            )
        )

    return resultado, resumen
