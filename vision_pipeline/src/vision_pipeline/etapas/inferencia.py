"""Etapa 4: inferencia de videos externos con el paquete entrenado."""

from __future__ import annotations

import platform
from pathlib import Path
import time
from typing import Any

import numpy as np

from .comun import ErrorEtapa, dependencias_relevantes
from .configuracion import ConfiguracionEtapas
from .ejecucion import transaccion_etapa
from .manifests import validar_manifest_etapa_anterior

_DEPENDENCIAS_INFERENCIA = (
    "numpy",
    "pydantic",
    "opencv-contrib-python",
    "mediapipe",
    "ai-edge-litert",
)


def _resolver_config(valor: str | Path, base_dir: Path) -> Path:
    ruta = Path(valor)
    return ruta.resolve() if ruta.is_absolute() else (base_dir / ruta).resolve()


def ejecutar_inferencia(
    config: ConfiguracionEtapas,
    *,
    base_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    videos: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Consume el paquete validado y genera resultados/manifiesto de inferencia."""

    with transaccion_etapa(
        "inferencia",
        config,
        base_dir=base_dir,
        config_path=config_path,
        dependencias=dependencias_relevantes(_DEPENDENCIAS_INFERENCIA),
    ) as ctx:
        inicio = time.perf_counter()
        entrada = ctx.rutas.inferencia_entrada
        manifest_modelo = validar_manifest_etapa_anterior(
            entrada, "entrenamiento", base_dir=ctx.base_manifest
        )
        salidas_modelo = manifest_modelo.get("outputs", [])
        paquete = next(
            (
                ctx.base_manifest / item["path"]
                for item in salidas_modelo
                if item.get("kind") == "paquete"
            ),
            entrada / "paquete",
        )
        if not paquete.is_dir():
            raise ErrorEtapa(
                f"El manifest de entrenamiento no contiene un paquete disponible: {paquete}",
                codigo="paquete_no_encontrado",
            )

        lista_videos = list(videos or config.inferencia.videos)
        if not lista_videos:
            raise ErrorEtapa(
                "Indica al menos un video con --video o config.inferencia.videos",
                codigo="videos_ausentes",
            )
        videos_resueltos: list[Path] = []
        for valor in lista_videos:
            ruta = Path(valor).expanduser()
            if not ruta.is_absolute():
                ruta = (ctx.base_dir / ruta).resolve()
            if not ruta.is_file():
                raise ErrorEtapa(f"No existe el video externo: {ruta}", codigo="video_ausente")
            videos_resueltos.append(ruta)

        ctx.entrada(entrada, "paquete")
        try:
            from ..clasificacion.video_externo import procesar_videos_externos
        except ImportError as error:  # pragma: no cover - depende del entorno
            raise ErrorEtapa(
                "No se pudo cargar el adaptador de inferencia; instala el extra 'inferencia': "
                f"{error}",
                codigo="dependencia_ausente",
            ) from error

        config_dataset = _resolver_config("config/dataset.json", ctx.base_dir)
        config_clasificacion = _resolver_config(
            config.entrenamiento.config_clasificacion, ctx.base_dir
        )
        resultados: list[dict[str, Any]] = []
        latencias_video_ms: list[float] = []
        for indice, video in enumerate(videos_resueltos):
            salida_video = ctx.temporal / f"video_{indice:04d}"
            inicio_video = time.perf_counter()
            resultado = procesar_videos_externos(
                video=video,
                paquete=paquete,
                salida=salida_video,
                estrategia=config.inferencia.estrategia,
                config_dataset=config_dataset,
                config_clasificacion=config_clasificacion,
            )
            latencias_video_ms.append((time.perf_counter() - inicio_video) * 1000.0)
            resultados.extend(resultado.get("resultados", []))

        import json

        ruta_resultados = ctx.temporal / "resultados.json"
        ruta_resultados.write_text(
            json.dumps(
                {"total": len(resultados), "resultados": resultados},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        for video in videos_resueltos:
            ctx.entrada(video, "video")
        duracion_total = time.perf_counter() - inicio
        ctx.manifest["configuration"] = {
            "inferencia": {
                "estrategia": config.inferencia.estrategia,
                "videos": [video.name for video in videos_resueltos],
                "paquete": paquete.name,
            }
        }
        rendimiento = {
            "unidad": "video",
            "latencia_ms_media": float(np.mean(latencias_video_ms)),
            "latencia_ms_p95": float(np.percentile(latencias_video_ms, 95)),
            "tasa_unidad_s": len(videos_resueltos) / max(duracion_total, 1e-9),
            "condiciones": {
                "equipo": platform.node() or "equipo local",
                "sistema_operativo": platform.platform(),
                "descripcion_carga": f"{len(videos_resueltos)} video(s) externo(s)",
            },
        }
        return ctx.completar(
            rutas_salida=[(ruta_resultados, "archivo", len(resultados))],
            rendimiento=rendimiento,
        )

