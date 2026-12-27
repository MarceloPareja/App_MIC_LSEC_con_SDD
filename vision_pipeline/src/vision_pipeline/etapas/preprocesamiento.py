"""Etapa 1: preprocesamiento y extracción de frames/keypoints en ``dataset_out``."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .comun import ErrorEtapa, dependencias_relevantes, resumir_rendimiento
from .configuracion import ConfiguracionEtapas
from .ejecucion import transaccion_etapa

_DEPENDENCIAS_PREPROCESAMIENTO = (
    "numpy",
    "pydantic",
    "opencv-contrib-python",
    "opencv-python",
    "mediapipe",
)


class _AnalizadorCronometrado:
    """Envuelve el analizador real para medir la latencia por muestra."""

    def __init__(self, analizador: Any) -> None:
        self._analizador = analizador
        self.latencias_ms: list[float] = []

    def analyze(self, sample: Any, *, limit_frames: int | None = None) -> Any:
        inicio = time.perf_counter()
        resultado = self._analizador.analyze(sample, limit_frames=limit_frames)
        self.latencias_ms.append((time.perf_counter() - inicio) * 1000.0)
        return resultado

    def __getattr__(self, nombre: str) -> Any:
        return getattr(self._analizador, nombre)


def _resolver_config_dataset(ruta_config: str | Path, base_actual: Path) -> Path:
    ruta = Path(ruta_config)
    if not ruta.is_absolute():
        ruta = base_actual / ruta
    return ruta.resolve()


def ejecutar_preprocesamiento(
    config: ConfiguracionEtapas,
    *,
    base_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    analyzer: Any | None = None,
) -> dict[str, Any]:
    """Ejecuta una pasada completa de preprocesamiento con una única estrategia."""

    deps = dependencias_relevantes(_DEPENDENCIAS_PREPROCESAMIENTO)
    with transaccion_etapa(
        "preprocesamiento",
        config,
        base_dir=base_dir,
        config_path=config_path,
        dependencias=deps,
    ) as ctx:
        opciones = config.preprocesamiento
        entrada = ctx.rutas.preprocesamiento_entrada
        if not entrada.is_dir():
            raise ErrorEtapa(
                f"No existe el directorio de entrada del dataset: {entrada}",
                codigo="entrada_invalida",
            )
        ruta_config_dataset = _resolver_config_dataset(
            opciones.dataset_config, ctx.base_dir
        )
        if not ruta_config_dataset.is_file():
            raise ErrorEtapa(
                f"No existe la configuración del dataset: {ruta_config_dataset}",
                codigo="entrada_invalida",
            )
        try:
            from ..dataset.analyzer import VideoAnalyzer
            from ..dataset.builder import DatasetBuilder
            from ..dataset.config import load_dataset_config
        except ImportError as error:  # pragma: no cover - depende del entorno
            raise ErrorEtapa(
                "Falta una dependencia opcional del entorno de preprocesamiento "
                f"(instala el extra 'preprocesamiento'): {error}",
                codigo="dependencia_ausente",
            ) from error

        try:
            config_dataset = load_dataset_config(ruta_config_dataset)
        except Exception as error:  # noqa: BLE001 - configuración corrupta
            raise ErrorEtapa(
                f"Configuración de dataset inválida: {error}",
                codigo="configuracion_dataset_invalida",
            ) from error

        config_efectiva = config_dataset.model_copy(
            update={
                "dataset": config_dataset.dataset.model_copy(
                    update={"root": entrada, "output_root": ctx.salida, "resume": False}
                ),
                "sampling": config_dataset.sampling.model_copy(
                    update={"strategies": [opciones.estrategia]}
                ),
            }
        )
        base_analizador = analyzer if analyzer is not None else VideoAnalyzer(config_efectiva)
        cronometrado = _AnalizadorCronometrado(base_analizador)
        builder = DatasetBuilder(config_efectiva, analyzer=cronometrado)

        try:
            resultado = builder.build(
                dataset_root=entrada,
                output_root=ctx.temporal,
                subsets=list(opciones.subconjuntos),
                strategies=[opciones.estrategia],
                max_videos=opciones.max_videos,
                force=True,
                dry_run=False,
                ignore_audio=True,
            )
        except ImportError as error:
            raise ErrorEtapa(
                "Falta una dependencia opcional del entorno de preprocesamiento "
                f"(instala el extra 'preprocesamiento'): {error}",
                codigo="dependencia_ausente",
            ) from error
        except ErrorEtapa:
            raise
        except Exception as error:  # noqa: BLE001 - fallo controlado de la pasada
            raise ErrorEtapa(
                f"Falló la construcción del dataset: {type(error).__name__}: {error}",
                codigo="dataset_corrupto",
            ) from error

        entradas = list(resultado.entries or [])
        fallidas = [entrada for entrada in entradas if entrada.status == "failed"]
        if not entradas:
            raise ErrorEtapa(
                "El dataset no produjo muestras elegibles para preprocesar",
                codigo="dataset_vacio",
            )
        if fallidas:
            detalle = "; ".join(
                f"{item.sample_id}: {item.error or 'sin detalle'}"
                for item in fallidas[:5]
            )
            raise ErrorEtapa(
                f"Fallaron {len(fallidas)} muestra(s) durante el preprocesamiento: {detalle}",
                codigo="muestra_fallida",
            )
        index_path = Path(resultado.index_path or (ctx.temporal / "index.csv"))
        summary_path = Path(resultado.summary_path or (ctx.temporal / "summary.json"))
        if not index_path.is_file() or not summary_path.is_file():
            raise ErrorEtapa(
                "La pasada temporal no generó index.csv y summary.json completos",
                codigo="salida_incompleta",
            )

        ctx.entrada(entrada, "dataset")
        ctx.entrada(ruta_config_dataset, "archivo")

        rendimiento = resumir_rendimiento(
            cronometrado.latencias_ms,
            unidad="muestra",
            descripcion_carga=(
                "ejecución local en serie sobre el dataset configurado; "
                "latencia medida por llamada a VideoAnalyzer.analyze"
            ),
        )
        configuracion_manifest = {
            "preprocesamiento": {
                "estrategia": opciones.estrategia,
                "subconjuntos": list(opciones.subconjuntos),
                "max_videos": opciones.max_videos,
                "dataset_config": ruta_config_dataset.name,
                "target_frames": config_efectiva.sampling.target_frames,
                "resultado": {
                    "samples": resultado.summary.samples,
                    "variants_ok": resultado.summary.variants_ok,
                    "variants_partial": resultado.summary.variants_partial,
                    "variants_failed": resultado.summary.variants_failed,
                    "frames_processed": resultado.summary.metrics.frames_processed,
                    "keyframes_selected": resultado.summary.metrics.keyframes_selected,
                },
            }
        }
        ctx.manifest["configuration"] = configuracion_manifest
        ctx.completar(
            rutas_salida=[
                (ctx.salida, "dataset", None),
                (ctx.salida / "index.csv", "archivo", None),
                (ctx.salida / "summary.json", "archivo", None),
            ],
            rendimiento=rendimiento,
        )
        return ctx.manifest
