"""Ejecutor principal de Mediapipe tester (cámara en vivo y video grabado)."""

from __future__ import annotations

import importlib.util
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .configuracion import (
    ConfiguracionExtraccionTester,
    SolicitudPruebaMediapipe,
    validar_solicitud_prueba,
)
from .resultados import ResultadoPruebaMediapipe

logger = logging.getLogger(__name__)

NOMBRE_VENTANA_CAMARA = "Mediapipe tester"


def verificar_dependencias_preprocesamiento() -> None:
    """Verifica que OpenCV y MediaPipe estén disponibles en el entorno activo."""

    faltantes = [
        nombre
        for nombre in ("cv2", "mediapipe")
        if importlib.util.find_spec(nombre) is None
    ]
    if faltantes:
        lista = ", ".join(faltantes)
        raise RuntimeError(
            f"Faltan dependencias del perfil 'preprocesamiento' ({lista}) en el entorno "
            "activo. Activa '.venv-preprocesamiento' o instala "
            "'pip install -e \".[preprocesamiento,dev]\"' en '.venv' (sin mezclar extras "
            "de entrenamiento/TensorFlow)."
        )


def _hay_deteccion(landmarks: dict[str, list[Any]]) -> bool:
    return any(bool(puntos) for puntos in landmarks.values())


def _leer_rotacion_video(ruta_video: Path) -> int:
    import cv2

    from ..dataset.conditioning import read_rotation

    captura = cv2.VideoCapture(str(ruta_video))
    if not captura.isOpened():
        return 0
    try:
        return read_rotation(captura)
    finally:
        captura.release()


class EjecutorMediapipeTester:
    """Orquesta la sesión visual de extracción de keypoints en cámara o video."""

    def __init__(
        self,
        *,
        fabrica_fuente: Callable[..., Any] | None = None,
        fabrica_detector: Callable[[Any], Any] | None = None,
        fabrica_escritor: Callable[..., Any] | None = None,
        mostrar_frame: Callable[[str, Any], None] | None = None,
        esperar_tecla: Callable[[int], int] | None = None,
        ventana_visible: Callable[[str], bool] | None = None,
        cerrar_ventanas: Callable[[], None] | None = None,
        verificar_entorno: Callable[[], None] | None = None,
    ) -> None:
        self._fabrica_fuente = fabrica_fuente
        self._fabrica_detector = fabrica_detector
        self._fabrica_escritor = fabrica_escritor
        self._mostrar_frame = mostrar_frame
        self._esperar_tecla = esperar_tecla
        self._ventana_visible = ventana_visible
        self._cerrar_ventanas = cerrar_ventanas
        self._verificar_entorno = (
            verificar_entorno or verificar_dependencias_preprocesamiento
        )

    def _cargar_esqueleto(self, ruta_esqueleto: Path) -> Any:
        from ..render import load_skeleton_config

        esqueleto = load_skeleton_config(ruta_esqueleto)
        if esqueleto.source != "holistic":
            raise ValueError(
                "El archivo de esqueleto debe ser compatible con 'holistic' "
                f"(actual: {esqueleto.source!r}): {ruta_esqueleto}"
            )
        return esqueleto

    def ejecutar(
        self,
        solicitud: SolicitudPruebaMediapipe,
        *,
        base_dir: Path | None = None,
    ) -> ResultadoPruebaMediapipe:
        """Valida la solicitud y ejecuta el modo correspondiente."""

        if self._fabrica_detector is None or self._fabrica_fuente is None:
            self._verificar_entorno()

        configuracion, destino_salida = validar_solicitud_prueba(
            solicitud, base_dir=base_dir
        )
        esqueleto_config = self._cargar_esqueleto(solicitud.ruta_esqueleto)

        if solicitud.modo == "video":
            return self._ejecutar_video(
                solicitud,
                configuracion,
                esqueleto_config,
                destino_salida,
                base_dir=base_dir,
            )
        return self._ejecutar_camara(solicitud, configuracion, esqueleto_config)

    def _crear_detector(self, configuracion: ConfiguracionExtraccionTester) -> Any:
        if self._fabrica_detector is not None:
            return self._fabrica_detector(configuracion.landmarks)
        from ..landmarks import MediaPipeLandmarker

        return MediaPipeLandmarker(configuracion.landmarks)

    def _ejecutar_video(
        self,
        solicitud: SolicitudPruebaMediapipe,
        configuracion: ConfiguracionExtraccionTester,
        esqueleto_config: Any,
        destino_salida: Path | None,
        *,
        base_dir: Path | None = None,
    ) -> ResultadoPruebaMediapipe:
        import cv2

        from ..capture import FrameSource
        from ..config import SourceConfig
        from ..dataset.conditioning import AcondicionadorGeometria
        from ..filters import FilterContext, build_filter_chain
        from ..filters.person_mask import create_mask_provider
        from ..io import VideoFrameWriter
        from ..landmarks import LandmarkSmoother
        from ..metrics import RunMetrics
        from ..render import SkeletonRenderer

        assert solicitud.ruta_video is not None
        assert destino_salida is not None

        base = (base_dir or Path.cwd()).resolve()
        video_path = (
            solicitud.ruta_video.resolve()
            if solicitud.ruta_video.is_absolute()
            else (base / solicitud.ruta_video).resolve()
        )
        source_config = SourceConfig(
            type="file",
            path=str(video_path),
            max_frames=solicitud.max_fotogramas,
        )
        fuente = (
            self._fabrica_fuente(source_config, drop_policy="block")
            if self._fabrica_fuente is not None
            else FrameSource(
                source_config,
                drop_policy="block",
                max_frames=solicitud.max_fotogramas,
            )
        )

        detector = None
        escritor = None
        proveedor_mascara = None
        filtros: list[Any] = []
        fotogramas_procesados = 0
        fotogramas_con_deteccion = 0
        fotogramas_sin_deteccion = 0
        inicio_total = time.perf_counter()
        metricas = RunMetrics(warmup_frames=0, min_fps=15.0)
        creo_archivo = False
        exito = False

        try:
            rotacion = (
                0 if self._fabrica_fuente is not None else _leer_rotacion_video(video_path)
            )
            info = fuente.start()
            output_size = configuracion.crop.output_size
            analysis_size = configuracion.landmarks.analysis_size

            geometria = AcondicionadorGeometria(
                configuracion.crop,
                (info.width, info.height),
                rotation=rotacion,
                mirror=configuracion.mirror,
            )
            detector = self._crear_detector(configuracion)
            suavizador = LandmarkSmoother(configuracion.landmarks.smoothing)
            proveedor_mascara = create_mask_provider(configuracion.mask)
            filtros = build_filter_chain(configuracion.filters)
            contexto_setup = FilterContext(
                frame_index=0,
                timestamp_ms=0.0,
                output_size=output_size,
            )
            for filtro in filtros:
                filtro.setup(contexto_setup)

            renderizador = SkeletonRenderer(esqueleto_config)
            fps_salida = info.effective_fps if info.effective_fps > 0 else 30.0
            escritor = (
                self._fabrica_escritor(destino_salida, fps=fps_salida, size=output_size)
                if self._fabrica_escritor is not None
                else VideoFrameWriter(
                    destino_salida,
                    fps=fps_salida,
                    size=output_size,
                    fourcc="mp4v",
                )
            )
            creo_archivo = True

            ultima_mascara = None
            ultimo_indice_mascara = -1
            interpolacion = (
                cv2.INTER_AREA
                if analysis_size[0] < output_size[0]
                else cv2.INTER_LINEAR
            )

            while True:
                capturado = fuente.read(timeout=10.0)
                if capturado is None:
                    break

                inicio_frame = time.perf_counter()
                fotograma_base = geometria.encuadrar(capturado.frame)
                fotograma_analisis = cv2.resize(
                    fotograma_base,
                    analysis_size,
                    interpolation=interpolacion,
                )
                landmarks = detector.detect(fotograma_analisis, capturado.timestamp_ms)
                landmarks = suavizador.apply(landmarks)
                geometria.set_landmarks(landmarks, frame_index=capturado.index)

                if _hay_deteccion(landmarks):
                    fotogramas_con_deteccion += 1
                else:
                    fotogramas_sin_deteccion += 1

                if (
                    ultima_mascara is None
                    or ultimo_indice_mascara < 0
                    or capturado.index - ultimo_indice_mascara >= configuracion.mask.every_n
                ):
                    ultima_mascara = proveedor_mascara.get(
                        fotograma_base,
                        landmarks,
                        capturado.timestamp_ms,
                        output_size,
                    )
                    ultimo_indice_mascara = capturado.index

                contexto_filtro = FilterContext(
                    frame_index=capturado.index,
                    timestamp_ms=capturado.timestamp_ms,
                    output_size=output_size,
                    mask=ultima_mascara,
                    landmarks=landmarks,
                )
                fotograma_salida = fotograma_base.copy()
                for filtro in filtros:
                    fotograma_salida = filtro.apply(fotograma_salida, contexto_filtro)

                renderizador.draw(fotograma_salida, landmarks)
                escritor.write(fotograma_salida)

                fotogramas_procesados += 1
                ahora = time.perf_counter()
                metricas.add(
                    process_ms=(ahora - inicio_frame) * 1000.0,
                    timestamp_ms=capturado.timestamp_ms,
                    wall_time=ahora,
                )

            if fotogramas_procesados == 0:
                raise RuntimeError(
                    f"El video de entrada no entregó fotogramas legibles: {solicitud.ruta_video}"
                )

            exito = True
            resumen_metricas = metricas.summary()
            duracion_s = max(0.0, time.perf_counter() - inicio_total)
            return ResultadoPruebaMediapipe(
                modo="video",
                configuracion=str(solicitud.ruta_config),
                esqueleto=str(solicitud.ruta_esqueleto),
                entrada=str(solicitud.ruta_video),
                video_salida=str(destino_salida),
                filtros_aplicados=configuracion.nombres_filtros_activos,
                fotogramas_procesados=fotogramas_procesados,
                fotogramas_con_deteccion=fotogramas_con_deteccion,
                fotogramas_sin_deteccion=fotogramas_sin_deteccion,
                duracion_s=round(duracion_s, 3),
                fps_medio=float(resumen_metricas["mean_fps"]),
                latencia_p95_ms=float(resumen_metricas["p95_frame_ms"]),
                interrumpido=False,
            )
        finally:
            fuente.stop()
            if detector is not None:
                detector.close()
            if proveedor_mascara is not None:
                proveedor_mascara.close()
            for filtro in filtros:
                filtro.close()
            if escritor is not None:
                escritor.close()
            if creo_archivo and not exito and fotogramas_procesados == 0:
                destino_salida.unlink(missing_ok=True)

    def _ejecutar_camara(
        self,
        solicitud: SolicitudPruebaMediapipe,
        configuracion: ConfiguracionExtraccionTester,
        esqueleto_config: Any,
    ) -> ResultadoPruebaMediapipe:
        import cv2

        from ..capture import FrameSource
        from ..config import SourceConfig
        from ..dataset.conditioning import AcondicionadorGeometria
        from ..landmarks import LandmarkSmoother
        from ..metrics import RunMetrics
        from ..render import SkeletonRenderer

        indice = int(solicitud.indice_camara or 0)
        source_config = SourceConfig(
            type="camera",
            index=indice,
            max_frames=solicitud.max_fotogramas,
        )
        fuente = (
            self._fabrica_fuente(source_config, drop_policy="oldest")
            if self._fabrica_fuente is not None
            else FrameSource(
                source_config,
                drop_policy="oldest",
                max_frames=solicitud.max_fotogramas,
            )
        )

        mostrar = self._mostrar_frame or cv2.imshow
        esperar = self._esperar_tecla or cv2.waitKey
        ventana_abierta = self._ventana_visible or (
            lambda nombre: cv2.getWindowProperty(nombre, cv2.WND_PROP_VISIBLE) >= 1
        )
        cerrar_ventanas = self._cerrar_ventanas or cv2.destroyAllWindows

        detector = None
        fotogramas_procesados = 0
        fotogramas_con_deteccion = 0
        fotogramas_sin_deteccion = 0
        interrumpido = False
        ventana_creada = False
        inicio_total = time.perf_counter()
        metricas = RunMetrics(warmup_frames=0, min_fps=15.0)

        try:
            try:
                info = fuente.start()
            except Exception as exc:
                raise RuntimeError(
                    f"No se pudo acceder a la cámara (índice {indice}): {exc}"
                ) from exc

            output_size = configuracion.crop.output_size
            analysis_size = configuracion.landmarks.analysis_size
            geometria = AcondicionadorGeometria(
                configuracion.crop,
                (info.width, info.height),
                rotation=0,
                mirror=configuracion.mirror,
            )
            detector = self._crear_detector(configuracion)
            suavizador = LandmarkSmoother(configuracion.landmarks.smoothing)
            renderizador = SkeletonRenderer(esqueleto_config)
            interpolacion = (
                cv2.INTER_AREA
                if analysis_size[0] < output_size[0]
                else cv2.INTER_LINEAR
            )

            while True:
                if (
                    solicitud.max_fotogramas is not None
                    and fotogramas_procesados >= solicitud.max_fotogramas
                ):
                    break

                capturado = fuente.read(timeout=5.0)
                if capturado is None:
                    logger.warning(
                        "Se perdió el flujo de la cámara (índice %d); cerrando sesión.",
                        indice,
                    )
                    interrumpido = True
                    break

                inicio_frame = time.perf_counter()
                fotograma_base = geometria.encuadrar(capturado.frame)
                fotograma_analisis = cv2.resize(
                    fotograma_base,
                    analysis_size,
                    interpolation=interpolacion,
                )
                landmarks = detector.detect(fotograma_analisis, capturado.timestamp_ms)
                landmarks = suavizador.apply(landmarks)
                geometria.set_landmarks(landmarks, frame_index=capturado.index)

                if _hay_deteccion(landmarks):
                    fotogramas_con_deteccion += 1
                else:
                    fotogramas_sin_deteccion += 1

                renderizador.draw(fotograma_base, landmarks)

                if solicitud.mostrar_ventana:
                    try:
                        mostrar(NOMBRE_VENTANA_CAMARA, fotograma_base)
                        ventana_creada = True
                    except cv2.error as exc:
                        raise RuntimeError(
                            "No se pudo abrir la ventana de visualización en tiempo real "
                            f"(¿entorno sin pantalla?): {exc}"
                        ) from exc

                fotogramas_procesados += 1
                ahora = time.perf_counter()
                metricas.add(
                    process_ms=(ahora - inicio_frame) * 1000.0,
                    timestamp_ms=capturado.timestamp_ms,
                    wall_time=ahora,
                )

                if solicitud.mostrar_ventana:
                    tecla = esperar(1)
                    if tecla != -1 and (tecla & 0xFF) == ord("q"):
                        break
                    try:
                        if not ventana_abierta(NOMBRE_VENTANA_CAMARA):
                            break
                    except cv2.error:
                        break

            resumen_metricas = metricas.summary()
            duracion_s = max(0.0, time.perf_counter() - inicio_total)
            return ResultadoPruebaMediapipe(
                modo="camara",
                configuracion=str(solicitud.ruta_config),
                esqueleto=str(solicitud.ruta_esqueleto),
                entrada=f"camara:{indice}",
                video_salida=None,
                filtros_aplicados=[],
                fotogramas_procesados=fotogramas_procesados,
                fotogramas_con_deteccion=fotogramas_con_deteccion,
                fotogramas_sin_deteccion=fotogramas_sin_deteccion,
                duracion_s=round(duracion_s, 3),
                fps_medio=float(resumen_metricas["mean_fps"]),
                latencia_p95_ms=float(resumen_metricas["p95_frame_ms"]),
                interrumpido=interrumpido,
            )
        finally:
            fuente.stop()
            if detector is not None:
                detector.close()
            if ventana_creada:
                try:
                    cerrar_ventanas()
                except cv2.error:
                    pass


def ejecutar_mediapipe_tester(
    solicitud: SolicitudPruebaMediapipe,
    *,
    base_dir: Path | None = None,
) -> ResultadoPruebaMediapipe:
    """Atajo funcional para ejecutar Mediapipe tester con dependencias reales."""

    return EjecutorMediapipeTester().ejecutar(solicitud, base_dir=base_dir)
