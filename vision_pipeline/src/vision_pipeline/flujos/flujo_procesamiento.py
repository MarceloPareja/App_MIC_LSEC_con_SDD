"""Flujo de procesamiento sobre video grabado o stream en ventanas.

Carga un paquete TFLite entrenado con bloque ``flujo_entrenamiento`` y aplica
exactamente la estrategia de muestreo, filtros, preprocesamiento y normalización
registrados antes de inferir. No entrena, no recalibra umbrales y no importa
scikit-learn ni matplotlib.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..clasificacion.datos import (
    ErrorClasificacion,
    cargar_configuracion,
)
from .comun import (
    ESQUEMA_FLUJO_ENTRENAMIENTO,
    VERSION_NORMALIZACION,
    ErrorConfiguracion,
    ErrorProcesamiento,
    construir_filtros,
    construir_normalizacion,
    construir_preprocesamiento,
    validar_ruta_salida,
)
from .configuracion import (
    cargar_config_flujo_procesamiento,
    dependencias_graficos_disponibles,
)

ESTADOS_PROCESAMIENTO = ("reconocido", "indeterminado", "invalido")


class ResultadoProcesamiento(BaseModel):
    """Contrato JSON de salida del flujo de procesamiento."""

    model_config = ConfigDict(extra="forbid")

    solicitud_id: str
    secuencia_id: str
    origen: dict[str, Any]
    estado: Literal["reconocido", "indeterminado", "invalido"]
    glosa: str | None = None
    confianza: float | None = None
    probabilidades: dict[str, float] | None = None
    cobertura: float | None = None
    cobertura_por_grupo: dict[str, float] = Field(default_factory=dict)
    motivo: str | None = None
    version_modelo: str
    hash_paquete: str
    configuracion_procesamiento: dict[str, Any]

    @model_validator(mode="after")
    def _validar_estado(self) -> "ResultadoProcesamiento":
        if self.estado == "reconocido":
            if not self.glosa:
                raise ValueError("estado reconocido requiere glosa")
            if self.motivo is not None:
                raise ValueError("estado reconocido no debe incluir motivo")
        else:
            if self.glosa is not None:
                raise ValueError("solo reconocido puede incluir glosa confirmada")
            if self.motivo is None or not str(self.motivo).strip():
                raise ValueError(f"estado {self.estado} requiere motivo no vacío")
        return self


class VentanaStream(BaseModel):
    """Resultado de una ventana consecutiva de stream."""

    model_config = ConfigDict(extra="forbid")

    solicitud_id: str
    indice_ventana: int
    inicio_s: float
    fin_s: float
    cuadros_recibidos: int
    completa: bool
    resultado: dict[str, Any]


def _ahora_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def nuevo_solicitud_id(prefijo: str = "proc") -> str:
    return f"{prefijo}_{_ahora_iso()}_{uuid.uuid4().hex[:8]}"


def validar_paquete_procesamiento(ruta_paquete: str | Path) -> dict[str, Any]:
    """Valida el paquete y su bloque de flujo; rechaza incompatibilidades."""

    from ..clasificacion.inferencia import validar_paquete

    try:
        validado = validar_paquete(ruta_paquete)
    except ErrorProcesamiento:
        raise
    except ErrorClasificacion as error:
        raise ErrorProcesamiento(
            f"Paquete inválido para procesamiento: {error}"
        ) from error
    metadatos = dict(validado.metadatos)
    bloque = metadatos.get("flujo_entrenamiento")
    if not isinstance(bloque, dict) or not bloque:
        raise ErrorProcesamiento(
            "El paquete no contiene el bloque flujo_entrenamiento requerido por "
            "el flujo de procesamiento; entrénalo con flujo-entrenamiento"
        )
    estrategia = metadatos.get("estrategia_muestreo")
    if not isinstance(estrategia, str) or not estrategia.strip():
        raise ErrorProcesamiento(
            "El paquete no declara estrategia_muestreo; vuelve a exportarlo con el flujo"
        )
    if estrategia not in ("uniform", "motion", "quality", "histogram"):
        raise ErrorProcesamiento(
            f"estrategia_muestreo desconocida en el paquete: {estrategia!r}"
        )
    version_esquema = metadatos.get("version_esquema_flujo") or bloque.get(
        "version_esquema"
    )
    if version_esquema != ESQUEMA_FLUJO_ENTRENAMIENTO:
        raise ErrorProcesamiento(
            f"version_esquema_flujo incompatible: {version_esquema!r}; "
            f"se espera {ESQUEMA_FLUJO_ENTRENAMIENTO!r}"
        )
    muestreo = bloque.get("muestreo")
    if not isinstance(muestreo, dict) or muestreo.get("estrategia") != estrategia:
        raise ErrorProcesamiento(
            "Inconsistencia entre estrategia_muestreo y flujo_entrenamiento.muestreo.estrategia"
        )
    preprocesamiento = bloque.get("preprocesamiento")
    filtros = bloque.get("filtros")
    normalizacion = bloque.get("normalizacion")
    if not isinstance(preprocesamiento, dict) or not isinstance(filtros, list):
        raise ErrorProcesamiento(
            "El bloque flujo_entrenamiento no declara preprocesamiento y filtros válidos"
        )
    if not isinstance(normalizacion, dict):
        raise ErrorProcesamiento(
            "El bloque flujo_entrenamiento no declara normalizacion válida"
        )
    version_normalizacion = normalizacion.get("version_normalizacion")
    if version_normalizacion != VERSION_NORMALIZACION:
        raise ErrorProcesamiento(
            "version_normalizacion incompatible: "
            f"{version_normalizacion!r}; se espera {VERSION_NORMALIZACION!r}"
        )

    # Reconstruir la configuración de dataset exactamente como se registró.
    base_dataset_path = Path(__file__).resolve().parents[3] / "config" / "dataset.json"
    try:
        base_dataset = json.loads(base_dataset_path.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001
        raise ErrorProcesamiento(
            f"No se pudo leer la configuración base de dataset: {error}"
        ) from error
    for clave in ("crop", "mask", "mirror", "landmarks", "sampling"):
        if clave in preprocesamiento:
            base_dataset[clave] = preprocesamiento[clave]
    filtros_config: list[dict[str, Any]] = []
    for filtro in filtros:
        if not isinstance(filtro, dict) or not filtro.get("nombre"):
            raise ErrorProcesamiento("Filtro inválido en flujo_entrenamiento.filtros")
        parametros = filtro.get("parametros") or {}
        if not isinstance(parametros, dict):
            raise ErrorProcesamiento(
                f"Parámetros inválidos para el filtro {filtro.get('nombre')!r}"
            )
        filtros_config.append(
            {"name": filtro["nombre"], "enabled": True, **parametros}
        )
    base_dataset["filters"] = filtros_config
    try:
        from ..dataset.config import DatasetConfig

        dataset_config = DatasetConfig.model_validate(base_dataset)
    except Exception as error:  # noqa: BLE001
        raise ErrorProcesamiento(
            f"El paquete declara filtros o preprocesamiento no reproducibles: {error}"
        ) from error
    try:
        huella_dataset = construir_preprocesamiento(dataset_config)
        filtros_reconstruidos = construir_filtros(dataset_config)
    except Exception as error:  # noqa: BLE001
        raise ErrorProcesamiento(
            f"No se pudo reconstruir el preprocesamiento del paquete: {error}"
        ) from error
    hash_esperado = preprocesamiento.get("hash_preprocesamiento")
    if not hash_esperado:
        raise ErrorProcesamiento(
            "El paquete no declara preprocesamiento.hash_preprocesamiento"
        )
    if huella_dataset.get("hash_preprocesamiento") != hash_esperado:
        raise ErrorProcesamiento(
            "hash_preprocesamiento incompatible: el entorno no reproduce el "
            "preprocesamiento registrado en el paquete"
        )
    if filtros_reconstruidos != filtros:
        raise ErrorProcesamiento(
            "Los filtros registrados en el paquete no coinciden con la configuración "
            "reproducible del entorno"
        )

    # Reconstruir normalización efectiva.
    try:
        base_clasif = cargar_configuracion()
    except Exception as error:  # noqa: BLE001
        raise ErrorProcesamiento(
            f"No se pudo leer la configuración base del clasificador: {error}"
        ) from error
    base_clasif["normalizacion"] = {
        clave: normalizacion[clave]
        for clave in (
            "version_normalizacion",
            "puntos_hombros",
            "epsilon_escala",
            "mascara_visibilidad_minima",
        )
        if clave in normalizacion
    }
    if "orden_puntos" in normalizacion:
        base_clasif["orden_puntos"] = normalizacion["orden_puntos"]
    if "version_normalizacion" in normalizacion:
        base_clasif["version_normalizacion"] = normalizacion["version_normalizacion"]
    try:
        normalizacion_reconstruida = construir_normalizacion(base_clasif)
    except Exception as error:  # noqa: BLE001
        raise ErrorProcesamiento(
            f"No se pudo reconstruir la normalización del paquete: {error}"
        ) from error
    if normalizacion_reconstruida != normalizacion:
        raise ErrorProcesamiento(
            "normalizacion incompatible: el entorno no reproduce la normalización "
            "registrada en el paquete"
        )
    return {
        "validado": validado,
        "metadatos": metadatos,
        "bloque": bloque,
        "estrategia_muestreo": estrategia,
        "dataset_config": dataset_config,
        "dataset_config_dict": base_dataset,
        "clasificacion_config": base_clasif,
        "preprocesamiento": preprocesamiento,
        "normalizacion": normalizacion,
        "version_normalizacion": normalizacion_reconstruida.get(
            "version_normalizacion"
        ),
        "hash_preprocesamiento": hash_esperado,
    }


def _config_resultado(
    contexto: dict[str, Any], *, ventana_stream_s: float | None
) -> dict[str, Any]:
    return {
        "estrategia_muestreo": contexto["estrategia_muestreo"],
        "hash_preprocesamiento": contexto["hash_preprocesamiento"],
        "version_normalizacion": contexto["version_normalizacion"],
        "ventana_stream_s": ventana_stream_s,
    }


def _resultado_base(
    contexto: dict[str, Any],
    *,
    solicitud_id: str,
    secuencia_id: str,
    origen: dict[str, Any],
    estado: str,
    motivo: str | None,
    ventana_stream_s: float | None,
    glosa: str | None = None,
    confianza: float | None = None,
    probabilidades: dict[str, float] | None = None,
    cobertura: float | None = None,
    cobertura_por_grupo: dict[str, float] | None = None,
) -> dict[str, Any]:
    validado = contexto["validado"]
    modelo = ResultadoProcesamiento(
        solicitud_id=solicitud_id,
        secuencia_id=secuencia_id,
        origen=origen,
        estado=estado,
        glosa=glosa,
        confianza=confianza,
        probabilidades=probabilidades,
        cobertura=cobertura,
        cobertura_por_grupo=dict(cobertura_por_grupo or {}),
        motivo=motivo,
        version_modelo=validado.paquete.version_modelo,
        hash_paquete=validado.paquete.hash_paquete or "",
        configuracion_procesamiento=_config_resultado(
            contexto, ventana_stream_s=ventana_stream_s
        ),
    )
    return modelo.model_dump()


def _directorio_trabajo(
    contexto: dict[str, Any],
    config_proc: Any,
    *,
    base_dir: Path,
    solicitud_id: str,
) -> Path:
    salida_cfg = config_proc.salida.directorio
    ruta = validar_ruta_salida(
        salida_cfg,
        base_dir=base_dir,
        descripcion="salida.directorio",
    )
    trabajo = ruta / "_trabajo" / solicitud_id
    trabajo.mkdir(parents=True, exist_ok=True)
    return trabajo


def _preparar_entrada_video(
    video: Path,
    *,
    directorio_entrada: Path,
    sample_id: str,
    inicio: float | None,
    fin: float | None,
) -> Path:
    from ..clasificacion.video_externo import escribir_manifiesto, recortar_video

    if not video.is_file():
        raise ErrorProcesamiento(f"No existe el video de entrada: {video}")
    # Comprobación temprana de legibilidad para reportar archivos corruptos antes
    # de intentar preparar keypoints.
    import cv2

    captura = cv2.VideoCapture(str(video))
    try:
        if not captura.isOpened():
            raise ErrorProcesamiento(f"Video ilegible o corrupto: {video}")
        ok, _ = captura.read()
        if not ok:
            raise ErrorProcesamiento(f"Video ilegible o corrupto: {video}")
    finally:
        captura.release()
    video_a_procesar = video
    if inicio is not None or fin is not None:
        video_a_procesar = recortar_video(
            video, directorio_entrada / "segmento.mp4", inicio, fin
        )
    escribir_manifiesto(
        directorio_entrada,
        sample_id,
        video_a_procesar.resolve(),
        "procesamiento",
    )
    return video_a_procesar


def _clasificar_secuencia_paquete(
    contexto: dict[str, Any],
    secuencia: Any,
    *,
    solicitud_id: str,
    secuencia_id: str,
    origen: dict[str, Any],
    ventana_stream_s: float | None,
    creador_clasificador: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    from ..clasificacion.inferencia import ClasificadorLocal

    try:
        if creador_clasificador is None:
            clasificador = ClasificadorLocal(
                contexto["validado"].ruta_paquete,
                config=contexto["clasificacion_config"],
            )
        else:
            clasificador = creador_clasificador(
                contexto["validado"].ruta_paquete,
                contexto["clasificacion_config"],
            )
        if hasattr(clasificador, "clasificar_detallado"):
            resultado, probabilidades = clasificador.clasificar_detallado(secuencia)
        else:
            resultado, probabilidades = clasificador.clasificar(secuencia), None
    except Exception as error:  # noqa: BLE001 - se devuelve invalido trazable
        return _resultado_base(
            contexto,
            solicitud_id=solicitud_id,
            secuencia_id=secuencia_id,
            origen=origen,
            estado="invalido",
            motivo=f"error_inferencia: {error}",
            ventana_stream_s=ventana_stream_s,
        )
    datos = resultado.model_dump() if hasattr(resultado, "model_dump") else dict(resultado)
    estado = datos.get("estado", "invalido")
    motiv = datos.get("motivo")
    if estado != "reconocido" and not motiv:
        motiv = f"estado_{estado}"
    return _resultado_base(
        contexto,
        solicitud_id=solicitud_id,
        secuencia_id=secuencia_id,
        origen=origen,
        estado=estado,
        motivo=motiv,
        ventana_stream_s=ventana_stream_s,
        glosa=datos.get("glosa") if estado == "reconocido" else None,
        confianza=datos.get("confianza"),
        probabilidades=probabilidades,
        cobertura=datos.get("cobertura"),
        cobertura_por_grupo=datos.get("cobertura_por_grupo") or {},
    )


def _procesar_video_en_directorio(
    contexto: dict[str, Any],
    video: Path,
    *,
    solicitud_id: str,
    secuencia_id: str,
    origen: dict[str, Any],
    ventana_stream_s: float | None,
    directorio_trabajo: Path,
    inicio: float | None = None,
    fin: float | None = None,
    constructor_dataset: Callable[..., Any] | None = None,
    creador_clasificador: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    from ..clasificacion.importacion import cargar_secuencia_suelta

    entrada = directorio_trabajo / "entrada"
    procesado = directorio_trabajo / "procesado"
    for d in (entrada, procesado):
        if d.exists():
            shutil.rmtree(d)
    entrada.mkdir(parents=True, exist_ok=True)
    sample_id = "vb_900001"
    try:
        _preparar_entrada_video(
            video,
            directorio_entrada=entrada,
            sample_id=sample_id,
            inicio=inicio,
            fin=fin,
        )
    except ErrorProcesamiento:
        raise
    except (ErrorClasificacion, FileNotFoundError, ValueError) as error:
        raise ErrorProcesamiento(
            f"Video de entrada ilegible o recorte inválido: {error}"
        ) from error

    if constructor_dataset is None:
        from ..dataset.builder import DatasetBuilder as constructor_dataset

    estrategia = contexto["estrategia_muestreo"]
    dataset_config = contexto["dataset_config"]

    def _build() -> Any:
        builder = constructor_dataset(dataset_config)
        return builder.build(
            dataset_root=entrada,
            output_root=procesado,
            subsets=["lexical_level"],
            sample_ids=[sample_id],
            strategies=[estrategia],
            force=True,
            ignore_audio=True,
        )

    from .comun import MAX_REINTENTOS_MEDIAPIPE, ErrorFalloPersistente, reintentar

    try:
        resultado_build = reintentar(
            _build,
            max_intentos=MAX_REINTENTOS_MEDIAPIPE,
            descripcion="preparación visual y detección MediaPipe",
            es_transitorio=lambda e: not isinstance(e, (FileNotFoundError, ValueError)),
        )
    except ErrorFalloPersistente as error:
        texto = str(error).lower()
        motivo = (
            f"sin_frames_suficientes: {error}"
            if "10" in texto or "frames" in texto or "insuficiente" in texto
            else f"fallo_preparacion: {error}"
        )
        return _resultado_base(
            contexto,
            solicitud_id=solicitud_id,
            secuencia_id=secuencia_id,
            origen=origen,
            estado="indeterminado",
            motivo=motivo,
            ventana_stream_s=ventana_stream_s,
        )
    except Exception as error:  # noqa: BLE001
        texto = str(error).lower()
        if any(k in texto for k in ("insuficiente", "menos de 10", "frames insuficientes")):
            return _resultado_base(
                contexto,
                solicitud_id=solicitud_id,
                secuencia_id=secuencia_id,
                origen=origen,
                estado="indeterminado",
                motivo=f"sin_frames_suficientes: {error}",
                ventana_stream_s=ventana_stream_s,
            )
        raise ErrorProcesamiento(f"Video ilegible o corrupto: {error}") from error

    entradas = list(getattr(resultado_build, "entries", []) or [])
    entrada_ds = next(
        (
            item
            for item in entradas
            if getattr(item, "sample_id", None) == sample_id
            and getattr(item, "variant", None) == estrategia
        ),
        None,
    )
    if entrada_ds is None:
        return _resultado_base(
            contexto,
            solicitud_id=solicitud_id,
            secuencia_id=secuencia_id,
            origen=origen,
            estado="indeterminado",
            motivo="sin_frames_suficientes: no se generó una secuencia muestreada",
            ventana_stream_s=ventana_stream_s,
        )
    if getattr(entrada_ds, "status", None) == "failed" or not getattr(
        entrada_ds, "keypoints_path", None
    ):
        motivo_entrada = getattr(entrada_ds, "error", None) or (
            f"estado={getattr(entrada_ds, 'status', 'desconocido')}"
        )
        return _resultado_base(
            contexto,
            solicitud_id=solicitud_id,
            secuencia_id=secuencia_id,
            origen=origen,
            estado="indeterminado",
            motivo=f"sin_frames_suficientes: {motivo_entrada}",
            ventana_stream_s=ventana_stream_s,
        )
    ruta_keypoints = (procesado / str(entrada_ds.keypoints_path)).resolve()
    if not ruta_keypoints.is_file():
        return _resultado_base(
            contexto,
            solicitud_id=solicitud_id,
            secuencia_id=secuencia_id,
            origen=origen,
            estado="indeterminado",
            motivo="sin_frames_suficientes: keypoints no generados",
            ventana_stream_s=ventana_stream_s,
        )
    try:
        secuencia = cargar_secuencia_suelta(
            ruta_keypoints, procesado, contexto["clasificacion_config"]
        )
        secuencia.secuencia_id = secuencia_id
    except Exception as error:  # noqa: BLE001
        return _resultado_base(
            contexto,
            solicitud_id=solicitud_id,
            secuencia_id=secuencia_id,
            origen=origen,
            estado="invalido",
            motivo=f"entrada_invalida: {error}",
            ventana_stream_s=ventana_stream_s,
        )
    return _clasificar_secuencia_paquete(
        contexto,
        secuencia,
        solicitud_id=solicitud_id,
        secuencia_id=secuencia_id,
        origen=origen,
        ventana_stream_s=ventana_stream_s,
        creador_clasificador=creador_clasificador,
    )


def procesar_video(
    ruta_paquete: str | Path,
    video: str | Path,
    *,
    config: str | Path | None = None,
    base_dir: str | Path | None = None,
    inicio: float | None = None,
    fin: float | None = None,
    constructor_dataset: Callable[..., Any] | None = None,
    creador_clasificador: Callable[..., Any] | None = None,
    solicitud_id: str | None = None,
) -> dict[str, Any]:
    """Procesa una única seña en video grabado y devuelve el resultado JSON."""

    if inicio is not None and fin is not None:
        if not (math.isfinite(float(inicio)) and math.isfinite(float(fin))) or float(
            fin
        ) <= float(inicio):
            raise ErrorProcesamiento(
                "--fin debe ser mayor que --inicio y ambos deben ser finitos"
            )
    base = Path(base_dir).expanduser().resolve() if base_dir is not None else Path.cwd().resolve()
    ruta_cfg = Path(config) if config is not None else Path(
        Path(__file__).resolve().parents[3] / "config" / "flujo_procesamiento.json"
    )
    if not ruta_cfg.is_absolute():
        ruta_cfg = (base / ruta_cfg).resolve()
    config_proc = cargar_config_flujo_procesamiento(ruta_cfg)
    contexto = validar_paquete_procesamiento(ruta_paquete)
    ruta_video = Path(video).expanduser()
    if not ruta_video.is_absolute():
        ruta_video = (base / ruta_video).resolve()
    else:
        ruta_video = ruta_video.resolve()
    if not ruta_video.is_file():
        raise ErrorProcesamiento(f"No existe el video de entrada: {ruta_video}")
    solicitud = solicitud_id or nuevo_solicitud_id("proc")
    trabajo = _directorio_trabajo(contexto, config_proc, base_dir=base, solicitud_id=solicitud)
    origen = {
        "tipo": "video",
        "fuente": str(ruta_video),
        "inicio_s": float(inicio) if inicio is not None else None,
        "fin_s": float(fin) if fin is not None else None,
    }
    try:
        resultado = _procesar_video_en_directorio(
            contexto,
            ruta_video,
            solicitud_id=solicitud,
            secuencia_id=f"video:{ruta_video.stem}",
            origen=origen,
            ventana_stream_s=None,
            directorio_trabajo=trabajo,
            inicio=inicio,
            fin=fin,
            constructor_dataset=constructor_dataset,
            creador_clasificador=creador_clasificador,
        )
    finally:
        shutil.rmtree(trabajo, ignore_errors=True)
    return resultado


def _abrir_stream(fuente: str | int) -> Any:
    import cv2

    captura = (
        cv2.VideoCapture(int(fuente))
        if isinstance(fuente, int) or str(fuente).isdigit()
        else cv2.VideoCapture(str(fuente))
    )
    if not captura.isOpened():
        raise ErrorProcesamiento(f"No se pudo abrir el stream: {fuente}")
    return captura


def _escribir_ventana(ruta: Path, cuadros: list[Any], fps: float) -> None:
    import cv2

    ruta.parent.mkdir(parents=True, exist_ok=True)
    alto, ancho = cuadros[0].shape[:2]
    escritor = cv2.VideoWriter(
        str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto)
    )
    if not escritor.isOpened():
        raise ErrorProcesamiento(f"No se pudo escribir la ventana temporal: {ruta}")
    try:
        for cuadro in cuadros:
            if cuadro.shape[0] != alto or cuadro.shape[1] != ancho:
                cuadro = cv2.resize(cuadro, (ancho, alto))
            escritor.write(cuadro)
    finally:
        escritor.release()


def procesar_stream(
    ruta_paquete: str | Path,
    fuente: str | int,
    *,
    config: str | Path | None = None,
    base_dir: str | Path | None = None,
    max_ventanas: int | None = None,
    constructor_dataset: Callable[..., Any] | None = None,
    creador_clasificador: Callable[..., Any] | None = None,
    solicitud_id: str | None = None,
) -> list[dict[str, Any]]:
    """Lee un stream y devuelve una lista de ventanas (diccionarios JSON)."""

    import cv2

    base = Path(base_dir).expanduser().resolve() if base_dir is not None else Path.cwd().resolve()
    ruta_cfg = Path(config) if config is not None else Path(
        Path(__file__).resolve().parents[3] / "config" / "flujo_procesamiento.json"
    )
    if not ruta_cfg.is_absolute():
        ruta_cfg = (base / ruta_cfg).resolve()
    config_proc = cargar_config_flujo_procesamiento(ruta_cfg)
    contexto = validar_paquete_procesamiento(ruta_paquete)
    solicitud = solicitud_id or nuevo_solicitud_id("stream")
    ventana_s = float(config_proc.stream.ventana_s)
    maximo = None if max_ventanas is None else max(0, int(max_ventanas))
    if maximo == 0:
        return []
    captura = _abrir_stream(fuente)
    try:
        trabajo = _directorio_trabajo(
            contexto, config_proc, base_dir=base, solicitud_id=solicitud
        )
    except BaseException:
        captura.release()
        raise
    try:
        fps = float(captura.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        cuadros_por_ventana = max(1, int(round(fps * ventana_s)))
        ventanas: list[dict[str, Any]] = []
        indice_ventana = 0
        buffer: list[Any] = []

        def _emitir(
            cuadros: list[Any],
            completa: bool,
            inicio_s: float,
            fin_s: float,
        ) -> None:
            nonlocal indice_ventana
            ruta_temp = trabajo / f"ventana_{indice_ventana:05d}.mp4"
            if cuadros:
                _escribir_ventana(ruta_temp, cuadros, fps)
                origen = {
                    "tipo": "stream",
                    "fuente": str(fuente),
                    "inicio_s": float(inicio_s),
                    "fin_s": float(fin_s),
                }
                secuencia_id = f"stream:{indice_ventana}"
                if completa:
                    resultado = _procesar_video_en_directorio(
                        contexto,
                        ruta_temp,
                        solicitud_id=solicitud,
                        secuencia_id=secuencia_id,
                        origen=origen,
                        ventana_stream_s=ventana_s,
                        directorio_trabajo=trabajo / f"trabajo_{indice_ventana:05d}",
                        constructor_dataset=constructor_dataset,
                        creador_clasificador=creador_clasificador,
                    )
                else:
                    resultado = _resultado_base(
                        contexto,
                        solicitud_id=solicitud,
                        secuencia_id=secuencia_id,
                        origen=origen,
                        estado="indeterminado",
                        motivo=f"ventana_incompleta: se recibieron {len(cuadros)} de "
                        f"{cuadros_por_ventana} cuadros",
                        ventana_stream_s=ventana_s,
                    )
            else:
                origen = {
                    "tipo": "stream",
                    "fuente": str(fuente),
                    "inicio_s": float(inicio_s),
                    "fin_s": float(fin_s),
                }
                resultado = _resultado_base(
                    contexto,
                    solicitud_id=solicitud,
                    secuencia_id=f"stream:{indice_ventana}",
                    origen=origen,
                    estado="indeterminado",
                    motivo="ventana_sin_cuadros: stream interrumpido",
                    ventana_stream_s=ventana_s,
                )
            ventana = VentanaStream(
                solicitud_id=solicitud,
                indice_ventana=indice_ventana,
                inicio_s=float(inicio_s),
                fin_s=float(fin_s),
                cuadros_recibidos=len(cuadros),
                completa=bool(completa),
                resultado=resultado,
            )
            ventanas.append(ventana.model_dump())
            indice_ventana += 1
            try:
                ruta_temp.unlink(missing_ok=True)
            except OSError:
                pass

        while maximo is None or len(ventanas) < maximo:
            ok, cuadro = captura.read()
            if not ok:
                break
            buffer.append(cuadro)
            if len(buffer) >= cuadros_por_ventana and (maximo is None or len(ventanas) < maximo):
                inicio_s = indice_ventana * ventana_s
                _emitir(buffer, True, inicio_s, inicio_s + ventana_s)
                buffer = []
        if buffer and (maximo is None or len(ventanas) < maximo):
            inicio_s = indice_ventana * ventana_s
            _emitir(
                buffer,
                False,
                inicio_s,
                inicio_s + (len(buffer) / fps),
            )
        return ventanas
    finally:
        captura.release()
        shutil.rmtree(trabajo, ignore_errors=True)
