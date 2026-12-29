"""Etapa 3: entrenamiento y exportación a partir de ``dataset_augmented``."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
import platform as _platform
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .comun import ErrorEtapa, version_paquete
from .configuracion import ConfiguracionEtapas
from .ejecucion import transaccion_etapa
from .manifests import validar_manifest_etapa_anterior

_GRUPOS_COBERTURA = ("pose", "face", "manos", "hombros")
_DISTRIBUCIONES_RELEVANTES = (
    "tensorflow",
    "tensorflow-cuda13",
    "keras",
    "numpy",
    "nvidia-cuda-runtime-cu13",
)


def _distribuciones_instaladas() -> dict[str, str]:
    resultado: dict[str, str] = {}
    for nombre in _DISTRIBUCIONES_RELEVANTES:
        version = version_paquete(nombre)
        if version is not None:
            resultado[nombre] = version
    return resultado


def _detectar_gpu() -> bool:
    try:
        import tensorflow as tf  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001 - sin TensorFlow no hay GPU visible
        return False
    try:
        return len(tf.config.list_physical_devices("GPU")) > 0
    except Exception:  # noqa: BLE001
        return False


def validar_entorno_entrenamiento(
    perfil: str,
    *,
    plataforma: str | None = None,
    distribuciones: dict[str, str] | None = None,
    versiones: dict[str, str] | None = None,
    gpu_disponible: bool | Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Valida el perfil ``cpu``/``gpu`` y devuelve perfil efectivo y versiones.

    Rechaza la convivencia de ambos extras, la falta de dependencias y el perfil
    GPU fuera de Linux o sin al menos un dispositivo GPU visible, sin efectuar
    nunca un fallback silencioso de ``gpu`` a ``cpu``.
    """

    if perfil not in ("cpu", "gpu"):
        raise ErrorEtapa(
            f"Perfil de entrenamiento inválido: {perfil!r}; usa 'cpu' o 'gpu'",
            codigo="perfil_incompatible",
        )
    plataforma_actual = (plataforma or sys.platform or "").lower()
    dists = (
        {str(k): str(v) for k, v in distribuciones.items() if v is not None}
        if distribuciones is not None
        else _distribuciones_instaladas()
    )
    overrides = {str(k): str(v) for k, v in (versiones or {}).items()}

    if "tensorflow" in dists and "tensorflow-cuda13" in dists:
        raise ErrorEtapa(
            "Se detectaron instalados simultáneamente los perfiles "
            "'entrenamiento-cpu' (tensorflow) y 'entrenamiento-gpu' "
            "(tensorflow-cuda13); crea un entorno aislado con exactamente uno",
            codigo="perfiles_combinados",
        )

    def _version(nombre: str, alternativa: str = "no_disponible") -> str:
        if nombre in overrides:
            return overrides[nombre]
        if nombre in dists:
            return dists[nombre]
        valor = version_paquete(nombre)
        return valor if valor is not None else alternativa

    dependencias: dict[str, str] = {
        "python": _platform.python_version(),
        "numpy": _version("numpy"),
        "keras": _version("keras"),
    }

    if perfil == "cpu":
        if "tensorflow" not in dists and "tensorflow" not in overrides:
            raise ErrorEtapa(
                "Falta TensorFlow del perfil 'entrenamiento-cpu'; instala el extra "
                "con pip install -e \".[entrenamiento-cpu]\" y su lock con --require-hashes",
                codigo="dependencia_ausente",
            )
        dependencias["tensorflow"] = _version("tensorflow")
        perfil_efectivo = "cpu"
    else:
        if not plataforma_actual.startswith("linux"):
            raise ErrorEtapa(
                "El perfil 'gpu' solo está soportado en Linux con CUDA 13; "
                f"plataforma detectada: {plataforma_actual or 'desconocida'}. "
                "Usa el perfil 'cpu' en Windows u otra plataforma (no hay fallback automático)",
                codigo="perfil_incompatible",
            )
        if "tensorflow-cuda13" not in dists and "tensorflow-cuda13" not in overrides:
            raise ErrorEtapa(
                "Falta la distribución 'tensorflow-cuda13[and-cuda]' del perfil "
                "'entrenamiento-gpu'; instálala con requirements/entrenamiento-gpu.lock "
                "en Linux con CUDA 13",
                codigo="dependencia_ausente",
            )
        if gpu_disponible is None:
            hay_gpu = _detectar_gpu()
        elif callable(gpu_disponible):
            hay_gpu = bool(gpu_disponible())
        else:
            hay_gpu = bool(gpu_disponible)
        if not hay_gpu:
            raise ErrorEtapa(
                "El perfil 'gpu' está configurado pero no hay ningún dispositivo GPU "
                "visible para TensorFlow; verifica los drivers CUDA 13 o usa el perfil 'cpu'",
                codigo="gpu_no_disponible",
            )
        dependencias["tensorflow-cuda13"] = _version("tensorflow-cuda13")
        cuda = overrides.get("cuda")
        if cuda is None:
            cuda = (
                dists.get("nvidia-cuda-runtime-cu13")
                or version_paquete("nvidia-cuda-runtime-cu13")
                or os.environ.get("CUDA_VERSION")
                or "no_disponible"
            )
        dependencias["cuda"] = str(cuda)
        perfil_efectivo = "gpu"

    return {
        "perfil": perfil,
        "perfil_efectivo": perfil_efectivo,
        "dependencias": dependencias,
    }


def _resolver_archivo_config(valor: str | Path, base_dir: Path) -> Path:
    ruta = Path(valor)
    if not ruta.is_absolute():
        ruta = base_dir / ruta
    return ruta.resolve()


def _leer_json(ruta: Path, *, codigo: str, descripcion: str) -> Any:
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ErrorEtapa(
            f"{descripcion} inválido ({ruta}): {error}", codigo=codigo
        ) from error


def _preparar_config_clasificacion(
    config: ConfiguracionEtapas, ruta_clasif: Path
) -> dict[str, Any]:
    if not ruta_clasif.is_file():
        raise ErrorEtapa(
            f"No existe la configuración de clasificación: {ruta_clasif}",
            codigo="configuracion_invalida",
        )
    try:
        from ..clasificacion.datos import cargar_configuracion
    except ImportError as error:  # pragma: no cover
        raise ErrorEtapa(
            f"Falta una dependencia base del clasificador: {error}",
            codigo="dependencia_ausente",
        ) from error
    try:
        base = cargar_configuracion(ruta_clasif)
    except Exception as error:  # noqa: BLE001
        raise ErrorEtapa(
            f"Configuración de clasificación inválida ({ruta_clasif}): {error}",
            codigo="configuracion_invalida",
        ) from error
    opciones = config.entrenamiento
    efectiva = copy.deepcopy(base)
    efectiva["semilla"] = int(opciones.semilla)
    red = dict(efectiva.get("entrenamiento", {}) or {})
    red.update(
        {
            "epocas": int(opciones.epocas),
            "lote": int(opciones.lote),
            "tasa_aprendizaje": float(opciones.tasa_aprendizaje),
        }
    )
    efectiva["entrenamiento"] = red
    return efectiva


def _resolver_workers_carga(workers: int | None, total: int) -> int:
    if total <= 1:
        return 1
    if workers is None:
        cpus = os.cpu_count() or 1
        return max(1, min(cpus, 8, total))
    return max(1, min(workers, total))


def _descubrir_variantes(
    entrada: Path,
    split: str,
    *,
    datos_clasif: dict[str, Any],
    workers: int | None = None,
) -> list[dict[str, Any]]:
    """Carga las secuencias de un split desde la estructura de ``dataset_augmented``."""

    directorio_split = entrada / split
    if not directorio_split.is_dir():
        raise ErrorEtapa(
            f"dataset_augmented no contiene el split obligatorio {split!r}",
            codigo="entrada_incompleta",
        )
    try:
        from ..clasificacion.importacion import cargar_secuencia_desde_indice
    except ImportError as error:  # pragma: no cover
        raise ErrorEtapa(
            f"Falta una dependencia base del clasificador: {error}",
            codigo="dependencia_ausente",
        ) from error

    def _cargar_variante(ruta_keypoints: Path) -> dict[str, Any]:
        dir_variante = ruta_keypoints.parent
        try:
            relativa = ruta_keypoints.relative_to(entrada)
        except ValueError as error:  # pragma: no cover
            raise ErrorEtapa(
                f"Ruta de keypoints fuera de dataset_augmented: {ruta_keypoints}",
                codigo="entrada_incompleta",
            ) from error
        partes = relativa.parts
        # split/subset/class_slug/sample_id/variant/keypoints.json
        if len(partes) < 6:
            raise ErrorEtapa(
                "Estructura inesperada en dataset_augmented: " + "/".join(partes),
                codigo="entrada_incompleta",
            )
        subset = partes[-5]
        sample_id = partes[-3]
        variante = partes[-2]
        ruta_metadata = dir_variante / "metadata.json"
        if not ruta_metadata.is_file():
            raise ErrorEtapa(
                f"Falta metadata.json para la muestra {sample_id!r} ({dir_variante})",
                codigo="metadata_invalida",
            )
        metadata = _leer_json(
            ruta_metadata, codigo="metadata_invalida", descripcion="metadata.json"
        )
        if not isinstance(metadata, dict):
            raise ErrorEtapa(
                f"metadata.json no es un objeto para {sample_id!r}",
                codigo="metadata_invalida",
            )
        etiqueta = metadata.get("class_label") or metadata.get("label_clean")
        if not isinstance(etiqueta, str) or not etiqueta.strip():
            raise ErrorEtapa(
                f"metadata.json sin class_label para {sample_id!r}",
                codigo="metadata_invalida",
            )
        fila = {
            "sample_id": sample_id,
            "subset": subset,
            "class_label": etiqueta,
            "variant": variante,
            "keypoints_path": relativa.as_posix(),
            "metadata_path": ruta_metadata.relative_to(entrada).as_posix(),
        }
        try:
            secuencia = cargar_secuencia_desde_indice(fila, entrada, config=datos_clasif)
        except Exception as error:  # noqa: BLE001 - contrato de muestra
            raise ErrorEtapa(
                f"Keypoints o metadatos inválidos para {split}/{subset}/{sample_id}/{variante}: "
                f"{error}",
                codigo="keypoints_invalidos",
            ) from error
        video = metadata.get("video") if isinstance(metadata.get("video"), dict) else {}
        return {
            "sample_id": sample_id,
            "subset": subset,
            "variant": variante,
            "class_label": etiqueta,
            "secuencia": secuencia,
            "video_path": video.get("path"),
            "video_sha256": video.get("sha256"),
            "origin_id": metadata.get("origin_id"),
        }

    rutas = sorted(directorio_split.rglob("keypoints.json"))
    workers_efectivos = _resolver_workers_carga(workers, len(rutas))
    if workers_efectivos == 1:
        return [_cargar_variante(ruta) for ruta in rutas]
    with ThreadPoolExecutor(max_workers=workers_efectivos) as executor:
        return list(executor.map(_cargar_variante, rutas))


def _construir_conjuntos(
    registros_entrenamiento: list[dict[str, Any]],
    registros_validacion: list[dict[str, Any]],
    registros_prueba: list[dict[str, Any]],
    *,
    vocabulario: list[str],
    datos_clasif: dict[str, Any],
    modo: str,
    workers: int | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    from ..clasificacion.datos import dimension_entrada_estandar
    from ..clasificacion.preparacion import preparar_secuencia

    if modo == "regiones":
        from ..clasificacion.regiones import recortar_regiones
    else:
        recortar_regiones = None  # type: ignore[assignment]

    indice_clase = {clase: i for i, clase in enumerate(vocabulario)}

    def _preparar_item(
        nombre_split: str, registro: dict[str, Any]
    ) -> tuple[str, dict[str, Any] | None, str | None]:
        etiqueta = registro["class_label"]
        secuencia = registro["secuencia"]
        try:
            preparada = preparar_secuencia(
                secuencia,
                config=datos_clasif,
                orden_puntos=(
                    datos_clasif.get("orden_puntos") if modo == "puntos" else None
                ),
            )
            item: dict[str, Any] = {
                "puntos": preparada.tensor,
                "y": indice_clase[etiqueta],
                "cobertura": float(preparada.cobertura),
                "grupos": dict(preparada.cobertura_por_grupo),
            }
            if modo == "regiones" and recortar_regiones is not None:
                regiones, mascara = recortar_regiones(secuencia, config=datos_clasif)
                item["regiones"] = regiones
                item["mascara"] = mascara
            return nombre_split, item, None
        except Exception as error:  # noqa: BLE001
            return (
                nombre_split,
                None,
                f"{nombre_split}/{registro['subset']}/{registro['sample_id']}/"
                f"{registro['variant']}: {error}",
            )

    def _vacio() -> dict[str, list[Any]]:
        cubo: dict[str, list[Any]] = {
            "puntos": [],
            "y": [],
            "coberturas": [],
            "grupos": [],
            "regiones": [],
            "mascaras": [],
        }
        return cubo

    acumulados = {
        "entrenamiento": _vacio(),
        "validacion": _vacio(),
    }
    advertencias: list[str] = []
    tareas: list[tuple[str, dict[str, Any]]] = [
        (nombre, registro)
        for nombre, registros in (
            ("entrenamiento", registros_entrenamiento),
            ("validacion", registros_validacion),
        )
        for registro in registros
        if registro["class_label"] in indice_clase
    ]
    workers_efectivos = _resolver_workers_carga(workers, len(tareas))
    if workers_efectivos == 1:
        resultados = [_preparar_item(nombre, registro) for nombre, registro in tareas]
    else:
        with ThreadPoolExecutor(max_workers=workers_efectivos) as executor:
            resultados = list(
                executor.map(lambda par: _preparar_item(par[0], par[1]), tareas)
            )

    for nombre, item, advertencia in resultados:
        if advertencia is not None:
            advertencias.append(advertencia)
            continue
        assert item is not None
        cubo = acumulados[nombre]
        cubo["puntos"].append(item["puntos"])
        cubo["y"].append(item["y"])
        cubo["coberturas"].append(item["cobertura"])
        cubo["grupos"].append(item["grupos"])
        if modo == "regiones":
            cubo["regiones"].append(item["regiones"])
            cubo["mascaras"].append(item["mascara"])

    pasos = int(datos_clasif.get("pasos_temporales", 10))
    dim_entrada = dimension_entrada_estandar(datos_clasif)
    conjuntos: dict[str, dict[str, Any]] = {}
    for nombre, cubo in acumulados.items():
        if not cubo["puntos"]:
            conjuntos[nombre] = {
                "puntos": np.empty((0, pasos, dim_entrada), dtype=np.float32),
                "y": np.empty((0,), dtype=np.int64),
                "coberturas": np.empty((0,), dtype=np.float32),
                "coberturas_grupos": {
                    g: np.empty((0,), dtype=np.float32) for g in _GRUPOS_COBERTURA
                },
            }
            continue
        conjunto: dict[str, Any] = {
            "puntos": np.stack(cubo["puntos"]).astype(np.float32),
            "y": np.asarray(cubo["y"], dtype=np.int64),
            "coberturas": np.asarray(cubo["coberturas"], dtype=np.float32),
            "coberturas_grupos": {
                g: np.asarray(
                    [fila.get(g, 0.0) for fila in cubo["grupos"]],
                    dtype=np.float32,
                )
                for g in _GRUPOS_COBERTURA
            },
        }
        if modo == "regiones":
            conjunto["regiones"] = np.stack(cubo["regiones"]).astype(np.float32)
            conjunto["mascara_regiones"] = np.stack(cubo["mascaras"]).astype(np.float32)
        conjuntos[nombre] = conjunto

    casos_prueba: list[dict[str, Any]] = []
    for registro in registros_prueba:
        if registro["class_label"] not in indice_clase:
            continue
        casos_prueba.append(
            {
                "sample_id": registro["sample_id"],
                "subset": registro["subset"],
                "variant": registro["variant"],
                "video_path": registro["video_path"],
                "video_sha256": registro["video_sha256"],
                "origen_id": registro["origin_id"],
                "glosa_referencia": registro["class_label"],
                "secuencia": registro["secuencia"],
            }
        )
    return conjuntos, casos_prueba


def _verificar_dependencias_informe(graficos: bool) -> None:
    if not graficos:
        return
    faltantes = [
        modulo
        for modulo in ("matplotlib", "sklearn")
        if importlib.util.find_spec(modulo) is None
    ]
    if faltantes:
        raise ErrorEtapa(
            "entrenamiento.graficos=true requiere "
            + " y ".join(faltantes)
            + "; instala el extra de entrenamiento ('entrenamiento-cpu' o "
            "'entrenamiento-gpu') o establece entrenamiento.graficos=false",
            codigo="dependencia_ausente",
        )


def ejecutar_entrenamiento(
    config: ConfiguracionEtapas,
    *,
    base_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    entrenador: Callable[..., Any] | None = None,
    exportador: Callable[..., dict[str, Any]] | None = None,
    evaluador: Callable[..., dict[str, Any]] | None = None,
    entorno: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Entrena y exporta el clasificador consumiendo ``dataset_augmented``."""

    opciones = config.entrenamiento
    with transaccion_etapa(
        "entrenamiento",
        config,
        base_dir=base_dir,
        config_path=config_path,
    ) as ctx:
        resultado_entorno = validar_entorno_entrenamiento(
            opciones.perfil, **dict(entorno or {})
        )
        ctx.manifest["dependencies"] = dict(resultado_entorno["dependencias"])
        _verificar_dependencias_informe(bool(opciones.graficos))

        entrada = ctx.rutas.entrenamiento_entrada
        manifest_previo = validar_manifest_etapa_anterior(
            entrada, "aumentacion", base_dir=ctx.base_manifest
        )
        ruta_particiones = entrada / "particiones.json"
        if not ruta_particiones.is_file():
            raise ErrorEtapa(
                f"dataset_augmented no contiene particiones.json: {ruta_particiones}",
                codigo="entrada_incompleta",
            )
        particiones_previas = _leer_json(
            ruta_particiones,
            codigo="particiones_invalidas",
            descripcion="particiones.json",
        )
        if not isinstance(particiones_previas, dict):
            raise ErrorEtapa(
                "particiones.json debe contener un objeto JSON",
                codigo="particiones_invalidas",
            )

        ruta_clasif = _resolver_archivo_config(
            opciones.config_clasificacion, ctx.base_dir
        )
        datos_clasif = _preparar_config_clasificacion(config, ruta_clasif)

        registros_por_split = {
            split: _descubrir_variantes(
                entrada, split, datos_clasif=datos_clasif, workers=opciones.workers
            )
            for split in ("entrenamiento", "validacion", "prueba")
        }
        registros_entrenamiento = registros_por_split["entrenamiento"]
        registros_validacion = registros_por_split["validacion"]
        registros_prueba = registros_por_split["prueba"]
        vocabulario = sorted(
            {registro["class_label"] for registro in registros_entrenamiento}
        )
        if len(vocabulario) < 2 or not registros_entrenamiento:
            raise ErrorEtapa(
                "Se requieren al menos dos clases con ejemplos en el split de "
                f"entrenamiento; encontradas: {vocabulario}",
                codigo="clases_insuficientes",
            )
        if not registros_prueba:
            raise ErrorEtapa(
                "El split de prueba no contiene ejemplos para evaluar el modelo",
                codigo="clases_insuficientes",
            )
        clases_validacion = {
            registro["class_label"] for registro in registros_validacion
        }
        clases_sin_validacion = sorted(set(vocabulario) - clases_validacion)
        validacion_vacia = len(registros_validacion) == 0

        conjuntos, casos_prueba = _construir_conjuntos(
            registros_entrenamiento,
            registros_validacion,
            registros_prueba,
            vocabulario=vocabulario,
            datos_clasif=datos_clasif,
            modo=opciones.modo,
            workers=opciones.workers,
        )
        if len(conjuntos["entrenamiento"]["y"]) == 0:
            raise ErrorEtapa(
                "Ninguna muestra de entrenamiento pudo prepararse como tensor válido",
                codigo="clases_insuficientes",
            )

        if entrenador is None:
            try:
                from ..clasificacion.entrenamiento import (
                    entrenar_clasificador as entrenador,
                )
            except ImportError as error:
                raise ErrorEtapa(
                    "Falta TensorFlow/Keras para entrenar; instala el extra "
                    f"'entrenamiento-{opciones.perfil}': {error}",
                    codigo="dependencia_ausente",
                ) from error
        ruta_modelo = ctx.temporal / "modelo"
        ruta_modelo.mkdir(parents=True, exist_ok=True)
        try:
            entrenamiento = entrenador(
                conjuntos,
                vocabulario,
                datos_clasif,
                modelo=None,
                version_modelo=opciones.version_modelo,
                ruta_salida=ruta_modelo,
                permitir_validacion_vacia=validacion_vacia,
            )
        except ErrorEtapa:
            raise
        except MemoryError as error:
            raise ErrorEtapa(
                "Memoria insuficiente durante el entrenamiento; reduce "
                "entrenamiento.lote, el tamaño del dataset o libera memoria del equipo",
                codigo="memoria_insuficiente",
            ) from error
        except Exception as error:  # noqa: BLE001 - fallo controlado del entrenador
            raise ErrorEtapa(
                f"Falló el entrenamiento: {type(error).__name__}: {error}",
                codigo="entrenamiento_fallido",
            ) from error

        modelo = getattr(entrenamiento, "modelo", None)
        umbrales = getattr(entrenamiento, "umbrales", {}) or {}
        multiplicadores = getattr(entrenamiento, "multiplicadores", None)
        historial = dict(getattr(entrenamiento, "historial", {}) or {})
        if modelo is None:
            raise ErrorEtapa(
                "El entrenador no devolvió un modelo exportable",
                codigo="entrenamiento_fallido",
            )

        bloque: dict[str, Any] = {
            "esquema": "flujo_entrenamiento",
            "version_esquema": "1.0",
            "version_configuracion": "1.0",
            "semilla": int(opciones.semilla),
            "muestreo": {
                "estrategia": (
                    manifest_previo.get("configuration", {})
                    .get("aumentacion", {})
                    .get("particiones", {})
                    .get("variante_base", "uniform")
                )
            },
            "aumentacion": (
                manifest_previo.get("configuration", {}).get("aumentacion", {})
            ),
            "entrenamiento": {
                "epocas": int(opciones.epocas),
                "lote": int(opciones.lote),
                "tasa_aprendizaje": float(opciones.tasa_aprendizaje),
                "modo": opciones.modo,
                "version_modelo": opciones.version_modelo,
            },
            "perfil_entrenamiento": {
                "perfil": resultado_entorno["perfil"],
                "perfil_efectivo": resultado_entorno["perfil_efectivo"],
                "dependencias": dict(resultado_entorno["dependencias"]),
            },
            "particiones": {
                "hash_asignaciones": particiones_previas.get("hash_asignaciones"),
                "regla": manifest_previo.get("configuration", {})
                .get("aumentacion", {})
                .get("particiones", {})
                .get("regla"),
                "semilla": manifest_previo.get("configuration", {})
                .get("aumentacion", {})
                .get("particiones", {})
                .get("semilla"),
            },
            "vocabulario": list(vocabulario),
        }
        try:
            from ..flujos.comun import hash_canonico

            bloque["hash_configuracion"] = hash_canonico(
                {
                    clave: valor
                    for clave, valor in bloque.items()
                    if clave not in {"particiones", "vocabulario", "perfil_entrenamiento"}
                }
            )
        except Exception:  # noqa: BLE001 - trazabilidad opcional
            bloque["hash_configuracion"] = None

        if exportador is None:
            try:
                from ..clasificacion.exportacion import (
                    exportar_paquete as exportador,
                )
            except ImportError as error:
                raise ErrorEtapa(
                    "Falta TensorFlow/Keras para exportar el paquete TFLite; instala "
                    f"el extra 'entrenamiento-{opciones.perfil}': {error}",
                    codigo="dependencia_ausente",
                ) from error
        ruta_paquete = ctx.temporal / "paquete"
        ruta_paquete.mkdir(parents=True, exist_ok=True)
        try:
            metadatos_exportados = exportador(
                modelo,
                vocabulario,
                ruta_paquete,
                modo=opciones.modo,
                config=datos_clasif,
                umbrales=umbrales,
                version_modelo=opciones.version_modelo,
                multiplicadores=multiplicadores,
                flujo_entrenamiento=bloque,
                estrategia_muestreo=bloque["muestreo"]["estrategia"],
                version_esquema_flujo="1.0",
            )
        except ErrorEtapa:
            raise
        except MemoryError as error:
            raise ErrorEtapa(
                "Memoria insuficiente durante la exportación del paquete TFLite",
                codigo="memoria_insuficiente",
            ) from error
        except BaseException as error:  # noqa: BLE001 - nunca publicar paquete parcial
            if isinstance(error, KeyboardInterrupt):
                raise
            raise ErrorEtapa(
                f"Falló la exportación del paquete TFLite: {type(error).__name__}: {error}",
                codigo="exportacion_fallida",
            ) from error

        try:
            from ..clasificacion.inferencia import validar_paquete

            validado = validar_paquete(ruta_paquete)
            metadatos = validado.metadatos
        except Exception as error:  # noqa: BLE001
            raise ErrorEtapa(
                "El paquete exportado no cumple el contrato de inferencia: "
                f"{type(error).__name__}: {error}",
                codigo="exportacion_fallida",
            ) from error
        if not isinstance(metadatos, dict) or not metadatos.get("hash_paquete"):
            raise ErrorEtapa(
                "El paquete exportado no registró hash_paquete",
                codigo="exportacion_fallida",
            )
        if not isinstance(metadatos_exportados, dict):
            metadatos_exportados = metadatos
        bloque_paquete = metadatos.get("flujo_entrenamiento")
        if not isinstance(bloque_paquete, dict) or not isinstance(
            bloque_paquete.get("perfil_entrenamiento"), dict
        ):
            raise ErrorEtapa(
                "El paquete exportado no registra el perfil y las versiones de entrenamiento",
                codigo="exportacion_fallida",
            )

        if evaluador is None:
            try:
                from ..clasificacion.evaluacion import evaluar_paquete as evaluador
            except ImportError as error:
                raise ErrorEtapa(
                    f"Falta una dependencia de evaluación del clasificador: {error}",
                    codigo="dependencia_ausente",
                ) from error
        try:
            informe = evaluador(
                ruta_paquete,
                casos_prueba,
                semilla=int(opciones.semilla),
                particiones=particiones_previas,
                revision_humana=None,
                exclusiones=list(particiones_previas.get("clases_excluidas", []) or []),
                condiciones_ejecucion={
                    "flujo": "entrenamiento",
                    "perfil": resultado_entorno["perfil_efectivo"],
                },
                config=datos_clasif,
            )
        except ErrorEtapa:
            raise
        except Exception as error:  # noqa: BLE001
            raise ErrorEtapa(
                f"Falló la evaluación de prueba: {type(error).__name__}: {error}",
                codigo="evaluacion_fallida",
            ) from error
        if not isinstance(informe, dict):
            informe = {}

        bloqueos = [str(item) for item in (informe.get("bloqueos") or [])]
        resultado = "bloqueada" if bloqueos else "exitosa"
        motivo = "bloqueos_operativos: " + "; ".join(bloqueos) if bloqueos else None

        y_true = [
            str(caso.get("glosa_referencia"))
            for caso in informe.get("resultados_trazables", []) or []
            if isinstance(caso, dict)
        ]
        probabilidades: list[dict[str, float]] | None = None
        probs = [
            item.get("probabilidades")
            for item in informe.get("resultados_trazables", []) or []
            if isinstance(item, dict) and item.get("probabilidades")
        ]
        if probs:
            probabilidades = probs

        from ..flujos.informes import escribir_ejecucion

        try:
            ejecucion = escribir_ejecucion(
                ctx.temporal / "informes",
                version_modelo=opciones.version_modelo,
                hash_paquete=metadatos.get("hash_paquete"),
                resultado=resultado,
                motivo=motivo,
                configuracion_efectiva=bloque,
                informe=informe,
                historial=historial,
                y_true=y_true,
                probabilidades=probabilidades,
                datos_extra={
                    "generar_graficos": bool(opciones.graficos),
                    "observaciones": [
                        "Entrenamiento ejecutado desde la etapa aislada 008."
                    ],
                    "resumen": {
                        "perfil": resultado_entorno["perfil_efectivo"],
                        "epocas": int(opciones.epocas),
                        "lote": int(opciones.lote),
                        "tasa_aprendizaje": float(opciones.tasa_aprendizaje),
                        "resultado": resultado,
                        "clases": vocabulario,
                        "clases_sin_validacion": clases_sin_validacion,
                        "validacion_vacia": validacion_vacia,
                        "ejemplos_entrenamiento": int(len(conjuntos["entrenamiento"]["y"])),
                        "ejemplos_validacion": int(len(conjuntos["validacion"]["y"])),
                        "ejemplos_prueba": len(casos_prueba),
                    },
                    "perfil_entrenamiento": bloque["perfil_entrenamiento"],
                },
            )
        except Exception as error:  # noqa: BLE001
            if type(error).__name__ == "ErrorConfiguracion":
                raise ErrorEtapa(
                    str(error),
                    codigo="dependencia_ausente",
                ) from error
            raise ErrorEtapa(
                f"No se pudo generar el informe de entrenamiento: "
                f"{type(error).__name__}: {error}",
                codigo="informe_fallido",
            ) from error

        configuracion_entrenamiento = {
            "perfil": resultado_entorno["perfil"],
            "perfil_efectivo": resultado_entorno["perfil_efectivo"],
            "epocas": int(opciones.epocas),
            "lote": int(opciones.lote),
            "tasa_aprendizaje": float(opciones.tasa_aprendizaje),
            "modo": opciones.modo,
            "version_modelo": opciones.version_modelo,
            "semilla": int(opciones.semilla),
            "graficos": bool(opciones.graficos),
            "config_clasificacion": ruta_clasif.name,
            "clases": list(vocabulario),
            "clases_sin_validacion": clases_sin_validacion,
            "validacion_vacia": validacion_vacia,
            "ejemplos": {
                "entrenamiento": int(len(conjuntos["entrenamiento"]["y"])),
                "validacion": int(len(conjuntos["validacion"]["y"])),
                "prueba": len(casos_prueba),
            },
            "paquete": {
                "ruta": "paquete",
                "hash_paquete": metadatos.get("hash_paquete"),
                "sha256_modelo": metadatos.get("sha256_modelo"),
            },
            "informe": {
                "id_ejecucion": ejecucion["id_ejecucion"],
                "ruta": f"informes/{ejecucion['id_ejecucion']}/informe.md",
                "resultado": resultado,
            },
        }
        ctx.manifest["configuration"] = {"entrenamiento": configuracion_entrenamiento}

        configuracion_efectiva = {
            **bloque,
            "paquete": configuracion_entrenamiento["paquete"],
            "informe": configuracion_entrenamiento["informe"],
            "dependencias": dict(resultado_entorno["dependencias"]),
        }
        (ctx.temporal / "configuracion_efectiva.json").write_text(
            json.dumps(configuracion_efectiva, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        ctx.entrada(entrada, "dataset")
        ctx.entrada(entrada / "manifest.json", "manifest")
        ctx.entrada(entrada / "particiones.json", "archivo")
        ctx.entrada(ruta_clasif, "archivo")

        ctx.completar(
            rutas_salida=[
                (ctx.salida, "directorio", None),
                (ctx.salida / "paquete", "paquete", None),
                (ctx.salida / "modelo", "directorio", None),
                (ctx.salida / "informes", "directorio", None),
                (ctx.salida / "configuracion_efectiva.json", "archivo", None),
            ]
        )
        return ctx.manifest
