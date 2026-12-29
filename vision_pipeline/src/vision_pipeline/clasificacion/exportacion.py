"""Exportación float32 a paquetes TFLite de puntos y de regiones."""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import tensorflow as tf

from .datos import (
    calcular_dimension_entrada,
    calcular_hash_paquete,
    cargar_configuracion,
    orden_puntos_estandar,
)
from .red import crear_modelo, obtener_unidades

CONTRATO_VERSION = "1.0"
ESQUEMA_PAQUETE = "clasificacion.paquete/1.0"


@contextmanager
def _silenciar_salida_nativa() -> Iterator[None]:
    """Evita que los mensajes nativos del conversor contaminen la salida JSON."""

    sys.stdout.flush()
    sys.stderr.flush()
    salida_python = sys.stdout
    error_python = sys.stderr
    descriptor_nulo = os.open(os.devnull, os.O_WRONLY)
    try:
        descriptor_original = os.dup(1)
    except OSError:
        os.close(descriptor_nulo)
        yield
        return
    nulo = open(os.devnull, "w", encoding="utf-8")
    try:
        os.dup2(descriptor_nulo, 1)
        sys.stdout = nulo
        sys.stderr = nulo
        yield
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            sys.stdout = salida_python
            sys.stderr = error_python
            os.dup2(descriptor_original, 1)
            os.close(descriptor_original)
            os.close(descriptor_nulo)
            nulo.close()


def convertir_a_tflite(modelo: tf.keras.Model) -> bytes:
    """Convierte el modelo Keras a float32 usando solo operadores integrados.

    En Windows con Keras 3 la conversión directa ``from_keras_model`` puede
    abortar el proceso nativo del conversor (fallo MLIR al trazar variables).
    Para evitarlo se exporta primero el modelo a un SavedModel temporal y se
    convierte desde ahí con ``from_saved_model``, que congela las variables de
    forma explícita y funciona tanto en Windows como en Linux.
    """

    import tempfile

    with tempfile.TemporaryDirectory(prefix="vp-tflite-") as directorio:
        ruta_saved_model = Path(directorio) / "modelo"
        try:
            with _silenciar_salida_nativa():
                try:
                    modelo.export(str(ruta_saved_model))
                except Exception:  # noqa: BLE001 - se intenta la ruta directa
                    converter = tf.lite.TFLiteConverter.from_keras_model(modelo)
                else:
                    converter = tf.lite.TFLiteConverter.from_saved_model(
                        str(ruta_saved_model)
                    )
                converter.optimizations = []
                converter.target_spec.supported_ops = [
                    tf.lite.OpsSet.TFLITE_BUILTINS
                ]
                return bytes(converter.convert())
        except Exception as error:
            raise RuntimeError(
                "La conversión TFLite con operadores integrados falló; "
                "no se publica un artefacto que requiera Flex: " + str(error)
            ) from error


def _firmas_entrada(
    modo: str,
    dimension: int,
    tamano_region: int = 32,
    pasos: int = 10,
) -> list[dict[str, Any]]:
    firmas = [
        {"nombre": "puntos", "forma": [1, pasos, dimension], "tipo": "float32"},
    ]
    if modo == "regiones":
        firmas.extend(
            [
                {
                    "nombre": "regiones",
                    "forma": [1, pasos, 3, tamano_region, tamano_region, 1],
                    "tipo": "float32",
                },
                {"nombre": "mascara_regiones", "forma": [1, pasos, 3], "tipo": "float32"},
            ]
        )
    return firmas


def exportar_paquete(
    modelo: tf.keras.Model,
    vocabulario: list[str],
    salida: str | Path,
    *,
    modo: str | None = None,
    config: dict[str, Any] | None = None,
    umbrales: dict[str, Any] | None = None,
    version_modelo: str = "glosas-1",
    orden_puntos: dict[str, list[str]] | None = None,
    multiplicadores: list[dict[str, Any]] | None = None,
    convertir: Callable[[tf.keras.Model], bytes] | None = None,
    flujo_entrenamiento: dict[str, Any] | None = None,
    estrategia_muestreo: str | None = None,
    version_esquema_flujo: str | None = None,
) -> dict[str, Any]:
    """Exporta modelo, vocabulario, orden, umbrales y multiplicadores a un paquete."""

    if not vocabulario or len(set(vocabulario)) != len(vocabulario):
        raise ValueError("El vocabulario debe ser una lista no vacía y sin duplicados")
    datos = config if config is not None else cargar_configuracion()
    modo_final = modo or "puntos"
    if modo_final not in ("puntos", "regiones"):
        raise ValueError("modo debe ser 'puntos' o 'regiones'")
    orden = orden_puntos or orden_puntos_estandar(datos)
    manos = list(orden.get("manos_brazos", []))
    cara = list(orden.get("cara_torso", []))
    if not manos or not cara:
        raise ValueError("orden_puntos debe contener puntos no vacíos en manos_brazos y cara_torso")
    if len(set(manos)) != len(manos) or len(set(cara)) != len(cara):
        raise ValueError("orden_puntos contiene nombres duplicados dentro de un grupo")
    pasos = int(datos.get("pasos_temporales", 10))
    valores_por_punto = int(datos.get("valores_por_punto", 5))
    dimension_entrada = calcular_dimension_entrada(orden, valores_por_punto)
    umbrales_finales = dict(umbrales or {})
    inferencia_cfg = datos.get("inferencia", {})
    umbral_confianza = float(
        umbrales_finales.get("umbral_confianza", inferencia_cfg.get("umbral_confianza", 0.6))
    )
    cobertura_minima = float(
        umbrales_finales.get("cobertura_minima", inferencia_cfg.get("cobertura_minima", 0.5))
    )
    cobertura_grupos = dict(
        umbrales_finales.get(
            "cobertura_minima_grupos",
            inferencia_cfg.get("cobertura_minima_grupos", {}),
        )
    )
    multi = multiplicadores
    if multi is None:
        multi = obtener_unidades(modelo)
    multi_serial = [
        {
            "id": str(u.get("id")),
            "seccion": str(u.get("seccion")),
            "valor": float(u.get("multiplicador", u.get("valor", 0.0))),
        }
        for u in multi
    ]
    regiones_cfg = datos.get("regiones", {}) if modo_final == "regiones" else None
    tamano_region = int((regiones_cfg or {}).get("tamano", 32))
    contenido_modelo = (convertir or convertir_a_tflite)(modelo)
    if not contenido_modelo:
        raise RuntimeError("La conversión produjo un modelo vacío")
    metadatos: dict[str, Any] = {
        "esquema": ESQUEMA_PAQUETE,
        "version_modelo": version_modelo,
        "modo": modo_final,
        "vocabulario": list(vocabulario),
        "orden_puntos": {
            "manos_brazos": list(orden["manos_brazos"]),
            "cara_torso": list(orden["cara_torso"]),
        },
        "contrato_version": CONTRATO_VERSION,
        "pasos_temporales": pasos,
        "valores_por_punto": valores_por_punto,
        "dimension_entrada": dimension_entrada,
        "umbral_confianza": umbral_confianza,
        "cobertura_minima": cobertura_minima,
        "cobertura_minima_grupos": {
            str(k): float(v) for k, v in cobertura_grupos.items()
        },
        "modelo": "modelo.tflite",
        "sha256_modelo": __import__("hashlib").sha256(contenido_modelo).hexdigest(),
        "firma_entrada": _firmas_entrada(modo_final, dimension_entrada, tamano_region, pasos=pasos),
        "firma_salida": [
            {
                "nombre": "probabilidades",
                "forma": [1, len(vocabulario)],
                "tipo": "float32",
            }
        ],
        "multiplicadores": multi_serial,
        "red": dict(datos.get("red", {})),
        "regiones": dict(regiones_cfg) if regiones_cfg is not None else None,
        "preprocesamiento_version": (
            str(regiones_cfg.get("version_preprocesamiento", "gray-pad-v1"))
            if regiones_cfg is not None
            else "puntos-v1"
        ),
    }
    if flujo_entrenamiento is not None:
        bloque_flujo = dict(flujo_entrenamiento)
        esquema_flujo = (
            version_esquema_flujo
            or str(bloque_flujo.get("version_esquema") or "")
            or str(bloque_flujo.get("esquema") or "")
        )
        estrategia = estrategia_muestreo
        if estrategia is None:
            muestreo = bloque_flujo.get("muestreo")
            if isinstance(muestreo, dict):
                estrategia = muestreo.get("estrategia")
        metadatos["flujo_entrenamiento"] = bloque_flujo
        if esquema_flujo:
            metadatos["version_esquema_flujo"] = esquema_flujo
        if estrategia is not None:
            metadatos["estrategia_muestreo"] = str(estrategia)
    metadatos["hash_paquete"] = calcular_hash_paquete(contenido_modelo, metadatos)
    directorio = Path(salida)
    directorio.mkdir(parents=True, exist_ok=True)
    (directorio / "modelo.tflite").write_bytes(contenido_modelo)
    (directorio / "metadata.json").write_text(
        json.dumps(metadatos, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadatos


def reconstruir_modelo_entrenado(
    directorio: str | Path,
    *,
    config: dict[str, Any] | None = None,
) -> tuple[tf.keras.Model, dict[str, Any]]:
    """Reconstruye un modelo Keras entrenado y su metadata desde disco."""

    ruta = Path(directorio)
    metadata_path = ruta / "entrenamiento.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"No existe {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    datos_config = config if config is not None else metadata.get("configuracion")
    if datos_config is None:
        datos_config = cargar_configuracion()
    modelo = crear_modelo(
        len(metadata["vocabulario"]),
        datos_config,
        modo=metadata.get("modo", "puntos"),
    )
    pesos = ruta / "modelo.weights.h5"
    if not pesos.is_file():
        raise FileNotFoundError(f"No existe {pesos}")
    modelo.load_weights(str(pesos))
    return modelo, metadata
