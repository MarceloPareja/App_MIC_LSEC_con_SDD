"""Adaptadores multi-contrato para respuestas JSON/JSONL de modelos LSEC entrenados."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .diccionario import normalizar_glosa
from .modelos import (
    AlternativaGlosa,
    ErrorEntradaInvalida,
    EstadoModelo,
    GlosaDetectada,
)

ESTADOS_VALIDOS: set[str] = {"reconocido", "indeterminado", "invalido", "omitida", "error"}


def _validar_probabilidad(valor: Any, campo: str) -> float | None:
    if valor is None:
        return None
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise ErrorEntradaInvalida(f"El campo '{campo}' debe ser numérico, se recibió: {valor!r}")
    numero = float(valor)
    if not math.isfinite(numero) or numero < 0.0 or numero > 1.0:
        raise ErrorEntradaInvalida(f"El campo '{campo}' debe estar en [0, 1], se recibió: {valor!r}")
    return numero


def _validar_numero_opcional(valor: Any, campo: str) -> float | None:
    if valor is None:
        return None
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise ErrorEntradaInvalida(f"El campo '{campo}' debe ser numérico.")
    numero = float(valor)
    if not math.isfinite(numero):
        raise ErrorEntradaInvalida(f"El campo '{campo}' debe ser finito.")
    return numero


def _adaptar_lstm_002(item: dict[str, Any], orden: int) -> GlosaDetectada:
    predicted = item.get("predicted")
    if not isinstance(predicted, dict) or not isinstance(predicted.get("name"), str):
        raise ErrorEntradaInvalida("Entrada de 002-modelo-lstm sin 'predicted.name' válido.")
    nombre = predicted["name"].strip()
    if not nombre:
        raise ErrorEntradaInvalida("El campo 'predicted.name' no puede estar vacío.")

    prob = _validar_probabilidad(item.get("probability"), "probability")
    if prob is None:
        raise ErrorEntradaInvalida("Entrada de 002-modelo-lstm sin 'probability'.")

    alternativas: list[AlternativaGlosa] = []
    top3 = item.get("top3")
    if isinstance(top3, list):
        for cand in top3[:3]:
            if isinstance(cand, dict) and isinstance(cand.get("name"), str) and cand["name"].strip():
                p_cand = _validar_probabilidad(cand.get("probability"), "top3.probability")
                if p_cand is not None:
                    alternativas.append(
                        AlternativaGlosa(glosa=normalizar_glosa(cand["name"]), probabilidad=p_cand)
                    )

    ts = _validar_numero_opcional(item.get("timestamp_ms"), "timestamp_ms")
    return GlosaDetectada(
        glosa_original=nombre,
        glosa_canonica=normalizar_glosa(nombre),
        confianza=prob,
        estado="reconocido",
        orden=orden,
        timestamp_ms=ts,
        formato_origen="modelo_lstm_002",
        muestra_id=str(item["sample_id"]) if item.get("sample_id") is not None else None,
        alternativas=alternativas,
        version_modelo=str(item["model"]) if item.get("model") is not None else None,
        cambio_contexto=bool(item.get("cambio_contexto", False)),
    )


def _adaptar_vision_pipeline(
    item: dict[str, Any],
    orden: int,
    *,
    formato: str = "vision_pipeline",
    muestra_id_externo: str | None = None,
) -> GlosaDetectada:
    estado_raw = item.get("estado")
    if not isinstance(estado_raw, str) or estado_raw not in ESTADOS_VALIDOS:
        raise ErrorEntradaInvalida(f"Estado de inferencia no reconocido: {estado_raw!r}")
    estado: EstadoModelo = estado_raw  # type: ignore[assignment]

    glosa_raw = item.get("glosa")
    if glosa_raw is not None and not isinstance(glosa_raw, str):
        raise ErrorEntradaInvalida(f"El campo 'glosa' debe ser texto o null, se recibió: {glosa_raw!r}")
    glosa_limpia = glosa_raw.strip() if isinstance(glosa_raw, str) and glosa_raw.strip() else None
    if estado == "reconocido" and glosa_limpia is None:
        raise ErrorEntradaInvalida("Un resultado con estado 'reconocido' debe incluir 'glosa'.")

    confianza = _validar_probabilidad(item.get("confianza"), "confianza")

    alternativas: list[AlternativaGlosa] = []
    probs = item.get("probabilidades")
    if isinstance(probs, dict):
        pares = []
        for k, v in probs.items():
            p_val = _validar_probabilidad(v, f"probabilidades.{k}")
            if p_val is not None and isinstance(k, str) and k.strip():
                pares.append((normalizar_glosa(k), p_val))
        pares.sort(key=lambda par: par[1], reverse=True)
        alternativas = [AlternativaGlosa(glosa=g, probabilidad=p) for g, p in pares[:3]]

    ts = _validar_numero_opcional(item.get("timestamp_ms"), "timestamp_ms")
    if ts is None and item.get("inicio_s") is not None:
        inicio_s = _validar_numero_opcional(item.get("inicio_s"), "inicio_s")
        ts = inicio_s * 1000.0 if inicio_s is not None else None

    muestra_id = (
        muestra_id_externo
        or (str(item["secuencia_id"]) if item.get("secuencia_id") is not None else None)
        or (str(item["solicitud_id"]) if item.get("solicitud_id") is not None else None)
    )

    return GlosaDetectada(
        glosa_original=glosa_limpia,
        glosa_canonica=normalizar_glosa(glosa_limpia) if glosa_limpia else None,
        confianza=confianza,
        estado=estado,
        orden=orden,
        timestamp_ms=ts,
        formato_origen=formato,  # type: ignore[arg-type]
        muestra_id=muestra_id,
        motivo_modelo=str(item["motivo"]) if item.get("motivo") is not None else None,
        alternativas=alternativas,
        version_modelo=str(item["version_modelo"]) if item.get("version_modelo") is not None else None,
        cambio_contexto=bool(item.get("cambio_contexto", False)),
    )


def _adaptar_canonico(item: dict[str, Any], orden: int) -> GlosaDetectada:
    glosa_raw = item.get("glosa")
    if not isinstance(glosa_raw, str) or not glosa_raw.strip():
        raise ErrorEntradaInvalida("Entrada canónica sin campo 'glosa' válido.")
    glosa_limpia = glosa_raw.strip()
    confianza = _validar_probabilidad(item.get("confianza", 1.0), "confianza")
    ts = _validar_numero_opcional(item.get("timestamp_ms"), "timestamp_ms")
    return GlosaDetectada(
        glosa_original=glosa_limpia,
        glosa_canonica=normalizar_glosa(glosa_limpia),
        confianza=confianza if confianza is not None else 1.0,
        estado="reconocido",
        orden=orden,
        timestamp_ms=ts,
        formato_origen="canonico",
        muestra_id=str(item["sample_id"]) if item.get("sample_id") is not None else None,
        cambio_contexto=bool(item.get("cambio_contexto", False)),
    )


def _adaptar_elemento(elemento: Any, indice: int) -> GlosaDetectada:
    if isinstance(elemento, GlosaDetectada):
        return elemento.model_copy(update={"orden": indice})
    if not isinstance(elemento, dict):
        raise ErrorEntradaInvalida(
            f"Cada elemento de entrada debe ser un objeto JSON; recibido {type(elemento).__name__}."
        )
    if "predicted" in elemento and "probability" in elemento:
        return _adaptar_lstm_002(elemento, indice)
    if "inferencia" in elemento and isinstance(elemento["inferencia"], dict):
        muestra = str(elemento["sample_id"]) if elemento.get("sample_id") is not None else None
        return _adaptar_vision_pipeline(
            elemento["inferencia"],
            indice,
            formato="vision_pipeline_lote",
            muestra_id_externo=muestra,
        )
    if "estado" in elemento:
        return _adaptar_vision_pipeline(elemento, indice, formato="vision_pipeline")
    if "glosa" in elemento:
        return _adaptar_canonico(elemento, indice)
    raise ErrorEntradaInvalida(
        "No se pudo identificar el contrato JSON de entrada (se esperaba 002-modelo-lstm, "
        "vision_pipeline, lote resultados.json o formato canónico con 'glosa')."
    )


def adaptar_entrada(carga: Any) -> list[GlosaDetectada]:
    """Adapta cualquier carga JSON soportada a una lista ordenada de GlosaDetectada."""
    if isinstance(carga, list):
        adaptadas = [_adaptar_elemento(el, idx) for idx, el in enumerate(carga)]
    elif isinstance(carga, dict):
        if "resultados" in carga and isinstance(carga["resultados"], list):
            adaptadas = [
                _adaptar_elemento(el, idx) for idx, el in enumerate(carga["resultados"])
            ]
        else:
            adaptadas = [_adaptar_elemento(carga, 0)]
    else:
        raise ErrorEntradaInvalida(
            f"La entrada debe ser un objeto o lista JSON; recibido {type(carga).__name__}."
        )

    # Si todas las entradas tienen timestamp_ms, ordenar establemente por tiempo (FR-005).
    if adaptadas and all(g.timestamp_ms is not None for g in adaptadas):
        adaptadas.sort(key=lambda g: (g.timestamp_ms or 0.0, g.orden))
        adaptadas = [g.model_copy(update={"orden": i}) for i, g in enumerate(adaptadas)]
    return adaptadas


def adaptar_archivo(ruta: str | Path) -> list[GlosaDetectada]:
    """Lee un archivo JSON o JSONL y adapta su contenido a GlosaDetectada."""
    ruta_path = Path(ruta)
    if not ruta_path.is_file():
        raise ErrorEntradaInvalida(f"No existe el archivo de entrada: {ruta_path}")
    contenido = ruta_path.read_text(encoding="utf-8-sig").strip()
    if not contenido:
        return []

    if ruta_path.suffix.lower() == ".jsonl":
        objetos = []
        for num_linea, linea in enumerate(contenido.splitlines(), start=1):
            texto = linea.strip()
            if not texto:
                continue
            try:
                objetos.append(json.loads(texto))
            except json.JSONDecodeError as exc:
                raise ErrorEntradaInvalida(
                    f"JSON inválido en línea {num_linea} de {ruta_path.name}: {exc}"
                ) from exc
        return adaptar_entrada(objetos)

    try:
        datos = json.loads(contenido)
    except json.JSONDecodeError as exc:
        raise ErrorEntradaInvalida(f"JSON inválido en {ruta_path.name}: {exc}") from exc
    return adaptar_entrada(datos)
