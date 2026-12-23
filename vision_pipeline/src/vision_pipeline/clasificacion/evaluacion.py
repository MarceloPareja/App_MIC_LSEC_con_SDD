"""Métricas por clase, matriz con indeterminados e informes de evaluación."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .datos import Resultado, cargar_configuracion
from .inferencia import ClasificadorLocal, validar_paquete

INDETERMINADO = "indeterminado"


def calcular_metricas(
    y_true: list[str],
    y_pred: list[str | None],
    vocabulario: list[str],
) -> dict[str, Any]:
    """Calcula exactitud y métricas por clase con indeterminados como errores."""

    if len(y_true) != len(y_pred):
        raise ValueError("y_true y y_pred deben tener la misma longitud")
    if not vocabulario or len(set(vocabulario)) != len(vocabulario):
        raise ValueError("vocabulario inválido")
    indice = {clase: i for i, clase in enumerate(vocabulario)}
    total = len(y_true)
    for verdad in y_true:
        if verdad not in indice:
            raise ValueError(f"Etiqueta de referencia fuera del vocabulario: {verdad!r}")
    for pred in y_pred:
        if pred is not None and pred not in indice:
            raise ValueError(f"Predicción fuera del vocabulario: {pred!r}")
    aciertos = sum(1 for t, p in zip(y_true, y_pred) if p is not None and t == p)
    exactitud = float(aciertos / total) if total else 0.0
    columnas = list(vocabulario) + [INDETERMINADO]
    matriz = np.zeros((len(vocabulario), len(columnas)), dtype=int)
    for t, p in zip(y_true, y_pred):
        fila = indice[t]
        columna = indice[p] if p is not None else len(vocabulario)
        matriz[fila, columna] += 1
    por_clase: dict[str, dict[str, float | int]] = {}
    for clase in vocabulario:
        i = indice[clase]
        tp = int(sum(1 for t, p in zip(y_true, y_pred) if t == clase and p == clase))
        fp = int(sum(1 for t, p in zip(y_true, y_pred) if t != clase and p == clase))
        fn = int(sum(1 for t, p in zip(y_true, y_pred) if t == clase and p != clase))
        soporte = int(sum(1 for t in y_true if t == clase))
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (
            float(2 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        por_clase[clase] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "soporte": soporte,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    macro_precision = (
        float(np.mean([por_clase[c]["precision"] for c in vocabulario])) if vocabulario else 0.0
    )
    macro_recall = (
        float(np.mean([por_clase[c]["recall"] for c in vocabulario])) if vocabulario else 0.0
    )
    macro_f1 = (
        float(np.mean([por_clase[c]["f1"] for c in vocabulario])) if vocabulario else 0.0
    )
    soporte_total = sum(int(por_clase[c]["soporte"]) for c in vocabulario)
    if soporte_total > 0:
        ponderado_precision = float(
            sum(por_clase[c]["precision"] * por_clase[c]["soporte"] for c in vocabulario)
            / soporte_total
        )
        ponderado_recall = float(
            sum(por_clase[c]["recall"] * por_clase[c]["soporte"] for c in vocabulario)
            / soporte_total
        )
        ponderado_f1 = float(
            sum(por_clase[c]["f1"] * por_clase[c]["soporte"] for c in vocabulario)
            / soporte_total
        )
    else:
        ponderado_precision = ponderado_recall = ponderado_f1 = 0.0
    indeterminados = sum(1 for p in y_pred if p is None)
    return {
        "total": total,
        "accuracy": exactitud,
        "exactitud": exactitud,
        "por_clase": por_clase,
        "precision_por_clase": {c: por_clase[c]["precision"] for c in vocabulario},
        "recall_por_clase": {c: por_clase[c]["recall"] for c in vocabulario},
        "f1_por_clase": {c: por_clase[c]["f1"] for c in vocabulario},
        "soporte": {c: por_clase[c]["soporte"] for c in vocabulario},
        "macro": {
            "precision": macro_precision,
            "recall": macro_recall,
            "f1": macro_f1,
        },
        "ponderado": {
            "precision": ponderado_precision,
            "recall": ponderado_recall,
            "f1": ponderado_f1,
        },
        "matriz_confusion": {
            "filas": list(vocabulario),
            "columnas": columnas,
            "matriz": matriz.tolist(),
        },
        "indeterminados": indeterminados,
        "cobertura_predicciones": float((total - indeterminados) / total) if total else 0.0,
    }


def construir_informe(
    resultados: list[dict[str, Any]],
    *,
    version_modelo: str,
    hash_paquete: str | None,
    semilla: int,
    particiones: dict[str, Any] | None,
    vocabulario: list[str],
    revision_humana: dict[str, Any] | None,
    exclusiones: list[dict[str, Any]] | None = None,
    cobertura_clases: dict[str, Any] | None = None,
    condiciones_ejecucion: dict[str, Any] | None = None,
    entradas_invalidas: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construye el informe reproducible exigido por SC-002 y FR-010."""

    y_true: list[str] = []
    y_pred: list[str | None] = []
    trazables: list[dict[str, Any]] = []
    for caso in resultados:
        sample_id = caso.get("sample_id")
        referencia = caso.get("glosa_referencia")
        resultado = caso.get("resultado")
        if isinstance(resultado, Resultado):
            resultado_dict = resultado.model_dump()
        elif isinstance(resultado, dict):
            resultado_dict = dict(resultado)
        else:
            raise ValueError("Cada resultado debe ser Resultado o diccionario")
        if not referencia:
            raise ValueError("Cada caso evaluado requiere glosa_referencia")
        y_true.append(str(referencia))
        glosa = (
            resultado_dict.get("glosa")
            if resultado_dict.get("estado") == "reconocido"
            else None
        )
        y_pred.append(glosa)
        trazables.append(
            {
                "sample_id": sample_id,
                "estado": resultado_dict.get("estado"),
                "glosa": resultado_dict.get("glosa"),
                "confianza": resultado_dict.get("confianza"),
                "motivo": resultado_dict.get("motivo"),
                "version_modelo": resultado_dict.get("version_modelo", version_modelo),
            }
        )
    metricas = calcular_metricas(y_true, y_pred, vocabulario)
    revision = dict(revision_humana or {})
    revision.setdefault("realizada", False)
    revision.setdefault("muestra_por_clase", 0)
    revision.setdefault("desacuerdos", [])
    bloqueos: list[str] = []
    if not revision.get("realizada"):
        bloqueos.append("revision_humana_pendiente")
    if not particiones:
        bloqueos.append("particiones_pendientes")
    if not resultados:
        bloqueos.append("prueba_vacia")
    if not version_modelo or not hash_paquete:
        bloqueos.append("paquete_no_verificado")
    cumple_sc002 = bool(metricas["accuracy"] >= 0.80)
    informe: dict[str, Any] = {
        "esquema": "clasificacion.informe_evaluacion/1.0",
        "version_modelo": version_modelo,
        "hash_paquete": hash_paquete,
        "semilla": int(semilla),
        "vocabulario": list(vocabulario),
        "particiones": particiones,
        "metricas": metricas,
        "soporte_por_clase": metricas["soporte"],
        "cobertura_clases": cobertura_clases or {},
        "exclusiones": list(exclusiones or []),
        "entradas_invalidas": list(entradas_invalidas or []),
        "revision_humana": revision,
        "condiciones_ejecucion": condiciones_ejecucion or {},
        "resultados_trazables": trazables,
        "objetivo_sc002": {
            "exactitud_minima": 0.80,
            "exactitud_obtenida": metricas["accuracy"],
            "cumple_metrica": cumple_sc002,
        },
        "cumple_sc002": bool(cumple_sc002 and not bloqueos),
        "aceptable": bool(cumple_sc002 and not bloqueos),
        "bloqueos": bloqueos,
        "limitaciones": [
            "La evaluación por video no garantiza generalización entre intérpretes.",
            "WER y secuencias de palabras quedan fuera de esta iteración de glosas individuales.",
        ],
        "wer": None,
    }
    return informe


def evaluar_paquete(
    ruta_paquete: str | Path,
    casos: list[dict[str, Any]],
    *,
    semilla: int = 42,
    particiones: dict[str, Any] | None = None,
    revision_humana: dict[str, Any] | None = None,
    exclusiones: list[dict[str, Any]] | None = None,
    cobertura_clases: dict[str, Any] | None = None,
    condiciones_ejecucion: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ejecuta la evaluación reservada con un paquete local y genera el informe."""

    validado = validar_paquete(ruta_paquete)
    clasificador = ClasificadorLocal(
        ruta_paquete, config=config if config is not None else cargar_configuracion()
    )
    resultados: list[dict[str, Any]] = []
    invalidas: list[dict[str, Any]] = []
    for caso in casos:
        resultado = clasificador.clasificar(caso["secuencia"])
        if resultado.estado == "invalido":
            invalidas.append(
                {
                    "sample_id": caso.get("sample_id"),
                    "motivo": resultado.motivo,
                    "version_modelo": resultado.version_modelo,
                }
            )
            continue
        resultados.append(
            {
                "sample_id": caso.get("sample_id"),
                "glosa_referencia": caso.get("glosa_referencia"),
                "resultado": resultado,
            }
        )
    return construir_informe(
        resultados,
        version_modelo=validado.paquete.version_modelo,
        hash_paquete=validado.paquete.hash_paquete,
        semilla=semilla,
        particiones=particiones,
        vocabulario=validado.paquete.vocabulario,
        revision_humana=revision_humana,
        exclusiones=exclusiones,
        cobertura_clases=cobertura_clases,
        condiciones_ejecucion=condiciones_ejecucion,
        entradas_invalidas=invalidas,
    )
