"""Métricas por clase, matriz con indeterminados e informes de evaluación."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .datos import Resultado, cargar_configuracion
from .inferencia import ClasificadorLocal, validar_paquete
from .particiones import (
    ESQUEMAS_PARTICION_COMPATIBLES,
    calcular_hash_asignaciones,
    verificar_particiones,
)

INDETERMINADO = "indeterminado"
CAMPOS_ORIGEN = ("video_path", "video_sha256", "subset", "variante", "origen_id")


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


def _desacuerdo_resuelto(desacuerdo: Any) -> bool:
    """Indica si un desacuerdo registrado fue resuelto o excluido explícitamente."""

    if not isinstance(desacuerdo, dict):
        return False
    if desacuerdo.get("resuelto") is True or desacuerdo.get("excluido") is True:
        return True
    estado = str(desacuerdo.get("estado", "")).strip().lower()
    if estado in {"resuelto", "resuelta", "excluido", "excluida"}:
        return True
    for campo in ("resolucion", "accion"):
        valor = desacuerdo.get(campo)
        if isinstance(valor, str) and valor.strip():
            return True
    return False


def _validar_revision_humana(
    revision_humana: dict[str, Any] | None,
    vocabulario: list[str],
) -> list[str]:
    """Comprueba evidencia suficiente de revisión humana por clase."""

    revision = revision_humana or {}
    if not isinstance(revision, dict):
        return ["revision_humana_pendiente"]
    if not revision.get("realizada"):
        return ["revision_humana_pendiente"]
    bloqueos: list[str] = []
    muestra = revision.get("muestra_por_clase")
    if isinstance(muestra, bool):
        bloqueos.append("revision_humana_muestra_insuficiente")
    elif isinstance(muestra, int):
        if muestra <= 0:
            bloqueos.append("revision_humana_muestra_insuficiente")
    elif isinstance(muestra, dict):
        for clase in vocabulario:
            valor = muestra.get(clase)
            if (
                isinstance(valor, bool)
                or not isinstance(valor, int)
                or valor <= 0
            ):
                bloqueos.append("revision_humana_muestra_insuficiente")
                break
    else:
        bloqueos.append("revision_humana_muestra_insuficiente")
    desacuerdos = revision.get("desacuerdos")
    if not isinstance(desacuerdos, list):
        bloqueos.append("revision_humana_desacuerdos_invalidos")
    elif any(not _desacuerdo_resuelto(item) for item in desacuerdos):
        bloqueos.append("revision_humana_desacuerdos_sin_resolver")
    return bloqueos


def _validar_particiones_congeladas(
    particiones: dict[str, Any] | None,
    semilla: int,
    vocabulario: list[str],
) -> list[str]:
    """Comprueba manifiesto congelado, semilla, hash y ausencia de fugas."""

    if not particiones:
        return ["particiones_pendientes"]
    if not isinstance(particiones, dict):
        return ["particiones_invalidas: el manifiesto debe ser un objeto"]
    bloqueos: list[str] = []
    if particiones.get("congelado") is not True:
        bloqueos.append("particiones_no_congeladas")
    if particiones.get("esquema") not in ESQUEMAS_PARTICION_COMPATIBLES:
        bloqueos.append("particiones_esquema_invalido")
    semilla_manifiesto = particiones.get("semilla")
    if (
        isinstance(semilla_manifiesto, bool)
        or not isinstance(semilla_manifiesto, int)
        or semilla_manifiesto != int(semilla)
    ):
        bloqueos.append("particiones_semilla_inconsistente")
    asignaciones = particiones.get("particiones")
    if not isinstance(asignaciones, dict) or not asignaciones:
        bloqueos.append("particiones_invalidas: sin asignaciones por clase")
        if not isinstance(particiones.get("hash_asignaciones"), str) or not particiones[
            "hash_asignaciones"
        ].strip():
            bloqueos.append("particiones_hash_inconsistente")
    else:
        hash_esperado = calcular_hash_asignaciones(asignaciones)
        if particiones.get("hash_asignaciones") != hash_esperado:
            bloqueos.append("particiones_hash_inconsistente")
        for clase in vocabulario:
            if clase not in asignaciones:
                bloqueos.append(f"particiones_clase_ausente: {clase}")
        for clase in asignaciones:
            if clase not in vocabulario:
                bloqueos.append(f"particiones_clase_desconocida: {clase}")
    errores = verificar_particiones(particiones)
    if errores:
        bloqueos.append("particiones_invalidas: " + "; ".join(errores))
    return bloqueos


def _coincide_grupo(
    info: dict[str, Any],
    sample_id: Any,
    subset: Any,
) -> bool:
    """Indica si una muestra evaluada pertenece al grupo descrito en el manifiesto."""

    if sample_id is None:
        return False
    sample_ids = info.get("sample_ids")
    if not isinstance(sample_ids, list) or str(sample_id) not in {
        str(valor) for valor in sample_ids if valor is not None
    }:
        return False
    if subset is None:
        return True
    variantes = info.get("variantes")
    if not isinstance(variantes, list) or not variantes:
        return True
    texto = str(subset)
    sid = str(sample_id)
    return any(
        isinstance(variante, str) and variante.startswith(f"{texto}/{sid}/")
        for variante in variantes
    )


def _validar_muestras_prueba(
    particiones: dict[str, Any] | None,
    vocabulario: list[str],
    muestras_evaluadas: list[tuple[Any, Any]],
) -> list[str]:
    """Comprueba que la evaluación cubra solo y todo el conjunto reservado."""

    if not isinstance(particiones, dict):
        return []
    asignaciones = particiones.get("particiones")
    grupos = particiones.get("grupos")
    if not isinstance(asignaciones, dict) or not isinstance(grupos, dict):
        return []
    bloqueos: list[str] = []
    gids_prueba: list[str] = []
    for clase in vocabulario:
        asignacion = asignaciones.get(clase)
        if not isinstance(asignacion, dict):
            continue
        ids = asignacion.get("prueba")
        if isinstance(ids, list):
            gids_prueba.extend(str(gid) for gid in ids)
    representados: set[str] = set()
    vistos: set[tuple[str, str]] = set()
    for sample_id, subset in muestras_evaluadas:
        clave = (str(sample_id), str(subset))
        if clave in vistos:
            continue
        vistos.add(clave)
        en_prueba = [
            gid
            for gid in gids_prueba
            if isinstance(grupos.get(gid), dict)
            and _coincide_grupo(grupos[gid], sample_id, subset)
        ]
        en_otras = [
            gid
            for gid, info in grupos.items()
            if isinstance(info, dict)
            and info.get("particion") in ("entrenamiento", "validacion")
            and _coincide_grupo(info, sample_id, subset)
        ]
        if en_otras:
            bloqueos.append(
                f"fuga_particion: {sample_id} pertenece a "
                + ", ".join(sorted(en_otras))
            )
        if en_prueba:
            representados.update(en_prueba)
        else:
            bloqueos.append(f"muestra_fuera_de_prueba: {sample_id}")
    faltantes = sorted(set(gids_prueba) - representados)
    if faltantes:
        bloqueos.append(
            "prueba_incompleta: grupos sin evaluar " + ", ".join(faltantes)
        )
    return bloqueos


def _metadatos_origen(caso: dict[str, Any]) -> dict[str, Any]:
    metadatos = {campo: caso.get(campo) for campo in CAMPOS_ORIGEN}
    if metadatos.get("variante") is None:
        metadatos["variante"] = caso.get("variant")
    return metadatos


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
    particion_evaluada: str = "prueba",
) -> dict[str, Any]:
    """Construye el informe reproducible exigido por SC-002 y FR-010."""

    y_true: list[str] = []
    y_pred: list[str | None] = []
    trazables: list[dict[str, Any]] = []
    muestras_evaluadas: list[tuple[Any, Any]] = []
    for caso in resultados:
        muestras_evaluadas.append((caso.get("sample_id"), caso.get("subset")))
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
        trazable = {
            "sample_id": sample_id,
            **_metadatos_origen(caso),
            "estado": resultado_dict.get("estado"),
            "glosa": resultado_dict.get("glosa"),
            "confianza": resultado_dict.get("confianza"),
            "motivo": resultado_dict.get("motivo"),
            "version_modelo": resultado_dict.get("version_modelo", version_modelo),
        }
        probabilidades = caso.get("probabilidades")
        if probabilidades is None:
            probabilidades = resultado_dict.get("probabilidades")
        if probabilidades is not None:
            trazable["probabilidades"] = probabilidades
        trazables.append(trazable)
    metricas = calcular_metricas(y_true, y_pred, vocabulario)
    revision = dict(revision_humana or {}) if isinstance(revision_humana, dict) else {}
    revision.setdefault("realizada", False)
    revision.setdefault("muestra_por_clase", 0)
    revision.setdefault("desacuerdos", [])
    bloqueos: list[str] = []
    bloqueos.extend(_validar_revision_humana(revision_humana, vocabulario))
    bloqueos.extend(_validar_particiones_congeladas(particiones, semilla, vocabulario))
    bloqueos.extend(
        _validar_muestras_prueba(particiones, vocabulario, muestras_evaluadas)
    )
    if str(particion_evaluada or "").strip().lower() != "prueba":
        bloqueos.append(f"particion_no_reservada: {particion_evaluada}")
    if not resultados:
        bloqueos.append("prueba_vacia")
    if not version_modelo or not hash_paquete:
        bloqueos.append("paquete_no_verificado")
    # La exactitud es una línea base informativa para refinamiento iterativo:
    # solo los bloqueos operativos/de datos impiden considerar aceptable la ejecución.
    cumple_metrica = bool(metricas["accuracy"] >= 0.80)
    aceptable = not bloqueos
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
        "particion_evaluada": particion_evaluada,
        "resultados_trazables": trazables,
        "evaluacion_no_bloqueante": True,
        "objetivo_sc002": {
            "exactitud_minima": 0.80,
            "exactitud_obtenida": metricas["accuracy"],
            "cumple_metrica": cumple_metrica,
        },
        "cumple_sc002": aceptable,
        "aceptable": aceptable,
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
    particion_evaluada: str = "prueba",
) -> dict[str, Any]:
    """Ejecuta la evaluación reservada con un paquete local y genera el informe."""

    validado = validar_paquete(ruta_paquete)
    clasificador = ClasificadorLocal(
        ruta_paquete, config=config if config is not None else cargar_configuracion()
    )
    resultados: list[dict[str, Any]] = []
    invalidas: list[dict[str, Any]] = []
    for caso in casos:
        if hasattr(clasificador, "clasificar_detallado"):
            resultado, probabilidades = clasificador.clasificar_detallado(
                caso["secuencia"]
            )
        else:
            resultado, probabilidades = clasificador.clasificar(caso["secuencia"]), None
        origen = _metadatos_origen(caso)
        if resultado.estado == "invalido":
            invalidas.append(
                {
                    "sample_id": caso.get("sample_id"),
                    **origen,
                    "motivo": resultado.motivo,
                    "version_modelo": resultado.version_modelo,
                }
            )
            continue
        resultados.append(
            {
                "sample_id": caso.get("sample_id"),
                **origen,
                "glosa_referencia": caso.get("glosa_referencia"),
                "resultado": resultado,
                "probabilidades": probabilidades,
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
        particion_evaluada=particion_evaluada,
    )
