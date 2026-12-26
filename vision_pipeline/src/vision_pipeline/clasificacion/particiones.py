"""Particiones reproducibles por video original y grupo global."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .datos import cargar_configuracion

ESQUEMA_PARTICION = "clasificacion.particiones/1.0"
PARTICIONES = ("entrenamiento", "validacion", "prueba")


def redondear_mitades_hacia_arriba(valor: float) -> int:
    return int(math.floor(valor + 0.5))


def calcular_conteos(n_videos: int) -> dict[str, int]:
    """Aplica la regla exacta del contrato de evaluación."""

    if n_videos < 3:
        raise ValueError("Se requieren al menos tres videos independientes por glosa")
    if n_videos == 3:
        prueba = 1
    else:
        prueba = redondear_mitades_hacia_arriba(n_videos / 4.0)
    desarrollo = n_videos - prueba
    validacion = max(1, desarrollo // 5)
    entrenamiento = desarrollo - validacion
    if entrenamiento < 1 or validacion < 1 or prueba < 1:
        raise ValueError("La regla de partición dejó una partición vacía")
    return {
        "entrenamiento": entrenamiento,
        "validacion": validacion,
        "prueba": prueba,
    }


def calcular_hash_asignaciones(particiones: dict[str, dict[str, list[str]]]) -> str:
    """Calcula el hash canónico de las asignaciones congeladas."""

    canonical = json.dumps(
        particiones, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _hash_asignaciones(particiones: dict[str, dict[str, list[str]]]) -> str:
    return calcular_hash_asignaciones(particiones)


def _extraer_muestras(inventario: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(inventario, (str, Path)):
        ruta = Path(inventario)
        if ruta.is_dir():
            ruta = ruta / "inventario.json"
        return json.loads(ruta.read_text(encoding="utf-8"))
    return dict(inventario)


def particionar_inventario(
    inventario: dict[str, Any] | str | Path,
    *,
    semilla: int = 42,
    config: dict[str, Any] | None = None,
    salida: str | Path | None = None,
) -> dict[str, Any]:
    """Asigna grupos globales a entrenamiento, validación y prueba."""

    datos_config = config if config is not None else cargar_configuracion()
    datos = _extraer_muestras(inventario)
    muestras = list(datos.get("muestras", []))
    # Un grupo global no puede compartir hash ni origen con otro grupo distinto:
    # la auditoría debe haberlos unificado antes de particionar.
    hashes_por_grupo: dict[str, str] = {}
    origenes_por_grupo: dict[str, str] = {}
    for muestra in muestras:
        if muestra.get("estado") != "elegible":
            continue
        grupo_id = muestra.get("grupo_id")
        if not grupo_id:
            continue
        for campo, mapa, nombre in (
            ("video_sha256", hashes_por_grupo, "hash"),
            ("origen_id", origenes_por_grupo, "origen"),
        ):
            valor = muestra.get(campo)
            if valor is None or not str(valor).strip():
                continue
            valor = str(valor)
            previo = mapa.get(valor)
            if previo is not None and previo != grupo_id:
                raise ValueError(
                    f"Inventario inconsistente: {nombre} {valor} compartido entre "
                    f"grupos {previo} y {grupo_id}"
                )
            mapa[valor] = grupo_id
    minimo_videos = int(
        datos_config.get("particiones", {}).get("minimo_videos", 3)
    )
    # Reunir etiquetas elegibles por grupo global.
    etiquetas_por_grupo: dict[str, set[str]] = defaultdict(set)
    variantes_por_grupo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    etiquetas_elegibles: set[str] = set()
    for muestra in muestras:
        if muestra.get("estado") != "elegible":
            continue
        grupo_id = muestra.get("grupo_id")
        etiqueta = muestra.get("label_clean")
        if not etiqueta:
            continue
        etiquetas_elegibles.add(str(etiqueta))
        if not grupo_id:
            continue
        etiquetas_por_grupo[grupo_id].add(str(etiqueta))
        variantes_por_grupo[grupo_id].append(muestra)
    grupos_validos_por_clase: dict[str, list[str]] = defaultdict(list)
    exclusiones: list[dict[str, Any]] = []
    for grupo_id, etiquetas in sorted(etiquetas_por_grupo.items()):
        if len(etiquetas) > 1:
            exclusiones.append(
                {
                    "tipo": "grupo",
                    "grupo_id": grupo_id,
                    "motivo": "conflicto_etiquetas",
                    "etiquetas": sorted(etiquetas),
                }
            )
            continue
        etiqueta = next(iter(etiquetas))
        grupos_validos_por_clase[etiqueta].append(grupo_id)
    particiones: dict[str, dict[str, list[str]]] = {}
    grupos_manifiesto: dict[str, dict[str, Any]] = {}
    conteos_por_clase: dict[str, dict[str, int]] = {}
    clases_excluidas: list[dict[str, Any]] = []
    for etiqueta in sorted(etiquetas_elegibles):
        grupos = grupos_validos_por_clase.get(etiqueta, [])
        grupos_ordenados = sorted(grupos)
        if len(grupos_ordenados) < minimo_videos:
            clases_excluidas.append(
                {
                    "label_clean": etiqueta,
                    "motivo": "soporte_insuficiente",
                    "videos_independientes": len(grupos_ordenados),
                    "minimo_requerido": minimo_videos,
                }
            )
            continue
        rng = random.Random(f"{semilla}:{etiqueta}")
        mezclados = list(grupos_ordenados)
        rng.shuffle(mezclados)
        conteos = calcular_conteos(len(mezclados))
        prueba = mezclados[: conteos["prueba"]]
        resto = mezclados[conteos["prueba"] :]
        validacion = resto[: conteos["validacion"]]
        entrenamiento = resto[conteos["validacion"] :]
        asignacion = {
            "entrenamiento": entrenamiento,
            "validacion": validacion,
            "prueba": prueba,
        }
        particiones[etiqueta] = asignacion
        conteos_por_clase[etiqueta] = {
            "videos_independientes": len(mezclados),
            **conteos,
        }
        for particion, ids in asignacion.items():
            for grupo_id in ids:
                variantes = variantes_por_grupo[grupo_id]
                grupos_manifiesto[grupo_id] = {
                    "grupo_id": grupo_id,
                    "clase": etiqueta,
                    "particion": particion,
                    "sample_ids": sorted({str(v.get("sample_id")) for v in variantes}),
                    "variantes": sorted(
                        {f"{v.get('subset')}/{v.get('sample_id')}/{v.get('variante')}" for v in variantes}
                    ),
                    "hashes": sorted({str(v.get("video_sha256")) for v in variantes if v.get("video_sha256")}),
                    "origenes": sorted({str(v.get("origen_id")) for v in variantes if v.get("origen_id")}),
                }
    # Registrar grupos excluidos por conflicto como no asignados.
    manifiesto: dict[str, Any] = {
        "esquema": ESQUEMA_PARTICION,
        "semilla": int(semilla),
        "particiones": particiones,
        "grupos": grupos_manifiesto,
        "conteos": conteos_por_clase,
        "exclusiones": exclusiones,
        "clases_excluidas": clases_excluidas,
        "congelado": True,
        "hash_asignaciones": _hash_asignaciones(particiones),
        "limitaciones": [
            "La separación es por video original y grupo global; no usa signer_id.",
            "La evaluación por video no garantiza generalización entre intérpretes.",
            "Sin procedencia verificable, el hash no detecta todas las recodificaciones.",
        ],
        "variante_base": datos_config.get("particiones", {}).get("variante_base", "uniform"),
    }
    errores = verificar_particiones(manifiesto)
    if errores:
        raise ValueError("Particiones inválidas: " + "; ".join(errores))
    if salida is not None:
        destino = Path(salida)
        if destino.suffix.lower() == ".json":
            ruta_salida = destino
        else:
            destino.mkdir(parents=True, exist_ok=True)
            ruta_salida = destino / "particiones.json"
        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        ruta_salida.write_text(
            json.dumps(manifiesto, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return manifiesto


def verificar_particiones(manifiesto: dict[str, Any]) -> list[str]:
    """Comprueba ausencia de fugas, cobertura de particiones y regla de conteo."""

    errores: list[str] = []
    particiones = manifiesto.get("particiones", {})
    if not isinstance(particiones, dict):
        return ["particiones debe ser un objeto"]
    grupos = manifiesto.get("grupos", {})
    if not isinstance(grupos, dict):
        return errores + ["grupos debe ser un objeto"]
    asignaciones_vistas: dict[str, str] = {}
    hashes_por_grupo: dict[str, set[str]] = {}
    origenes_por_grupo: dict[str, set[str]] = {}
    for clase, asignacion in particiones.items():
        if not isinstance(asignacion, dict):
            errores.append(f"{clase}: asignación inválida")
            continue
        todos: list[str] = []
        for particion in PARTICIONES:
            ids = asignacion.get(particion)
            if not isinstance(ids, list):
                errores.append(f"{clase}: falta la partición {particion}")
                continue
            if not ids:
                errores.append(f"{clase}: la partición {particion} está vacía")
            todos.extend(ids)
            for gid in ids:
                if gid in asignaciones_vistas:
                    errores.append(
                        f"grupo {gid} aparece en {asignaciones_vistas[gid]} y {particion}"
                    )
                asignaciones_vistas[gid] = f"{clase}/{particion}"
                info = grupos.get(gid)
                if not isinstance(info, dict):
                    errores.append(f"grupo {gid} no está descrito en el manifiesto")
                    continue
                if info.get("particion") != particion or info.get("clase") != clase:
                    errores.append(f"grupo {gid} inconsistente con su asignación")
                hashes = info.get("hashes")
                if isinstance(hashes, list):
                    for hash_valor in hashes:
                        if isinstance(hash_valor, str) and hash_valor.strip():
                            hashes_por_grupo.setdefault(hash_valor, set()).add(gid)
                origenes = info.get("origenes")
                if isinstance(origenes, list):
                    for origen_valor in origenes:
                        if isinstance(origen_valor, str) and origen_valor.strip():
                            origenes_por_grupo.setdefault(origen_valor, set()).add(gid)
        if len(set(todos)) != len(todos):
            errores.append(f"{clase}: grupo duplicado dentro de la clase")
        if todos:
            try:
                esperados = calcular_conteos(len(todos))
            except ValueError as error:
                errores.append(f"{clase}: {error}")
            else:
                for particion in PARTICIONES:
                    if len(asignacion.get(particion, [])) != esperados[particion]:
                        errores.append(
                            f"{clase}: conteo de {particion} no cumple la regla "
                            f"({len(asignacion.get(particion, []))} != {esperados[particion]})"
                        )
    # Grupos descritos no pueden apuntar a una clase inexistente.
    for gid, info in grupos.items():
        if not isinstance(info, dict):
            errores.append(f"grupo {gid} inválido")
            continue
        if info.get("clase") not in particiones:
            errores.append(f"grupo {gid} pertenece a una clase no particionada")
    # Un mismo hash u origen no puede estar en dos grupos distintos, ni siquiera
    # dentro de la misma partición.
    for hash_valor, gids in sorted(hashes_por_grupo.items()):
        if len(gids) > 1:
            errores.append(
                f"hash {hash_valor} compartido entre grupos distintos: "
                + ", ".join(sorted(gids))
            )
    for origen_valor, gids in sorted(origenes_por_grupo.items()):
        if len(gids) > 1:
            errores.append(
                f"origen {origen_valor} compartido entre grupos distintos: "
                + ", ".join(sorted(gids))
            )
    return errores
