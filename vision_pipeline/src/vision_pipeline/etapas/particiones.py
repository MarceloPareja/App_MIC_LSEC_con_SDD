"""Particiones agrupadas por origen/video para ``dataset_augmented`` (etapa 2)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..clasificacion.particiones import (
    ESQUEMA_PARTICION,
    PARTICIONES,
    particionar_inventario,
    verificar_particiones,
)
from .comun import ErrorEtapa

__all__ = [
    "ESQUEMA_PARTICION",
    "PARTICIONES",
    "construir_inventario",
    "particionar_muestras",
    "verificar_particiones",
]


class _UnionFind:
    def __init__(self, n: int) -> None:
        self._padre = list(range(n))

    def encontrar(self, i: int) -> int:
        while self._padre[i] != i:
            self._padre[i] = self._padre[self._padre[i]]
            i = self._padre[i]
        return i

    def unir(self, a: int, b: int) -> None:
        ra, rb = self.encontrar(a), self.encontrar(b)
        if ra != rb:
            self._padre[max(ra, rb)] = min(ra, rb)


def _resumen_corto(texto: str, longitud: int = 16) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()[:longitud]


def construir_inventario(
    muestras: list[dict[str, Any]],
    *,
    variante_base: str = "uniform",
) -> tuple[dict[str, Any], dict[str, str]]:
    """Agrupa muestras que comparten video (hash o ruta) y prepara el inventario.

    Devuelve el inventario esperado por ``clasificacion.particiones`` y un mapa
    ``clave_muestra -> grupo_id`` donde la clave es ``subset/sample_id/variante``.
    """

    uniones = _UnionFind(len(muestras))
    por_hash: dict[str, list[int]] = {}
    por_ruta: dict[str, list[int]] = {}
    for indice, muestra in enumerate(muestras):
        video_sha = str(muestra.get("video_sha256") or "").strip()
        video_path = str(muestra.get("video_path") or "").strip()
        if video_sha:
            por_hash.setdefault(video_sha, []).append(indice)
        if video_path:
            por_ruta.setdefault(video_path, []).append(indice)
    for indices in list(por_hash.values()) + list(por_ruta.values()):
        for otro in indices[1:]:
            uniones.unir(indices[0], otro)

    componentes: dict[int, list[int]] = {}
    for indice in range(len(muestras)):
        componentes.setdefault(uniones.encontrar(indice), []).append(indice)

    grupo_por_indice: dict[int, str] = {}
    for indices in componentes.values():
        identidades = sorted(
            {
                f"{muestras[i].get('subset')}/{muestras[i].get('sample_id')}/{variante_base}"
                for i in indices
            }
        )
        grupo_id = "grupo_" + _resumen_corto("\n".join(identidades))
        for i in indices:
            grupo_por_indice[i] = grupo_id

    grupos_por_id: dict[str, list[int]] = {}
    for indice, grupo_id in grupo_por_indice.items():
        grupos_por_id.setdefault(grupo_id, []).append(indice)

    filas: list[dict[str, Any]] = []
    mapa_muestras: dict[str, str] = {}
    for grupo_id, indices in sorted(grupos_por_id.items()):
        rutas = sorted(
            {
                str(muestras[i].get("video_path") or "").strip()
                for i in indices
                if str(muestras[i].get("video_path") or "").strip()
            }
        )
        origen_id = "origen_" + _resumen_corto("\n".join(rutas) or grupo_id)
        hashes = {
            str(muestras[i].get("video_sha256") or "").strip()
            for i in indices
            if str(muestras[i].get("video_sha256") or "").strip()
        }
        hash_unico = next(iter(hashes)) if len(hashes) == 1 else None
        for i in indices:
            muestra = muestras[i]
            clave = f"{muestra.get('subset')}/{muestra.get('sample_id')}/{variante_base}"
            fila = {
                "sample_id": str(muestra.get("sample_id")),
                "subset": str(muestra.get("subset")),
                "variante": variante_base,
                "class_label": str(muestra.get("class_label")),
                "label_clean": str(muestra.get("class_label")),
                "label_source": muestra.get("label_source"),
                "video_sha256": hash_unico or muestra.get("video_sha256"),
                "video_path": muestra.get("video_path"),
                "origen_id": origen_id,
                "grupo_id": grupo_id,
                "estado": "elegible",
                "motivos": [],
            }
            filas.append(fila)
            mapa_muestras[clave] = grupo_id
    filas.sort(key=lambda item: (item["subset"], item["label_clean"], item["sample_id"]))
    return {"muestras": filas}, mapa_muestras


def particionar_muestras(
    inventario: dict[str, Any],
    *,
    semilla: int,
    configuracion: dict[str, Any],
    salida: str | Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Particiona el inventario y devuelve ``(manifiesto, grupo_por_clave)``."""

    config_particiones = dict(configuracion or {})
    datos_config = {"particiones": config_particiones}
    try:
        manifiesto = particionar_inventario(
            inventario,
            semilla=int(semilla),
            config=datos_config,
            salida=salida,
        )
    except ValueError as error:
        raise ErrorEtapa(
            f"No se pudieron calcular las particiones: {error}",
            codigo="particiones_invalidas",
        ) from error
    errores = verificar_particiones(manifiesto)
    if errores:
        raise ErrorEtapa(
            "Particiones inválidas: " + "; ".join(errores),
            codigo="particiones_invalidas",
        )
    grupos = manifiesto.get("grupos", {}) or {}
    reparto: dict[str, str] = {}
    for fila in inventario.get("muestras", []):
        grupo_id = fila.get("grupo_id")
        info = grupos.get(grupo_id)
        if isinstance(info, dict) and info.get("particion") in PARTICIONES:
            clave = f"{fila.get('subset')}/{fila.get('sample_id')}"
            reparto[clave] = str(info["particion"])
    return manifiesto, reparto


def escribir_particiones_salida(ruta: str | Path, manifiesto: dict[str, Any]) -> Path:
    destino = Path(ruta)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(
        json.dumps(manifiesto, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return destino
