"""Pruebas de particiones reproducibles por grupo global y sin fugas."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from vision_pipeline.clasificacion.datos import cargar_configuracion
from vision_pipeline.clasificacion.particiones import (
    PARTICIONES,
    calcular_conteos,
    particionar_inventario,
    verificar_particiones,
)


def _muestra(
    grupo_id: str,
    etiqueta: str,
    *,
    subset: str = "lexical_level",
    sample_id: str | None = None,
    variante: str = "uniform",
    estado: str = "elegible",
) -> dict[str, Any]:
    sample_id = sample_id or grupo_id.replace("grupo_", "s_")
    return {
        "sample_id": sample_id,
        "subset": subset,
        "variante": variante,
        "class_label": etiqueta,
        "label_raw": etiqueta,
        "label_clean": etiqueta,
        "label_source": "manifest",
        "grupo_id": grupo_id,
        "video_sha256": f"hash-{grupo_id}",
        "origen_id": None,
        "estado": estado,
        "motivos": [] if estado == "elegible" else ["motivo"],
        "provenance": {},
    }


def _inventario(grupos_por_clase: dict[str, int]) -> dict[str, Any]:
    muestras: list[dict[str, Any]] = []
    for etiqueta, cantidad in grupos_por_clase.items():
        for i in range(cantidad):
            gid = f"grupo_{etiqueta}_{i:02d}"
            for variante in ("uniform", "motion", "quality", "histogram"):
                muestras.append(
                    _muestra(gid, etiqueta, variante=variante, sample_id=gid)
                )
    return {
        "esquema": "clasificacion.inventario/1.0",
        "muestras": muestras,
        "grupos": {},
        "clases": {},
        "exclusiones": [],
        "resumen": {
            "total_filas": len(muestras),
            "elegibles": sum(m["estado"] == "elegible" for m in muestras),
            "excluidas": sum(m["estado"] != "elegible" for m in muestras),
        },
    }


@pytest.mark.parametrize(
    "n, esperado",
    [
        (3, (1, 1, 1)),
        (4, (2, 1, 1)),
        (5, (3, 1, 1)),
        (6, (3, 1, 2)),
        (7, (4, 1, 2)),
        (8, (5, 1, 2)),
        (9, (6, 1, 2)),
        (10, (6, 1, 3)),
        (11, (7, 1, 3)),
        (12, (8, 1, 3)),
        (16, (10, 2, 4)),
        (20, (12, 3, 5)),
    ],
)
def test_regla_de_redondeo_del_contrato(n: int, esperado: tuple[int, int, int]):
    conteos = calcular_conteos(n)
    assert (
        conteos["entrenamiento"],
        conteos["validacion"],
        conteos["prueba"],
    ) == esperado
    assert sum(conteos.values()) == n
    assert all(valor >= 1 for valor in conteos.values())
    # Prueba = entero más cercano a N/4 con mitades hacia arriba (N=3 -> 1).
    if n == 3:
        assert conteos["prueba"] == 1
    else:
        import math

        assert conteos["prueba"] == int(math.floor(n / 4.0 + 0.5))
    desarrollo = n - conteos["prueba"]
    assert conteos["validacion"] == max(1, desarrollo // 5)
    assert conteos["entrenamiento"] == desarrollo - conteos["validacion"]


def test_menos_de_dos_videos_no_particiona():
    # 007: N=2 se admite como 1/0/1 con validación ausente declarada.
    assert calcular_conteos(2) == {
        "entrenamiento": 1,
        "validacion": 0,
        "prueba": 1,
    }
    with pytest.raises(ValueError, match="dos videos"):
        calcular_conteos(1)
    with pytest.raises(ValueError):
        calcular_conteos(0)


def test_particion_reproducible_por_grupo_y_por_clase(tmp_path: Path):
    inventario = _inventario({"A": 8, "B": 4, "C": 3, "D": 5})
    salida = tmp_path / "datos"
    manifiesto = particionar_inventario(inventario, semilla=42, salida=salida)
    assert (salida / "particiones.json").is_file()
    assert json.loads((salida / "particiones.json").read_text(encoding="utf-8")) == manifiesto
    assert manifiesto["congelado"] is True
    assert manifiesto["semilla"] == 42
    assert manifiesto["variante_base"] == "uniform"
    assert verificar_particiones(manifiesto) == []

    for etiqueta, n in {"A": 8, "B": 4, "C": 3, "D": 5}.items():
        conteos = calcular_conteos(n)
        assert manifiesto["conteos"][etiqueta] == {
            "videos_independientes": n,
            **conteos,
        }
        asignacion = manifiesto["particiones"][etiqueta]
        for particion in PARTICIONES:
            assert len(asignacion[particion]) == conteos[particion]
            assert all(gid.startswith(f"grupo_{etiqueta}_") for gid in asignacion[particion])
        # Ningún grupo se repite entre particiones ni dentro de la clase.
        todos = [
            gid for particion in PARTICIONES for gid in asignacion[particion]
        ]
        assert len(todos) == len(set(todos)) == n
        # Cada grupo describe todas sus variantes y pertenece a una sola partición.
        for particion in PARTICIONES:
            for gid in asignacion[particion]:
                grupo = manifiesto["grupos"][gid]
                assert grupo["particion"] == particion
                assert grupo["clase"] == etiqueta
                assert set(grupo["variantes"]) == {
                    f"{subset}/{gid}/uniform"
                    for subset in ("lexical_level",)
                } | {
                    f"lexical_level/{gid}/{v}"
                    for v in ("motion", "quality", "histogram")
                }
                assert grupo["hashes"] == [f"hash-{gid}"]

    # Repetir con la misma semilla produce exactamente el mismo manifiesto.
    repetido = particionar_inventario(inventario, semilla=42)
    assert repetido == manifiesto
    assert repetido["hash_asignaciones"] == manifiesto["hash_asignaciones"]

    # La unión de particiones por clase no tiene intersecciones.
    for etiqueta, asignacion in manifiesto["particiones"].items():
        conjuntos = [set(asignacion[p]) for p in PARTICIONES]
        assert conjuntos[0].isdisjoint(conjuntos[1])
        assert conjuntos[0].isdisjoint(conjuntos[2])
        assert conjuntos[1].isdisjoint(conjuntos[2])
        assert set().union(*conjuntos) == {
            gid for gid in manifiesto["grupos"] if gid.startswith(f"grupo_{etiqueta}_")
        }

    # El registro de limitaciones no usa signer_id.
    assert any("intérpretes" in texto for texto in manifiesto["limitaciones"])
    assert "signer_id" not in json.dumps(manifiesto["grupos"])


def test_clases_con_menos_de_tres_grupos_se_excluyen_con_motivo():
    inventario = _inventario({"A": 6, "B": 2})
    manifiesto = particionar_inventario(inventario, semilla=7)
    assert set(manifiesto["particiones"]) == {"A"}
    assert manifiesto["clases_excluidas"] == [
        {
            "label_clean": "B",
            "motivo": "soporte_insuficiente",
            "videos_independientes": 2,
            "minimo_requerido": 3,
        }
    ]
    assert all(
        gid.startswith("grupo_A_") for gid in manifiesto["grupos"]
    )
    assert verificar_particiones(manifiesto) == []


def test_conflicto_de_etiqueta_en_un_grupo_global_se_excluye(tmp_path: Path):
    inventario = _inventario({"A": 4, "C": 4})
    # Un mismo grupo global contiene variantes elegibles con dos etiquetas.
    conflictivo = _muestra("grupo_conflicto", "A", variante="uniform", sample_id="conf1")
    conflictivo_b = _muestra("grupo_conflicto", "B", variante="motion", sample_id="conf1")
    inventario["muestras"].extend([conflictivo, conflictivo_b])
    inventario["muestras"].append(
        _muestra("grupo_conflicto", "C", variante="quality", sample_id="conf1")
    )
    manifiesto = particionar_inventario(inventario, semilla=11)
    assert {
        "tipo": "grupo",
        "grupo_id": "grupo_conflicto",
        "motivo": "conflicto_etiquetas",
        "etiquetas": ["A", "B", "C"],
    } in manifiesto["exclusiones"]
    assert "grupo_conflicto" not in manifiesto["grupos"]
    for asignacion in manifiesto["particiones"].values():
        for ids in asignacion.values():
            assert "grupo_conflicto" not in ids
    # B solo tenía el grupo conflictivo, por lo que queda excluida por soporte.
    assert set(manifiesto["particiones"]) == {"A", "C"}
    assert {c["label_clean"] for c in manifiesto["clases_excluidas"]} == {"B"}


def test_grupos_globales_compartidos_entre_subconjuntos_no_se_separan():
    inventario = _inventario({"A": 4})
    # Variantes adicionales del mismo grupo en fruits_subset.
    for muestra in list(inventario["muestras"]):
        if muestra["sample_id"] == "grupo_A_00" and muestra["variante"] == "uniform":
            otra = copy.deepcopy(muestra)
            otra["subset"] = "fruits_subset"
            inventario["muestras"].append(otra)
    manifiesto = particionar_inventario(inventario, semilla=42)
    gid = "grupo_A_00"
    apariciones = [
        particion
        for particion in PARTICIONES
        if gid in manifiesto["particiones"]["A"][particion]
    ]
    assert len(apariciones) == 1
    grupo = manifiesto["grupos"][gid]
    assert "fruits_subset" in grupo["variantes"][0]
    assert grupo["particion"] == apariciones[0]


def test_verificador_detecta_fugas_duplicados_y_conteos_invalidos():
    inventario = _inventario({"A": 8})
    manifiesto = particionar_inventario(inventario, semilla=42)
    gid_ent = manifiesto["particiones"]["A"]["entrenamiento"][0]
    gid_val = manifiesto["particiones"]["A"]["validacion"][0]
    gid_prueba = manifiesto["particiones"]["A"]["prueba"][0]

    # Grupo en dos particiones distintas.
    modificado = copy.deepcopy(manifiesto)
    modificado["particiones"]["A"]["prueba"].append(gid_ent)
    errores = verificar_particiones(modificado)
    assert any("aparece en" in error for error in errores)

    # Grupo duplicado dentro de la misma partición.
    modificado = copy.deepcopy(manifiesto)
    modificado["particiones"]["A"]["entrenamiento"].append(gid_ent)
    assert any("duplicado" in error for error in verificar_particiones(modificado))

    # El manifiesto de grupo no coincide con la partición.
    modificado = copy.deepcopy(manifiesto)
    modificado["grupos"][gid_val]["particion"] = "prueba"
    assert any("inconsistente" in error for error in verificar_particiones(modificado))

    # Conteo incorrecto (se mueve un grupo de entrenamiento a validación).
    modificado = copy.deepcopy(manifiesto)
    modificado["particiones"]["A"]["entrenamiento"].remove(gid_ent)
    modificado["particiones"]["A"]["validacion"].append(gid_ent)
    modificado["grupos"][gid_ent]["particion"] = "validacion"
    errores = verificar_particiones(modificado)
    assert any("conteo de entrenamiento" in error for error in errores)
    assert any("conteo de validacion" in error for error in errores)

    # Grupo sin descripción en el manifiesto.
    modificado = copy.deepcopy(manifiesto)
    modificado["particiones"]["A"]["entrenamiento"].append("grupo_desconocido")
    assert any("no está descrito" in error for error in verificar_particiones(modificado))

    # El manifiesto original sigue siendo válido.
    assert verificar_particiones(manifiesto) == []
    assert gid_prueba not in manifiesto["particiones"]["A"]["entrenamiento"]


def test_verificador_y_particionador_rechazan_hash_u_origen_compartido():
    manifiesto = particionar_inventario(_inventario({"A": 8}), semilla=42)
    gid_ent = manifiesto["particiones"]["A"]["entrenamiento"][0]
    gid_ent_2 = manifiesto["particiones"]["A"]["entrenamiento"][1]
    gid_prueba = manifiesto["particiones"]["A"]["prueba"][0]

    # Mismo hash en grupos distintos de particiones distintas.
    fuga_hash = copy.deepcopy(manifiesto)
    fuga_hash["grupos"][gid_prueba]["hashes"] = list(
        manifiesto["grupos"][gid_ent]["hashes"]
    )
    errores = verificar_particiones(fuga_hash)
    assert any("hash" in error and "compartido" in error for error in errores)

    # Mismo origen en dos grupos dentro de la misma partición.
    origen_compartido = copy.deepcopy(manifiesto)
    origen_compartido["grupos"][gid_ent]["origenes"] = ["origen-comun"]
    origen_compartido["grupos"][gid_ent_2]["origenes"] = ["origen-comun"]
    errores = verificar_particiones(origen_compartido)
    assert any("origen" in error and "compartido" in error for error in errores)

    # El particionador rechaza un inventario con grupos distintos que comparten hash.
    inventario_hash = _inventario({"A": 6})
    gids = sorted({m["grupo_id"] for m in inventario_hash["muestras"]})
    for muestra in inventario_hash["muestras"]:
        if muestra["grupo_id"] in (gids[0], gids[1]):
            muestra["video_sha256"] = "hash-compartido"
    with pytest.raises(ValueError, match="compartido"):
        particionar_inventario(inventario_hash, semilla=42)

    # También rechaza grupos distintos que comparten origen verificado.
    inventario_origen = _inventario({"A": 6})
    for muestra in inventario_origen["muestras"]:
        if muestra["grupo_id"] in (gids[0], gids[1]):
            muestra["origen_id"] = "origen-compartido"
    with pytest.raises(ValueError, match="compartido"):
        particionar_inventario(inventario_origen, semilla=42)


def test_preparar_conjuntos_rechaza_manifiesto_invalido():
    from vision_pipeline.clasificacion.cli import _preparar_conjuntos
    from vision_pipeline.clasificacion.datos import ErrorEsquema

    config = cargar_configuracion()
    inventario = _inventario({"A": 8})
    valido = particionar_inventario(inventario, semilla=42)

    invalidos = [
        {**valido, "congelado": False},
        {**valido, "esquema": "otro/esquema"},
        {**valido, "semilla": 7},
        {**valido, "hash_asignaciones": "0" * 64},
    ]
    incoherente = copy.deepcopy(valido)
    gid = incoherente["particiones"]["A"]["entrenamiento"][0]
    incoherente["grupos"][gid]["particion"] = "prueba"
    invalidos.append(incoherente)

    extra = copy.deepcopy(valido)
    extra["grupos"]["grupo_extra"] = {
        "grupo_id": "grupo_extra",
        "clase": "A",
        "particion": "entrenamiento",
        "sample_ids": [],
        "variantes": [],
        "hashes": [],
        "origenes": [],
    }
    invalidos.append(extra)

    for manifiesto in invalidos:
        with pytest.raises(ErrorEsquema):
            _preparar_conjuntos(
                inventario, manifiesto, config=config, modo="puntos"
            )
