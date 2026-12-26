"""Pruebas de particiones 1.1: N=2, reglas, no fuga y compatibilidad 1.0."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from vision_pipeline.clasificacion.particiones import (
    PARTICIONES,
    calcular_conteos,
    particionar_inventario,
    verificar_particiones,
)

VARIANTES = ("uniform", "motion", "quality", "histogram")


def _muestra(
    grupo_id: str,
    etiqueta: str,
    *,
    subset: str = "lexical_level",
    sample_id: str | None = None,
    variante: str = "uniform",
    hash_video: str | None = None,
    origen_id: str | None = None,
    estado: str = "elegible",
) -> dict[str, Any]:
    return {
        "sample_id": sample_id or grupo_id.replace("grupo_", "s_"),
        "subset": subset,
        "variante": variante,
        "class_label": etiqueta,
        "label_raw": etiqueta,
        "label_clean": etiqueta,
        "label_source": "manifest",
        "grupo_id": grupo_id,
        "video_sha256": hash_video or f"hash-{grupo_id}",
        "origen_id": origen_id,
        "estado": estado,
        "motivos": [],
        "provenance": {},
    }


def _inventario(
    grupos_por_clase: dict[str, int],
    *,
    variantes: tuple[str, ...] = VARIANTES,
) -> dict[str, Any]:
    muestras: list[dict[str, Any]] = []
    for etiqueta, cantidad in grupos_por_clase.items():
        for i in range(cantidad):
            gid = f"grupo_{etiqueta}_{i:02d}"
            for variante in variantes:
                muestras.append(_muestra(gid, etiqueta, variante=variante))
    return {
        "esquema": "clasificacion.inventario/1.0",
        "muestras": muestras,
        "grupos": {},
        "clases": {},
        "exclusiones": [],
        "resumen": {},
    }


def _config(
    *,
    regla: str = "heredada",
    minimo_videos: int = 2,
    proporciones: dict[str, float] | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "particiones": {
            "regla": regla,
            "minimo_videos": minimo_videos,
            "semilla": 42,
            "variante_base": "uniform",
        }
    }
    if proporciones is not None:
        cfg["particiones"]["proporciones"] = proporciones
    return cfg


def test_n_uno_se_excluye_por_soporte_insuficiente():
    inventario = _inventario({"A": 4, "B": 1})
    manifiesto = particionar_inventario(inventario, semilla=42, config=_config())
    assert set(manifiesto["particiones"]) == {"A"}
    assert manifiesto["clases_excluidas"] == [
        {
            "label_clean": "B",
            "motivo": "soporte_insuficiente",
            "videos_independientes": 1,
            "minimo_requerido": 2,
        }
    ]
    assert manifiesto["esquema"] == "clasificacion.particiones/1.1"
    assert manifiesto["congelado"] is True
    assert verificar_particiones(manifiesto) == []


def test_n_dos_produce_uno_cero_uno_con_validacion_ausente():
    inventario = _inventario({"A": 2, "B": 5})
    manifiesto = particionar_inventario(inventario, semilla=42, config=_config())
    asignacion = manifiesto["particiones"]["A"]
    assert len(asignacion["entrenamiento"]) == 1
    assert asignacion["validacion"] == []
    assert len(asignacion["prueba"]) == 1
    assert manifiesto["conteos"]["A"] == {
        "videos_independientes": 2,
        "entrenamiento": 1,
        "validacion": 0,
        "prueba": 1,
    }
    assert manifiesto["validacion_ausente"] == [
        {
            "label_clean": "A",
            "motivo": "dos_videos_sin_validacion_independiente",
        }
    ]
    # B no tiene validación ausente.
    assert len(manifiesto["particiones"]["B"]["validacion"]) >= 1
    assert verificar_particiones(manifiesto) == []


def test_n_dos_no_declara_validacion_ausente_falla_verificacion():
    inventario = _inventario({"A": 2})
    manifiesto = particionar_inventario(inventario, semilla=1, config=_config())
    manipulado = copy.deepcopy(manifiesto)
    manipulado["validacion_ausente"] = []
    errores = verificar_particiones(manipulado)
    assert any("validación ausente sin declarar" in e for e in errores)


def test_regla_heredada_conserva_formula_006():
    for n, esperado in [(3, (1, 1, 1)), (4, (2, 1, 1)), (10, (6, 1, 3))]:
        conteos = calcular_conteos(n, regla="heredada")
        assert tuple(conteos[p] for p in PARTICIONES) == esperado
    inventario = _inventario({"A": 3})
    manifiesto = particionar_inventario(inventario, semilla=7, config=_config())
    assert "proporciones_aplicadas" not in manifiesto
    assert manifiesto["regla"] == "heredada"
    assert verificar_particiones(manifiesto) == []


def test_regla_proporciones_determinista_y_reproducible():
    config = _config(
        regla="proporciones",
        proporciones={"entrenamiento": 0.6, "validacion": 0.2, "prueba": 0.2},
    )
    inventario = _inventario({"A": 10, "B": 7})
    primero = particionar_inventario(inventario, semilla=123, config=config)
    segundo = particionar_inventario(inventario, semilla=123, config=config)
    assert primero == segundo
    assert primero["hash_asignaciones"] == segundo["hash_asignaciones"]
    assert primero["proporciones_aplicadas"] == {
        "entrenamiento": 0.6,
        "validacion": 0.2,
        "prueba": 0.2,
    }
    assert verificar_particiones(primero) == []
    # Cada clase conserva todos sus grupos exactamente una vez.
    for clase, asignacion in primero["particiones"].items():
        ids = [g for p in PARTICIONES for g in asignacion[p]]
        assert len(ids) == len(set(ids)) == primero["conteos"][clase][
            "videos_independientes"
        ]
        assert len(asignacion["entrenamiento"]) >= 1
        assert len(asignacion["prueba"]) >= 1
    # Cambiar semilla puede cambiar asignaciones sin invalidar la regla.
    otro = particionar_inventario(inventario, semilla=999, config=config)
    assert verificar_particiones(otro) == []
    assert (
        primero["particiones"] != otro["particiones"]
        or primero["hash_asignaciones"] == otro["hash_asignaciones"]
    )


def test_proporciones_validacion_cero_se_declara_ausente():
    config = _config(
        regla="proporciones",
        proporciones={"entrenamiento": 0.8, "validacion": 0.0, "prueba": 0.2},
    )
    manifiesto = particionar_inventario(_inventario({"A": 4}), semilla=5, config=config)
    assert manifiesto["particiones"]["A"]["validacion"] == []
    assert manifiesto["validacion_ausente"][0]["label_clean"] == "A"
    assert verificar_particiones(manifiesto) == []


def test_no_hay_fuga_por_variantes_entre_particiones():
    inventario = _inventario({"A": 8, "B": 5})
    manifiesto = particionar_inventario(inventario, semilla=42, config=_config())
    for clase, asignacion in manifiesto["particiones"].items():
        conjuntos = [set(asignacion[p]) for p in PARTICIONES]
        assert conjuntos[0].isdisjoint(conjuntos[1])
        assert conjuntos[0].isdisjoint(conjuntos[2])
        assert conjuntos[1].isdisjoint(conjuntos[2])
    # Todas las variantes de un mismo grupo quedan descritas en el mismo grupo.
    for gid, info in manifiesto["grupos"].items():
        assert info["particion"] in PARTICIONES
        assert len(info["variantes"]) == len(VARIANTES)
        for variante in info["variantes"]:
            assert variante.endswith(tuple(VARIANTES))


def test_copias_aumentadas_heredan_grupo_sin_cruzar_particiones():
    inventario = _inventario({"A": 5}, variantes=("uniform",))
    # Las copias aumentadas no se escriben como filas nuevas de inventario, pero
    # si se registraran deben permanecer en el grupo del video original.
    gid = "grupo_A_00"
    inventario["muestras"].extend(
        [
            _muestra(
                gid,
                "A",
                variante="uniform__aum_espejado_horizontal",
                sample_id="s_A_00",
            ),
            _muestra(
                gid,
                "A",
                variante="uniform__aum_rotacion_ligera",
                sample_id="s_A_00",
            ),
        ]
    )
    manifiesto = particionar_inventario(inventario, semilla=42, config=_config())
    particion = manifiesto["grupos"][gid]["particion"]
    assert gid in manifiesto["particiones"]["A"][particion]
    assert any("aum_espejado" in v for v in manifiesto["grupos"][gid]["variantes"])
    assert verificar_particiones(manifiesto) == []


def test_duplicados_por_hash_o_origen_entre_grupos_se_rechazan():
    inventario = _inventario({"A": 4}, variantes=("uniform",))
    inventario["muestras"][1]["video_sha256"] = inventario["muestras"][0][
        "video_sha256"
    ]
    with pytest.raises(ValueError, match="hash"):
        particionar_inventario(inventario, semilla=1, config=_config())

    inventario = _inventario({"A": 4}, variantes=("uniform",))
    inventario["muestras"][0]["origen_id"] = "video-original-1"
    inventario["muestras"][1]["origen_id"] = "video-original-1"
    with pytest.raises(ValueError, match="origen"):
        particionar_inventario(inventario, semilla=1, config=_config())


def test_verificar_particiones_rechaza_fugas_y_grupos_no_descritos():
    manifiesto = particionar_inventario(
        _inventario({"A": 6}, variantes=("uniform",)),
        semilla=42,
        config=_config(),
    )
    fuga = copy.deepcopy(manifiesto)
    gid = fuga["particiones"]["A"]["entrenamiento"][0]
    fuga["particiones"]["A"]["prueba"].append(gid)
    errores = verificar_particiones(fuga)
    assert any("aparece en" in e for e in errores)

    no_descrito = copy.deepcopy(manifiesto)
    no_descrito["particiones"]["A"]["prueba"].append("grupo_fantasma")
    errores = verificar_particiones(no_descrito)
    assert any("no está descrito" in e for e in errores)

    hash_compartido = copy.deepcopy(manifiesto)
    gids = list(hash_compartido["grupos"].keys())
    hash_compartido["grupos"][gids[1]]["hashes"] = list(
        hash_compartido["grupos"][gids[0]]["hashes"]
    )
    errores = verificar_particiones(hash_compartido)
    assert any("compartido entre grupos" in e for e in errores)


def test_lectura_compatible_de_manifiesto_1_0():
    inventario = _inventario({"A": 3, "B": 4}, variantes=("uniform",))
    manifiesto = particionar_inventario(inventario, semilla=42, config=_config())
    antiguo = {
        "esquema": "clasificacion.particiones/1.0",
        "semilla": manifiesto["semilla"],
        "particiones": manifiesto["particiones"],
        "grupos": manifiesto["grupos"],
        "conteos": manifiesto["conteos"],
    }
    assert verificar_particiones(antiguo) == []
