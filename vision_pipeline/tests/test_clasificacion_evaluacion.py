"""Pruebas de métricas, indeterminados, matriz de confusión e informe."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from clasificacion_helpers import (
    InterpreteFalso,
    crear_paquete_sintetico,
    crear_secuencia,
    fabrica_con_registro,
)
from vision_pipeline.clasificacion import evaluacion as modulo_evaluacion
from vision_pipeline.clasificacion.datos import Resultado
from vision_pipeline.clasificacion.evaluacion import (
    INDETERMINADO,
    calcular_metricas,
    construir_informe,
    evaluar_paquete,
)
from vision_pipeline.clasificacion.particiones import particionar_inventario


def _particiones_validas(
    vocabulario: list[str] | tuple[str, ...] = ("A", "B", "C"),
    *,
    semilla: int = 42,
) -> dict:
    # Por defecto 12/12/16 grupos producen 3/3/4 grupos de prueba (10 en total).
    cantidades = {"A": 12, "B": 12, "C": 16}
    muestras = []
    for clase in vocabulario:
        for i in range(cantidades.get(clase, 12)):
            gid = f"grupo_{clase}_{i:02d}"
            muestras.append(
                {
                    "sample_id": f"s_{clase}_{i:02d}",
                    "subset": "lexical_level",
                    "variante": "uniform",
                    "class_label": clase,
                    "label_raw": clase,
                    "label_clean": clase,
                    "label_source": "manifest",
                    "grupo_id": gid,
                    "video_sha256": f"sha-{clase}-{i:02d}",
                    "estado": "elegible",
                }
            )
    return particionar_inventario({"muestras": muestras}, semilla=semilla)


def test_metricas_por_clase_macro_ponderado_y_matriz_con_indeterminados():
    vocabulario = ["A", "B", "C"]
    y_true = ["A", "A", "B", "B", "C", "C"]
    y_pred = ["A", "B", "B", None, "C", "C"]
    metricas = calcular_metricas(y_true, y_pred, vocabulario)

    assert metricas["total"] == 6
    assert metricas["indeterminados"] == 1
    assert metricas["accuracy"] == pytest.approx(4 / 6)
    assert metricas["exactitud"] == pytest.approx(4 / 6)
    assert metricas["cobertura_predicciones"] == pytest.approx(5 / 6)
    assert metricas["soporte"] == {"A": 2, "B": 2, "C": 2}

    assert metricas["precision_por_clase"] == pytest.approx(
        {"A": 1.0, "B": 0.5, "C": 1.0}
    )
    assert metricas["recall_por_clase"] == pytest.approx(
        {"A": 0.5, "B": 0.5, "C": 1.0}
    )
    assert metricas["f1_por_clase"] == pytest.approx(
        {"A": 2 / 3, "B": 0.5, "C": 1.0}
    )
    assert metricas["macro"]["precision"] == pytest.approx((1.0 + 0.5 + 1.0) / 3)
    assert metricas["macro"]["recall"] == pytest.approx((0.5 + 0.5 + 1.0) / 3)
    assert metricas["macro"]["f1"] == pytest.approx((2 / 3 + 0.5 + 1.0) / 3)
    assert metricas["ponderado"] == metricas["macro"]

    matriz = metricas["matriz_confusion"]
    assert matriz["filas"] == ["A", "B", "C"]
    assert matriz["columnas"] == ["A", "B", "C", INDETERMINADO]
    assert matriz["matriz"] == [
        [1, 1, 0, 0],
        [0, 1, 0, 1],
        [0, 0, 2, 0],
    ]
    # La columna de indeterminados conserva las abstenciones como errores.
    assert sum(fila[3] for fila in matriz["matriz"]) == 1
    assert sum(fila[3] for fila in matriz["matriz"]) == metricas["indeterminados"]


def test_divisiones_sin_denominador_valen_cero_y_soporte_se_registra():
    metricas = calcular_metricas(["A"], ["A"], ["A", "B"])
    assert metricas["accuracy"] == pytest.approx(1.0)
    assert metricas["soporte"] == {"A": 1, "B": 0}
    assert metricas["precision_por_clase"] == {"A": 1.0, "B": 0.0}
    assert metricas["recall_por_clase"] == {"A": 1.0, "B": 0.0}
    assert metricas["f1_por_clase"] == {"A": 1.0, "B": 0.0}
    assert metricas["macro"]["f1"] == pytest.approx(0.5)
    assert metricas["ponderado"]["f1"] == pytest.approx(1.0)

    # Sin predicciones correctas ni positivas, todo vale cero.
    metricas_vacias = calcular_metricas(["B"], [None], ["A", "B"])
    assert metricas_vacias["accuracy"] == 0.0
    assert metricas_vacias["f1_por_clase"] == {"A": 0.0, "B": 0.0}
    assert metricas_vacias["indeterminados"] == 1
    assert metricas_vacias["cobertura_predicciones"] == 0.0

    vacio = calcular_metricas([], [], ["A"])
    assert vacio["accuracy"] == 0.0
    assert vacio["total"] == 0


def test_metricas_rechazan_vocabulario_y_etiquetas_invalidas():
    with pytest.raises(ValueError, match="longitud"):
        calcular_metricas(["A"], ["A", "A"], ["A"])
    with pytest.raises(ValueError, match="vocabulario"):
        calcular_metricas(["A"], ["A"], [])
    with pytest.raises(ValueError, match="vocabulario"):
        calcular_metricas(["A"], ["A"], ["A", "A"])
    with pytest.raises(ValueError, match="referencia"):
        calcular_metricas(["X"], ["A"], ["A"])
    with pytest.raises(ValueError, match="Predicción"):
        calcular_metricas(["A"], ["X"], ["A"])


def _caso(sample_id: str, referencia: str, estado: str, glosa: str | None) -> dict:
    return {
        "sample_id": sample_id,
        "glosa_referencia": referencia,
        "video_path": f"videos/{sample_id}.mp4",
        "video_sha256": f"sha-{sample_id}",
        "subset": "lexical_level",
        "variante": "uniform",
        "origen_id": f"origen-{sample_id}",
        "resultado": Resultado(
            secuencia_id=sample_id,
            estado=estado,
            glosa=glosa,
            confianza=0.9 if glosa else None,
            cobertura=0.8,
            cobertura_por_grupo={"pose": 0.8, "face": 0.8, "manos": 0.8, "hombros": 1.0},
            motivo=None if glosa else "confianza_baja",
            version_modelo="glosas-1",
        ),
    }


def _casos_prueba(particiones: dict, aciertos: int = 10) -> list[dict]:
    asignaciones = particiones["particiones"]
    grupos = particiones["grupos"]
    items: list[tuple[str, str]] = []
    for clase in sorted(asignaciones):
        for gid in asignaciones[clase]["prueba"]:
            for sample_id in grupos[gid]["sample_ids"]:
                items.append((clase, sample_id))
    casos = []
    for i, (referencia, sample_id) in enumerate(items):
        if i < aciertos:
            estado, glosa = "reconocido", referencia
        else:
            estado, glosa = "indeterminado", None
        caso = _caso(sample_id, referencia, estado, glosa)
        caso["subset"] = "lexical_level"
        casos.append(caso)
    return casos


def test_informe_trazable_de_diez_resultados_y_aceptacion_sc002():
    particiones = _particiones_validas()
    casos = _casos_prueba(particiones, 10)
    assert len(casos) == 10
    revision = {
        "realizada": True,
        "responsable": "revisora_lsec",
        "muestra_por_clase": 3,
        "desacuerdos": [],
    }
    informe = construir_informe(
        casos,
        version_modelo="glosas-1",
        hash_paquete="abc123",
        semilla=42,
        particiones=particiones,
        vocabulario=["A", "B", "C"],
        revision_humana=revision,
        exclusiones=[{"sample_id": "excluido", "motivos": ["hash_inconsistente"]}],
        cobertura_clases={"A": {"videos_independientes": 3}},
        condiciones_ejecucion={"equipo": "CPU local", "calentamiento": 3},
        entradas_invalidas=[{"sample_id": "invalida", "motivo": "3 cuadros"}],
    )
    assert informe["esquema"] == "clasificacion.informe_evaluacion/1.0"
    assert informe["version_modelo"] == "glosas-1"
    assert informe["hash_paquete"] == "abc123"
    assert informe["semilla"] == 42
    assert informe["vocabulario"] == ["A", "B", "C"]
    assert informe["metricas"]["accuracy"] == pytest.approx(1.0)
    assert informe["metricas"]["indeterminados"] == 0
    assert informe["objetivo_sc002"]["exactitud_minima"] == pytest.approx(0.8)
    assert informe["objetivo_sc002"]["cumple_metrica"] is True
    assert informe["cumple_sc002"] is True
    assert informe["aceptable"] is True
    assert informe["bloqueos"] == []
    assert informe["wer"] is None
    assert informe["exclusiones"] == [
        {"sample_id": "excluido", "motivos": ["hash_inconsistente"]}
    ]
    assert informe["entradas_invalidas"] == [
        {"sample_id": "invalida", "motivo": "3 cuadros"}
    ]
    assert informe["revision_humana"]["realizada"] is True
    assert informe["revision_humana"]["muestra_por_clase"] == 3
    assert informe["condiciones_ejecucion"]["equipo"] == "CPU local"
    assert len(informe["resultados_trazables"]) == 10
    for caso, trazable in zip(casos, informe["resultados_trazables"]):
        assert trazable["sample_id"] == caso["sample_id"]
        assert trazable["estado"] == "reconocido"
        assert trazable["glosa"] in {"A", "B", "C"}
        assert trazable["motivo"] is None
        assert trazable["version_modelo"] == "glosas-1"
        assert trazable["confianza"] == pytest.approx(0.9)
        assert trazable["video_path"] == caso["video_path"]
        assert trazable["video_sha256"] == caso["video_sha256"]
        assert trazable["subset"] == "lexical_level"
        assert trazable["variante"] == "uniform"
        assert trazable["origen_id"] == caso["origen_id"]
    # Cada resultado permite identificar la glosa o el motivo de incertidumbre.
    assert all(
        t["glosa"] is not None or t["motivo"] is not None for t in informe["resultados_trazables"]
    )
    assert all(t["sample_id"] for t in informe["resultados_trazables"])
    assert any("intérpretes" in texto for texto in informe["limitaciones"])
    assert any("WER" in texto for texto in informe["limitaciones"])


def test_indeterminados_cuentan_como_error_y_umbral_de_80_por_ciento():
    particiones = _particiones_validas()
    revision = {"realizada": True, "muestra_por_clase": 3, "desacuerdos": []}
    # 8 aciertos de 10 = 80% exacto: cumple el límite.
    informe_80 = construir_informe(
        _casos_prueba(particiones, 8),
        version_modelo="glosas-1",
        hash_paquete="abc123",
        semilla=42,
        particiones=particiones,
        vocabulario=["A", "B", "C"],
        revision_humana=revision,
    )
    assert informe_80["metricas"]["accuracy"] == pytest.approx(0.8)
    assert informe_80["metricas"]["indeterminados"] == 2
    assert informe_80["metricas"]["cobertura_predicciones"] == pytest.approx(0.8)
    assert informe_80["objetivo_sc002"]["cumple_metrica"] is True
    assert informe_80["bloqueos"] == []
    assert informe_80["aceptable"] is True

    # 7 aciertos y 3 indeterminados = 70%: no cumple.
    informe_70 = construir_informe(
        _casos_prueba(particiones, 7),
        version_modelo="glosas-1",
        hash_paquete="abc123",
        semilla=42,
        particiones=particiones,
        vocabulario=["A", "B", "C"],
        revision_humana=revision,
    )
    assert informe_70["metricas"]["accuracy"] == pytest.approx(0.7)
    assert informe_70["metricas"]["indeterminados"] == 3
    assert informe_70["objetivo_sc002"]["cumple_metrica"] is False
    # La exactitud es línea base no bloqueante: sin bloqueos operativos la
    # ejecución sigue siendo aceptable aunque no alcance la referencia 0.80.
    assert informe_70["cumple_sc002"] is True
    assert informe_70["aceptable"] is True


def test_sin_revision_particiones_prueba_o_paquete_no_es_aceptable():
    particiones = _particiones_validas()
    base = dict(
        resultados=_casos_prueba(particiones, 10),
        version_modelo="glosas-1",
        hash_paquete="abc123",
        semilla=42,
        particiones=particiones,
        vocabulario=["A", "B", "C"],
        revision_humana={
            "realizada": True,
            "muestra_por_clase": 3,
            "desacuerdos": [],
        },
    )
    assert construir_informe(**base)["bloqueos"] == []

    sin_revision = construir_informe(
        **{**base, "revision_humana": {"realizada": False}}
    )
    assert "revision_humana_pendiente" in sin_revision["bloqueos"]
    assert sin_revision["metricas"]["accuracy"] == pytest.approx(1.0)
    assert sin_revision["cumple_sc002"] is False
    assert sin_revision["aceptable"] is False

    sin_particiones = construir_informe(**{**base, "particiones": None})
    assert "particiones_pendientes" in sin_particiones["bloqueos"]
    assert sin_particiones["aceptable"] is False

    sin_resultados = construir_informe(**{**base, "resultados": []})
    assert "prueba_vacia" in sin_resultados["bloqueos"]
    assert sin_resultados["aceptable"] is False

    sin_hash = construir_informe(**{**base, "hash_paquete": None})
    assert "paquete_no_verificado" in sin_hash["bloqueos"]
    assert sin_hash["aceptable"] is False

    # Los desacuerdos resueltos se conservan y no bloquean.
    con_desacuerdo = construir_informe(
        **{
            **base,
            "revision_humana": {
                "realizada": True,
                "muestra_por_clase": 4,
                "desacuerdos": [
                    {
                        "sample_id": "prueba-00",
                        "detalle": "revisar",
                        "resuelto": True,
                        "resolucion": "etiqueta confirmada",
                    }
                ],
            },
        }
    )
    assert con_desacuerdo["bloqueos"] == []
    assert con_desacuerdo["revision_humana"]["desacuerdos"] == [
        {
            "sample_id": "prueba-00",
            "detalle": "revisar",
            "resuelto": True,
            "resolucion": "etiqueta confirmada",
        }
    ]


def test_revision_humana_exige_muestra_positiva_por_clase_y_desacuerdos_resueltos():
    particiones = _particiones_validas()
    base = dict(
        resultados=_casos_prueba(particiones, 10),
        version_modelo="glosas-1",
        hash_paquete="abc123",
        semilla=42,
        particiones=particiones,
        vocabulario=["A", "B", "C"],
    )
    # Solo "realizada" no basta.
    sin_muestra = construir_informe(
        **{**base, "revision_humana": {"realizada": True}}
    )
    assert "revision_humana_muestra_insuficiente" in sin_muestra["bloqueos"]
    assert "revision_humana_desacuerdos_invalidos" in sin_muestra["bloqueos"]
    assert sin_muestra["aceptable"] is False

    for muestra_invalida in (
        0,
        -1,
        True,
        {"A": 2, "B": 2},
        {"A": 2, "B": 0, "C": 1},
    ):
        informe = construir_informe(
            **{
                **base,
                "revision_humana": {
                    "realizada": True,
                    "muestra_por_clase": muestra_invalida,
                    "desacuerdos": [],
                },
            }
        )
        assert "revision_humana_muestra_insuficiente" in informe["bloqueos"]
        assert informe["cumple_sc002"] is False
        assert informe["aceptable"] is False

    # Mapa positivo por clase es suficiente.
    por_clase = construir_informe(
        **{
            **base,
            "revision_humana": {
                "realizada": True,
                "muestra_por_clase": {"A": 1, "B": 2, "C": 1},
                "desacuerdos": [],
            },
        }
    )
    assert por_clase["bloqueos"] == []

    desacuerdo_sin_resolver = construir_informe(
        **{
            **base,
            "revision_humana": {
                "realizada": True,
                "muestra_por_clase": 3,
                "desacuerdos": [
                    {"sample_id": "prueba-00", "detalle": "revisar"}
                ],
            },
        }
    )
    assert "revision_humana_desacuerdos_sin_resolver" in desacuerdo_sin_resolver[
        "bloqueos"
    ]
    assert desacuerdo_sin_resolver["aceptable"] is False

    for desacuerdo in (
        {"sample_id": "prueba-00", "estado": "resuelto"},
        {"sample_id": "prueba-00", "estado": "excluido"},
        {"sample_id": "prueba-00", "excluido": True},
    ):
        informe = construir_informe(
            **{
                **base,
                "revision_humana": {
                    "realizada": True,
                    "muestra_por_clase": 3,
                    "desacuerdos": [desacuerdo],
                },
            }
        )
        assert informe["bloqueos"] == []


def test_particiones_deben_estar_congeladas_y_verificadas():
    validas = _particiones_validas()
    base = dict(
        resultados=_casos_prueba(validas, 10),
        version_modelo="glosas-1",
        hash_paquete="abc123",
        semilla=42,
        particiones=validas,
        vocabulario=["A", "B", "C"],
        revision_humana={
            "realizada": True,
            "muestra_por_clase": 3,
            "desacuerdos": [],
        },
    )
    assert construir_informe(**base)["bloqueos"] == []

    # Manifiesto mínimo sin congelar, semilla, hash ni grupos descritos.
    incompleto = construir_informe(
        **{**base, "particiones": {"congelado": True}}
    )
    assert "particiones_esquema_invalido" in incompleto["bloqueos"]
    assert "particiones_semilla_inconsistente" in incompleto["bloqueos"]
    assert "particiones_hash_inconsistente" in incompleto["bloqueos"]
    assert any(
        b.startswith("particiones_invalidas") for b in incompleto["bloqueos"]
    )
    assert incompleto["aceptable"] is False

    sin_congelar = construir_informe(
        **{**base, "particiones": {**validas, "congelado": False}}
    )
    assert "particiones_no_congeladas" in sin_congelar["bloqueos"]
    assert sin_congelar["aceptable"] is False

    semilla_distinta = construir_informe(
        **{**base, "semilla": 7}
    )
    assert "particiones_semilla_inconsistente" in semilla_distinta["bloqueos"]
    assert semilla_distinta["aceptable"] is False

    import copy

    particiones_fuga = copy.deepcopy(validas)
    gid = particiones_fuga["particiones"]["A"]["prueba"][0]
    particiones_fuga["particiones"]["A"]["validacion"][0] = gid
    manipulado = construir_informe(
        **{**base, "particiones": particiones_fuga}
    )
    assert "particiones_hash_inconsistente" in manipulado["bloqueos"]
    assert any(
        b.startswith("particiones_invalidas") for b in manipulado["bloqueos"]
    )
    assert manipulado["aceptable"] is False


def test_evaluar_paquete_separa_invalidas_y_conserva_trazabilidad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    paquete = crear_paquete_sintetico(
        tmp_path / "paquete", vocabulario=["A", "B"], version_modelo="glosas-1"
    )
    # Se sustituye el cargador por uno con intérprete simulado para aislar la
    # contabilidad de la evaluación del intérprete TFLite real.
    interprete = InterpreteFalso(
        salida=np.array([[0.85, 0.15]], dtype=np.float32),
        vocabulario=["A", "B"],
    )
    fabrica, registro = fabrica_con_registro(interprete)
    original = modulo_evaluacion.ClasificadorLocal

    def cargador(ruta_paquete, config=None):
        return original(ruta_paquete, fabrica_interprete=fabrica, config=config)

    monkeypatch.setattr(modulo_evaluacion, "ClasificadorLocal", cargador)

    origen_1 = {
        "video_path": "videos/ok-1.mp4",
        "video_sha256": "sha-ok-1",
        "subset": "lexical_level",
        "variante": "uniform",
        "origen_id": "origen-ok-1",
    }
    origen_2 = {
        "video_path": "videos/ok-2.mp4",
        "video_sha256": "sha-ok-2",
        "subset": "fruits_subset",
        "variante": "uniform",
        "origen_id": "origen-ok-2",
    }
    casos = [
        {
            "sample_id": "ok-1",
            "glosa_referencia": "A",
            "secuencia": crear_secuencia(12, nombre="ok-1"),
            **origen_1,
        },
        {
            "sample_id": "ok-2",
            "glosa_referencia": "B",
            "secuencia": crear_secuencia(10, nombre="ok-2"),
            **origen_2,
        },
        {
            "sample_id": "invalida",
            "glosa_referencia": "A",
            "video_path": "videos/invalida.mp4",
            "video_sha256": "sha-invalida",
            "subset": "lexical_level",
            "variante": "uniform",
            "origen_id": "origen-invalida",
            "secuencia": crear_secuencia(3, nombre="invalida"),
        },
    ]
    revision = {"realizada": True, "muestra_por_clase": 2, "desacuerdos": []}
    informe = evaluar_paquete(
        paquete,
        casos,
        semilla=42,
        particiones=_particiones_validas(["A", "B"]),
        revision_humana=revision,
    )
    assert registro["creados"] == 1
    # La entrada inválida se informa aparte y no entra en el denominador.
    assert len(informe["entradas_invalidas"]) == 1
    assert informe["entradas_invalidas"][0]["sample_id"] == "invalida"
    assert informe["entradas_invalidas"][0]["video_path"] == "videos/invalida.mp4"
    assert "insuficiente" in informe["entradas_invalidas"][0]["motivo"]
    assert informe["metricas"]["total"] == 2
    # Predicciones: A correcta, B incorrecta (se predice A) -> 50%.
    assert informe["metricas"]["accuracy"] == pytest.approx(0.5)
    assert informe["metricas"]["por_clase"]["A"]["tp"] == 1
    assert informe["metricas"]["por_clase"]["B"]["fn"] == 1
    assert informe["version_modelo"] == "glosas-1"
    assert informe["hash_paquete"]
    assert informe["semilla"] == 42
    assert [t["sample_id"] for t in informe["resultados_trazables"]] == ["ok-1", "ok-2"]
    assert informe["resultados_trazables"][0]["video_path"] == "videos/ok-1.mp4"
    assert informe["resultados_trazables"][0]["video_sha256"] == "sha-ok-1"
    assert informe["resultados_trazables"][0]["subset"] == "lexical_level"
    assert informe["resultados_trazables"][0]["variante"] == "uniform"
    assert informe["resultados_trazables"][0]["origen_id"] == "origen-ok-1"
    assert informe["resultados_trazables"][1]["video_path"] == "videos/ok-2.mp4"
    assert informe["resultados_trazables"][1]["subset"] == "fruits_subset"
    assert informe["resultados_trazables"][1]["origen_id"] == "origen-ok-2"
    assert informe["aceptable"] is False
    assert informe["objetivo_sc002"]["cumple_metrica"] is False


def test_informe_bloquea_fuga_de_hash_entre_grupos_con_hash_recalculado():
    import copy

    from vision_pipeline.clasificacion.particiones import calcular_hash_asignaciones

    particiones = _particiones_validas()
    casos = _casos_prueba(particiones, 10)
    gid_ent = particiones["particiones"]["A"]["entrenamiento"][0]
    gid_prueba = particiones["particiones"]["A"]["prueba"][0]
    fuga = copy.deepcopy(particiones)
    fuga["grupos"][gid_prueba]["hashes"] = list(
        particiones["grupos"][gid_ent]["hashes"]
    )
    fuga["hash_asignaciones"] = calcular_hash_asignaciones(fuga["particiones"])
    informe = construir_informe(
        casos,
        version_modelo="glosas-1",
        hash_paquete="abc123",
        semilla=42,
        particiones=fuga,
        vocabulario=["A", "B", "C"],
        revision_humana={"realizada": True, "muestra_por_clase": 3, "desacuerdos": []},
    )
    assert any(
        b.startswith("particiones_invalidas") and "compartido" in b
        for b in informe["bloqueos"]
    )
    assert informe["aceptable"] is False


def test_informe_bloquea_muestras_de_entrenamiento_inventadas_o_prueba_incompleta():
    particiones = _particiones_validas()
    casos_prueba = _casos_prueba(particiones, 10)
    base = dict(
        version_modelo="glosas-1",
        hash_paquete="abc123",
        semilla=42,
        particiones=particiones,
        vocabulario=["A", "B", "C"],
        revision_humana={"realizada": True, "muestra_por_clase": 3, "desacuerdos": []},
    )
    gid_ent = particiones["particiones"]["A"]["entrenamiento"][0]
    sample_ent = particiones["grupos"][gid_ent]["sample_ids"][0]
    con_entrenamiento = list(casos_prueba) + [
        _caso(sample_ent, "A", "reconocido", "A")
    ]
    informe_ent = construir_informe(con_entrenamiento, **base)
    assert any(
        b.startswith("fuga_particion") and sample_ent in b
        for b in informe_ent["bloqueos"]
    )
    assert informe_ent["aceptable"] is False

    inventado = list(casos_prueba) + [_caso("inventado-99", "A", "reconocido", "A")]
    informe_inv = construir_informe(inventado, **base)
    assert any(
        b.startswith("muestra_fuera_de_prueba") and "inventado-99" in b
        for b in informe_inv["bloqueos"]
    )
    assert informe_inv["aceptable"] is False

    informe_incompleto = construir_informe(casos_prueba[:-1], **base)
    assert any(
        b.startswith("prueba_incompleta") for b in informe_incompleto["bloqueos"]
    )
    assert informe_incompleto["aceptable"] is False

    informe_otra_particion = construir_informe(
        casos_prueba, **{**base, "particion_evaluada": "entrenamiento"}
    )
    assert any(
        b.startswith("particion_no_reservada")
        for b in informe_otra_particion["bloqueos"]
    )
    assert informe_otra_particion["aceptable"] is False
