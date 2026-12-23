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


def _diez_resultados(aciertos: int = 10) -> list[dict]:
    referencias = ["A", "B", "C", "A", "B", "C", "A", "B", "C", "A"]
    casos = []
    for i, referencia in enumerate(referencias):
        if i < aciertos:
            estado, glosa = "reconocido", referencia
        else:
            estado, glosa = "indeterminado", None
        casos.append(_caso(f"prueba-{i:02d}", referencia, estado, glosa))
    return casos


def test_informe_trazable_de_diez_resultados_y_aceptacion_sc002():
    particiones = {
        "esquema": "clasificacion.particiones/1.0",
        "congelado": True,
        "particiones": {"A": {"entrenamiento": [], "validacion": [], "prueba": []}},
    }
    revision = {
        "realizada": True,
        "responsable": "revisora_lsec",
        "muestra_por_clase": 3,
        "desacuerdos": [],
    }
    informe = construir_informe(
        _diez_resultados(10),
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
    for i, trazable in enumerate(informe["resultados_trazables"]):
        assert trazable["sample_id"] == f"prueba-{i:02d}"
        assert trazable["estado"] == "reconocido"
        assert trazable["glosa"] in {"A", "B", "C"}
        assert trazable["motivo"] is None
        assert trazable["version_modelo"] == "glosas-1"
        assert trazable["confianza"] == pytest.approx(0.9)
    # Cada resultado permite identificar la glosa o el motivo de incertidumbre.
    assert all(
        t["glosa"] is not None or t["motivo"] is not None for t in informe["resultados_trazables"]
    )
    assert all(t["sample_id"] for t in informe["resultados_trazables"])
    assert any("intérpretes" in texto for texto in informe["limitaciones"])
    assert any("WER" in texto for texto in informe["limitaciones"])


def test_indeterminados_cuentan_como_error_y_umbral_de_80_por_ciento():
    # 8 aciertos de 10 = 80% exacto: cumple el límite.
    informe_80 = construir_informe(
        _diez_resultados(8),
        version_modelo="glosas-1",
        hash_paquete="abc123",
        semilla=42,
        particiones={"congelado": True},
        vocabulario=["A", "B", "C"],
        revision_humana={"realizada": True},
    )
    assert informe_80["metricas"]["accuracy"] == pytest.approx(0.8)
    assert informe_80["metricas"]["indeterminados"] == 2
    assert informe_80["metricas"]["cobertura_predicciones"] == pytest.approx(0.8)
    assert informe_80["objetivo_sc002"]["cumple_metrica"] is True
    assert informe_80["aceptable"] is True

    # 7 aciertos y 3 indeterminados = 70%: no cumple.
    informe_70 = construir_informe(
        _diez_resultados(7),
        version_modelo="glosas-1",
        hash_paquete="abc123",
        semilla=42,
        particiones={"congelado": True},
        vocabulario=["A", "B", "C"],
        revision_humana={"realizada": True},
    )
    assert informe_70["metricas"]["accuracy"] == pytest.approx(0.7)
    assert informe_70["metricas"]["indeterminados"] == 3
    assert informe_70["objetivo_sc002"]["cumple_metrica"] is False
    assert informe_70["cumple_sc002"] is False
    assert informe_70["aceptable"] is False


def test_sin_revision_particiones_prueba_o_paquete_no_es_aceptable():
    base = dict(
        resultados=_diez_resultados(10),
        version_modelo="glosas-1",
        hash_paquete="abc123",
        semilla=42,
        particiones={"congelado": True},
        vocabulario=["A", "B", "C"],
        revision_humana={
            "realizada": True,
            "muestra_por_clase": 3,
            "desacuerdos": [],
        },
    )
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

    # Los desacuerdos registrados se conservan en el informe.
    con_desacuerdo = construir_informe(
        **{
            **base,
            "revision_humana": {
                "realizada": True,
                "muestra_por_clase": 4,
                "desacuerdos": [{"sample_id": "prueba-00", "detalle": "revisar"}],
            },
        }
    )
    assert con_desacuerdo["revision_humana"]["desacuerdos"] == [
        {"sample_id": "prueba-00", "detalle": "revisar"}
    ]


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

    casos = [
        {"sample_id": "ok-1", "glosa_referencia": "A", "secuencia": crear_secuencia(12, nombre="ok-1")},
        {"sample_id": "ok-2", "glosa_referencia": "B", "secuencia": crear_secuencia(10, nombre="ok-2")},
        {"sample_id": "invalida", "glosa_referencia": "A", "secuencia": crear_secuencia(3, nombre="invalida")},
    ]
    revision = {"realizada": True, "muestra_por_clase": 2, "desacuerdos": []}
    informe = evaluar_paquete(
        paquete,
        casos,
        semilla=42,
        particiones={"congelado": True},
        revision_humana=revision,
    )
    assert registro["creados"] == 1
    # La entrada inválida se informa aparte y no entra en el denominador.
    assert len(informe["entradas_invalidas"]) == 1
    assert informe["entradas_invalidas"][0]["sample_id"] == "invalida"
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
    assert informe["aceptable"] is False
    assert informe["objetivo_sc002"]["cumple_metrica"] is False
