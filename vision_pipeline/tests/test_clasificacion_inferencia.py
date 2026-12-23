"""Pruebas de validación de paquetes, estados y decisión de inferencia."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from clasificacion_helpers import (
    InterpreteFalso,
    actualizar_metadata,
    crear_paquete_sintetico,
    crear_secuencia,
    fabrica_con_registro,
)
from vision_pipeline.clasificacion.datos import (
    ErrorPaquete,
    Resultado,
    Secuencia,
    validar_resultado,
)
from vision_pipeline.clasificacion.inferencia import (
    ClasificadorLocal,
    validar_paquete,
)
from vision_pipeline.clasificacion.red import crear_modelo  # noqa: F401  (si TF está)


def _paquete(tmp_path: Path, **kwargs) -> Path:
    return crear_paquete_sintetico(tmp_path / "paquete", **kwargs)


def _clasificador(tmp_path: Path, *, salida=None, **kwargs):
    interprete = InterpreteFalso(salida=salida, vocabulario=kwargs.get("vocabulario") or ["A", "B"])
    fabrica, registro = fabrica_con_registro(interprete)
    paquete = _paquete(tmp_path, **kwargs)
    clasificador = ClasificadorLocal(paquete, fabrica_interprete=fabrica)
    return clasificador, interprete, registro, paquete


def test_reconocimiento_y_abstencion_por_confianza(tmp_path: Path):
    # salida 0.9/0.1 y umbral 0.6 -> reconocido A.
    clasificador, interprete, registro, _ = _clasificador(
        tmp_path,
        salida=np.array([[0.9, 0.1]], dtype=np.float32),
        umbral_confianza=0.6,
    )
    assert registro["creados"] == 1
    resultado = clasificador.clasificar(crear_secuencia(12, nombre="seq-reconocida"))
    assert isinstance(resultado, Resultado)
    assert resultado.estado == "reconocido"
    assert resultado.glosa == "A"
    assert resultado.confianza == pytest.approx(0.9)
    assert resultado.cobertura == pytest.approx(1.0)
    assert resultado.motivo is None
    assert resultado.version_modelo == "glosas-1"
    assert resultado.secuencia_id == "seq-reconocida"
    assert resultado.cobertura_por_grupo["face"] == pytest.approx(1.0)
    assert interprete.llamadas_invoke == 1

    # El índice de la probabilidad máxima mapea al vocabulario.
    clasificador_b, interprete_b, _, _ = _clasificador(
        tmp_path / "b",
        salida=np.array([[0.1, 0.9]], dtype=np.float32),
        umbral_confianza=0.6,
    )
    resultado_b = clasificador_b.clasificar(crear_secuencia(12, nombre="seq-b"))
    assert resultado_b.estado == "reconocido"
    assert resultado_b.glosa == "B"

    # Confianza por debajo del umbral -> indeterminado, sin glosa.
    clasificador_c, _, _, _ = _clasificador(
        tmp_path / "c",
        salida=np.array([[0.55, 0.45]], dtype=np.float32),
        umbral_confianza=0.6,
    )
    resultado_c = clasificador_c.clasificar(crear_secuencia(12, nombre="seq-c"))
    assert resultado_c.estado == "indeterminado"
    assert resultado_c.glosa is None
    assert resultado_c.confianza == pytest.approx(0.55)
    assert "confianza_baja" in (resultado_c.motivo or "")
    assert resultado_c.version_modelo == "glosas-1"


def test_cobertura_insuficiente_es_indeterminada_y_no_invoca_modelo(tmp_path: Path):
    clasificador, interprete, _, _ = _clasificador(
        tmp_path,
        salida=np.array([[0.99, 0.01]], dtype=np.float32),
        cobertura_grupos={"pose": 0.5, "face": 0.3, "manos": 0.5, "hombros": 0.5},
    )
    # Ambas manos ausentes: cobertura de manos 0 < 0.5.
    secuencia = crear_secuencia(
        12, nombre="sin-manos", mano_izquierda=False, mano_derecha=False
    )
    resultado = clasificador.clasificar(secuencia)
    assert resultado.estado == "indeterminado"
    assert resultado.glosa is None
    assert resultado.confianza is None
    assert resultado.cobertura_por_grupo["manos"] == 0.0
    assert "cobertura_insuficiente" in (resultado.motivo or "")
    assert "manos" in (resultado.motivo or "")
    assert interprete.llamadas_invoke == 0

    # Sin hombros, toda la evidencia geométrica es cero.
    sin_hombros = crear_secuencia(12, nombre="sin-hombros", hombros=False)
    resultado_sh = clasificador.clasificar(sin_hombros)
    assert resultado_sh.estado == "indeterminado"
    assert resultado_sh.glosa is None
    assert resultado_sh.cobertura == 0.0
    assert interprete.llamadas_invoke == 0

    # Cobertura global mínima configurable.
    clasificador_global, interprete_global, _, _ = _clasificador(
        tmp_path / "global",
        salida=np.array([[0.99, 0.01]], dtype=np.float32),
        cobertura_minima=0.95,
        cobertura_grupos={"pose": 0.1, "face": 0.1, "manos": 0.1, "hombros": 0.1},
    )
    resultado_global = clasificador_global.clasificar(
        crear_secuencia(12, nombre="parcial", mano_derecha=False)
    )
    assert resultado_global.estado == "indeterminado"
    assert "global" in (resultado_global.motivo or "")
    assert interprete_global.llamadas_invoke == 0


def test_entrada_invalida_no_invoca_modelo(tmp_path: Path):
    clasificador, interprete, _, _ = _clasificador(tmp_path)
    secuencia_corta = crear_secuencia(5, nombre="corta")
    resultado = clasificador.clasificar(secuencia_corta)
    assert resultado.estado == "invalido"
    assert resultado.glosa is None
    assert resultado.confianza is None
    assert resultado.motivo
    assert resultado.version_modelo == "glosas-1"
    assert resultado.secuencia_id == "corta"
    assert interprete.llamadas_invoke == 0

    secuencia = crear_secuencia(12)
    secuencia.cuadros[1].indice = secuencia.cuadros[0].indice
    resultado_dup = clasificador.clasificar(secuencia)
    assert resultado_dup.estado == "invalido"
    assert "duplicado" in (resultado_dup.motivo or "")
    assert interprete.llamadas_invoke == 0

    # Secuencia con tipo inesperado: error recuperable, no excepción no controlada.
    raro = Secuencia(secuencia_id="rara", cuadros=[])
    resultado_vacio = clasificador.clasificar(raro)
    assert resultado_vacio.estado == "invalido"


def test_paquete_se_valida_antes_de_cargar_interprete(tmp_path: Path):
    interprete = InterpreteFalso()
    fabrica, registro = fabrica_con_registro(interprete)

    # Hash del modelo alterado.
    paquete = _paquete(tmp_path / "hash")
    (paquete / "modelo.tflite").write_bytes(b"otro-modelo")
    with pytest.raises(ErrorPaquete, match="Hash del modelo"):
        ClasificadorLocal(paquete, fabrica_interprete=fabrica)
    assert registro["creados"] == 0

    # Hash conjunto de metadatos alterado.
    paquete = _paquete(tmp_path / "hash-paquete")
    metadata = json.loads((paquete / "metadata.json").read_text(encoding="utf-8"))
    metadata["umbral_confianza"] = 0.1
    (paquete / "metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    with pytest.raises(ErrorPaquete):
        ClasificadorLocal(paquete, fabrica_interprete=fabrica)
    assert registro["creados"] == 0

    # Esquema, contrato y versión de modelo incompatibles.
    for campo, valor in [
        ("esquema", "otro.esquema/9.0"),
        ("contrato_version", "2.0"),
        ("version_modelo", ""),
        ("pasos_temporales", 8),
        ("dimension_entrada", 300),
    ]:
        paquete = _paquete(tmp_path / f"campo-{campo}")
        actualizar_metadata(paquete, **{campo: valor})
        with pytest.raises(ErrorPaquete):
            ClasificadorLocal(paquete, fabrica_interprete=fabrica)
    assert registro["creados"] == 0

    # Vocabulario vacío, con duplicados o con glosas vacías.
    for indice, vocabulario in enumerate(
        [[], ["A", "A"], ["A", ""], ["A", "   "]]
    ):
        paquete = _paquete(tmp_path / f"vocab-{indice}", vocabulario=["A", "B"])
        actualizar_metadata(paquete, vocabulario=vocabulario)
        with pytest.raises(ErrorPaquete):
            ClasificadorLocal(paquete, fabrica_interprete=fabrica)
    assert registro["creados"] == 0

    # Orden de puntos incompleto, con duplicados o con claves incorrectas.
    paquete = _paquete(tmp_path / "orden")
    metadata = json.loads((paquete / "metadata.json").read_text(encoding="utf-8"))
    metadata["orden_puntos"]["manos_brazos"] = metadata["orden_puntos"][
        "manos_brazos"
    ][:47]
    actualizar_metadata(paquete, orden_puntos=metadata["orden_puntos"])
    with pytest.raises(ErrorPaquete):
        ClasificadorLocal(paquete, fabrica_interprete=fabrica)

    paquete = _paquete(tmp_path / "orden-dup")
    metadata = json.loads((paquete / "metadata.json").read_text(encoding="utf-8"))
    metadata["orden_puntos"]["cara_torso"][1] = metadata["orden_puntos"][
        "cara_torso"
    ][0]
    actualizar_metadata(paquete, orden_puntos=metadata["orden_puntos"])
    with pytest.raises(ErrorPaquete, match="duplicados"):
        ClasificadorLocal(paquete, fabrica_interprete=fabrica)

    paquete = _paquete(tmp_path / "orden-claves")
    actualizar_metadata(paquete, orden_puntos={"manos_brazos": [], "otra": []})
    with pytest.raises(ErrorPaquete):
        ClasificadorLocal(paquete, fabrica_interprete=fabrica)

    # Firmas de entrada/salida incoherentes con el contrato.
    paquete = _paquete(tmp_path / "firma")
    metadata = json.loads((paquete / "metadata.json").read_text(encoding="utf-8"))
    metadata["firma_entrada"][0]["forma"] = [1, 10, 300]
    actualizar_metadata(paquete, firma_entrada=metadata["firma_entrada"])
    with pytest.raises(ErrorPaquete):
        ClasificadorLocal(paquete, fabrica_interprete=fabrica)

    paquete = _paquete(tmp_path / "firma-salida")
    metadata = json.loads((paquete / "metadata.json").read_text(encoding="utf-8"))
    metadata["firma_salida"][0]["forma"] = [1, 5]
    actualizar_metadata(paquete, firma_salida=metadata["firma_salida"])
    with pytest.raises(ErrorPaquete):
        ClasificadorLocal(paquete, fabrica_interprete=fabrica)

    # Umbrales fuera de rango.
    for cambios in [
        {"umbral_confianza": 0.0},
        {"umbral_confianza": 1.2},
        {"cobertura_minima": -0.1},
        {"cobertura_minima_grupos": {"pose": 1.5}},
    ]:
        paquete = _paquete(tmp_path / f"umbral-{abs(hash(str(cambios))) % 10000}")
        actualizar_metadata(paquete, **cambios)
        with pytest.raises(ErrorPaquete):
            ClasificadorLocal(paquete, fabrica_interprete=fabrica)
    assert registro["creados"] == 0

    # Paquete incompleto sin metadata o sin modelo.
    vacio = tmp_path / "vacio"
    vacio.mkdir()
    with pytest.raises(ErrorPaquete, match="metadata"):
        validar_paquete(vacio)

    paquete = _paquete(tmp_path / "sin-modelo")
    (paquete / "modelo.tflite").unlink()
    with pytest.raises(ErrorPaquete):
        validar_paquete(paquete)


def test_interprete_incompatible_se_rechaza_antes_de_invoke(tmp_path: Path):
    # Forma de entrada distinta a la declarada.
    interprete = InterpreteFalso()
    interprete.entradas[0]["shape"] = [1, 10, 300]
    fabrica, _ = fabrica_con_registro(interprete)
    clasificador = ClasificadorLocal(
        _paquete(tmp_path / "a"), fabrica_interprete=fabrica
    )
    with pytest.raises(ErrorPaquete, match="Forma de entrada"):
        clasificador.clasificar(crear_secuencia(12))
    assert interprete.llamadas_invoke == 0

    # Nombre de entrada inesperado.
    interprete = InterpreteFalso()
    interprete.entradas[0]["name"] = "otra"
    fabrica, _ = fabrica_con_registro(interprete)
    clasificador = ClasificadorLocal(
        _paquete(tmp_path / "b"), fabrica_interprete=fabrica
    )
    with pytest.raises(ErrorPaquete, match="entradas"):
        clasificador.clasificar(crear_secuencia(12))

    # Tipo de entrada distinto.
    interprete = InterpreteFalso()
    interprete.entradas[0]["dtype"] = np.float64
    fabrica, _ = fabrica_con_registro(interprete)
    clasificador = ClasificadorLocal(
        _paquete(tmp_path / "c"), fabrica_interprete=fabrica
    )
    with pytest.raises(ErrorPaquete, match="Tipo de entrada"):
        clasificador.clasificar(crear_secuencia(12))

    # Salida con forma, tipo, valores no finitos o suma incorrecta.
    salidas_invalidas = [
        (np.array([[0.5, 0.5, 0.0]], dtype=np.float32), "Forma de salida"),
        (np.array([[np.nan, 0.5]], dtype=np.float32), "no finitas"),
        (np.array([[2.0, -1.0]], dtype=np.float32), "fuera de"),
        (np.array([[0.2, 0.2]], dtype=np.float32), "suman"),
    ]
    for i, (salida, mensaje) in enumerate(salidas_invalidas):
        interprete = InterpreteFalso(salida=salida)
        fabrica, _ = fabrica_con_registro(interprete)
        clasificador = ClasificadorLocal(
            _paquete(tmp_path / f"salida-{i}"), fabrica_interprete=fabrica
        )
        with pytest.raises(ErrorPaquete, match=mensaje):
            clasificador.clasificar(crear_secuencia(12))

    # Más de una salida o salida no float32.
    interprete = InterpreteFalso()
    interprete.salidas.append(dict(interprete.salidas[0]))
    fabrica, _ = fabrica_con_registro(interprete)
    clasificador = ClasificadorLocal(
        _paquete(tmp_path / "dos-salidas"), fabrica_interprete=fabrica
    )
    with pytest.raises(ErrorPaquete, match="una salida"):
        clasificador.clasificar(crear_secuencia(12))

    interprete = InterpreteFalso()
    interprete.salidas[0]["dtype"] = np.float64
    fabrica, _ = fabrica_con_registro(interprete)
    clasificador = ClasificadorLocal(
        _paquete(tmp_path / "tipo-salida"), fabrica_interprete=fabrica
    )
    with pytest.raises(ErrorPaquete, match="Tipo de salida"):
        clasificador.clasificar(crear_secuencia(12))


def test_resultado_aplica_invariantes_de_estado():
    reconocido = Resultado(
        secuencia_id="s",
        estado="reconocido",
        glosa="BADEA",
        confianza=0.9,
        version_modelo="glosas-1",
    )
    assert validar_resultado(reconocido) is reconocido
    assert validar_resultado(reconocido.model_dump()) == reconocido

    with pytest.raises(ValueError):
        Resultado(
            secuencia_id="s",
            estado="reconocido",
            glosa=None,
            version_modelo="glosas-1",
        )
    for estado in ("indeterminado", "invalido"):
        with pytest.raises(ValueError):
            Resultado(
                secuencia_id="s",
                estado=estado,
                glosa="A",
                version_modelo="glosas-1",
            )
        valido = Resultado(
            secuencia_id="s",
            estado=estado,
            glosa=None,
            motivo="motivo",
            version_modelo="glosas-1",
        )
        assert valido.glosa is None
