"""Pruebas de contrato de formas, vocabulario variable y estados en ambos modos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from clasificacion_helpers import (
    DIMENSION,
    InterpreteFalso,
    crear_paquete_sintetico,
    crear_secuencia,
    fabrica_con_registro,
)
from vision_pipeline.clasificacion.datos import ErrorPaquete, Paquete, Resultado
from vision_pipeline.clasificacion.inferencia import ClasificadorLocal, validar_paquete
from vision_pipeline.clasificacion.red import crear_modelo


def test_modelo_puntos_tiene_firma_10x425_y_salida_softmax_variable():
    for clases in (2, 3, 5):
        modelo = crear_modelo(clases, modo="puntos")
        assert len(modelo.inputs) == 1
        assert tuple(modelo.inputs[0].shape) == (None, 10, DIMENSION)
        assert modelo.inputs[0].dtype == "float32"
        assert tuple(modelo.outputs[0].shape) == (None, clases)
        assert modelo.outputs[0].dtype == "float32"
        assert modelo.get_layer("probabilidades").activation.__name__ == "softmax"
        assert modelo.get_layer("dropout_entrenamiento").rate == pytest.approx(0.2)
        assert modelo.get_layer("densa_oculta").activation.__name__ == "relu"

        x = np.zeros((2, 10, DIMENSION), dtype=np.float32)
        y = modelo.predict(x, verbose=0)
        assert y.shape == (2, clases)
        np.testing.assert_allclose(y.sum(axis=1), np.ones(2), atol=1e-5)
        assert np.all(y >= 0.0)
        # El entrenamiento admite lotes de tamaño variable (1 y >1).
        assert modelo.predict(x[:1], verbose=0).shape == (1, clases)


def test_modelo_regiones_agrega_firmas_de_32x32_y_mascara():
    modelo = crear_modelo(4, modo="regiones")
    assert [tuple(entrada.shape) for entrada in modelo.inputs] == [
        (None, 10, DIMENSION),
        (None, 10, 3, 32, 32, 1),
        (None, 10, 3),
    ]
    assert tuple(modelo.outputs[0].shape) == (None, 4)
    assert modelo.get_layer("codificador_regiones") is not None
    x = {
        "puntos": np.zeros((2, 10, DIMENSION), dtype=np.float32),
        "regiones": np.zeros((2, 10, 3, 32, 32, 1), dtype=np.float32),
        "mascara_regiones": np.zeros((2, 10, 3), dtype=np.float32),
    }
    y = modelo.predict(x, verbose=0)
    assert y.shape == (2, 4)
    np.testing.assert_allclose(y.sum(axis=1), np.ones(2), atol=1e-5)
    with pytest.raises(ValueError):
        crear_modelo(1)
    with pytest.raises(ValueError):
        crear_modelo(2, modo="otro")


def test_metadatos_de_paquete_tienen_firmas_para_ambos_modos():
    for modo, entradas in [
        ("puntos", ["puntos"]),
        ("regiones", ["puntos", "regiones", "mascara_regiones"]),
    ]:
        paquete = Paquete(
            version_modelo="v1",
            modo=modo,
            vocabulario=["A", "B", "C"],
            orden_puntos={"manos_brazos": ["a"] * 48, "cara_torso": ["b"] * 37},
            umbral_confianza=0.6,
            cobertura_minima=0.5,
            sha256_modelo="0" * 64,
            firma_entrada=[{"nombre": nombre} for nombre in entradas],
        )
        assert paquete.dimension_entrada == DIMENSION
        assert paquete.pasos_temporales == 10
        assert paquete.valores_por_punto == 5
        assert paquete.contrato_version == "1.0"


@pytest.mark.parametrize("modo", ["puntos", "regiones"])
@pytest.mark.parametrize("clases", [2, 3, 5])
def test_vocabulario_variable_en_inferencia(tmp_path: Path, modo: str, clases: int):
    vocabulario = [f"G{i}" for i in range(clases)]
    paquete = crear_paquete_sintetico(
        tmp_path / f"pkg-{modo}-{clases}",
        vocabulario=vocabulario,
        modo=modo,
        umbral_confianza=0.6,
    )
    validado = validar_paquete(paquete)
    assert validado.paquete.vocabulario == vocabulario
    assert validado.paquete.firma_salida[0]["forma"] == [1, clases]

    ganador = clases - 1
    probabilidades = np.full((1, clases), 0.1 / max(1, clases - 1), dtype=np.float32)
    probabilidades[0, ganador] = 0.9
    interprete = InterpreteFalso(salida=probabilidades, modo=modo, vocabulario=vocabulario)
    fabrica, registro = fabrica_con_registro(interprete)
    clasificador = ClasificadorLocal(paquete, fabrica_interprete=fabrica)
    assert registro["creados"] == 1

    if modo == "regiones":
        # El modo regiones exige imágenes alineadas; sin ellas es inválido.
        resultado = clasificador.clasificar(crear_secuencia(12, nombre="sin-fotos"))
        assert resultado.estado == "invalido"
        assert resultado.glosa is None
        assert "imagen" in (resultado.motivo or "")
    else:
        resultado = clasificador.clasificar(crear_secuencia(12, nombre="seq"))
        assert resultado.estado == "reconocido"
        assert resultado.glosa == vocabulario[ganador]
        assert resultado.confianza == pytest.approx(0.9)
        assert resultado.version_modelo == "glosas-1"
        assert isinstance(resultado, Resultado)
        # La forma inyectada en el intérprete respeta el vocabulario declarado.
        assert interprete.tensores[0].shape == (1, 10, DIMENSION)


def test_paquete_regiones_exige_configuracion_y_firmas_completas(tmp_path: Path):
    paquete = crear_paquete_sintetico(tmp_path / "sin-regiones", modo="regiones")
    from clasificacion_helpers import actualizar_metadata

    actualizar_metadata(paquete, regiones=None)
    with pytest.raises(ErrorPaquete, match="regiones"):
        validar_paquete(paquete)

    paquete = crear_paquete_sintetico(tmp_path / "firma-incompleta", modo="regiones")
    import json

    metadata = json.loads((paquete / "metadata.json").read_text(encoding="utf-8"))
    metadata["firma_entrada"] = metadata["firma_entrada"][:1]
    actualizar_metadata(paquete, firma_entrada=metadata["firma_entrada"])
    with pytest.raises(ErrorPaquete, match="Firmas de entrada"):
        validar_paquete(paquete)


def test_estado_indeterminado_conserva_secuencia_version_y_motivo(tmp_path: Path):
    paquete = crear_paquete_sintetico(
        tmp_path / "pkg",
        vocabulario=["Uno", "Dos"],
        umbral_confianza=0.95,
    )
    interprete = InterpreteFalso(
        salida=np.array([[0.6, 0.4]], dtype=np.float32),
        vocabulario=["Uno", "Dos"],
    )
    fabrica, _ = fabrica_con_registro(interprete)
    clasificador = ClasificadorLocal(paquete, fabrica_interprete=fabrica)
    resultado = clasificador.clasificar(crear_secuencia(12, nombre="dudosa"))
    datos = resultado.model_dump()
    assert datos == {
        "secuencia_id": "dudosa",
        "estado": "indeterminado",
        "glosa": None,
        "confianza": pytest.approx(0.6),
        "cobertura": pytest.approx(1.0),
        "cobertura_por_grupo": datos["cobertura_por_grupo"],
        "motivo": datos["motivo"],
        "version_modelo": "glosas-1",
    }
    assert datos["motivo"] and "confianza_baja" in datos["motivo"]
    assert datos["cobertura_por_grupo"]["pose"] == pytest.approx(1.0)

    # Un resultado indeterminado nunca transporta glosa.
    with pytest.raises(ValueError):
        Resultado.model_validate({**datos, "glosa": "Uno"})
    # El estado inválido tampoco transporta glosa.
    with pytest.raises(ValueError):
        Resultado.model_validate(
            {
                **datos,
                "estado": "invalido",
                "glosa": "Uno",
                "motivo": "entrada inválida",
            }
        )
    # Todo estado no reconocido exige un motivo no vacío.
    for estado in ("indeterminado", "invalido"):
        for motivo in (None, "", "   "):
            with pytest.raises(ValueError, match="motivo"):
                Resultado.model_validate(
                    {
                        **datos,
                        "estado": estado,
                        "glosa": None,
                        "motivo": motivo,
                    }
                )
        valido = Resultado.model_validate(
            {**datos, "estado": estado, "glosa": None, "motivo": "evidencia insuficiente"}
        )
        assert valido.motivo == "evidencia insuficiente"
