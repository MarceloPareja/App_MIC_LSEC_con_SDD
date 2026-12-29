"""Pruebas de exportación float32, operadores integrados y paridad Keras/TFLite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from clasificacion_helpers import CONFIG

tf = pytest.importorskip("tensorflow")

from vision_pipeline.clasificacion.exportacion import (  # noqa: E402
    convertir_a_tflite,
    exportar_paquete,
)
from vision_pipeline.clasificacion.inferencia import (  # noqa: E402
    InterpreteTFLite,
    validar_paquete,
)
from vision_pipeline.clasificacion.red import crear_modelo, obtener_unidades  # noqa: E402

UMBRALES = {
    "umbral_confianza": 0.61,
    "cobertura_minima": 0.52,
    "cobertura_minima_grupos": {
        "pose": 0.6,
        "face": 0.4,
        "manos": 0.2,
        "hombros": 0.55,
    },
}


def _inspeccionar_operadores(contenido: bytes) -> tuple[list[int], list[str]]:
    from tensorflow.lite.python import schema_py_generated as esquema

    modelo = esquema.Model.GetRootAsModel(contenido, 0)
    codigos: list[int] = []
    personalizados: list[str] = []
    for i in range(modelo.OperatorCodesLength()):
        opcode = modelo.OperatorCodes(i)
        codigos.append(int(opcode.BuiltinCode()))
        if hasattr(opcode, "CustomCode") and opcode.CustomCode():
            personalizados.append(str(opcode.CustomCode()))
    return codigos, personalizados


def _exportar(
    tmp_path: Path,
    *,
    modo: str,
    clases: int = 3,
    nombre: str = "paquete",
) -> tuple[Path, object, dict]:
    tf.keras.utils.set_random_seed(1234)
    modelo = crear_modelo(clases, CONFIG, modo=modo)
    salida = tmp_path / nombre
    metadata = exportar_paquete(
        modelo,
        [f"G{i}" for i in range(clases)],
        salida,
        modo=modo,
        config=CONFIG,
        umbrales=UMBRALES,
        version_modelo=f"modelo-{modo}-1",
    )
    return salida, modelo, metadata


def _predecir_tflite(
    ruta_paquete: Path,
    puntos: np.ndarray,
    regiones: np.ndarray | None = None,
    mascara: np.ndarray | None = None,
) -> np.ndarray:
    interprete = InterpreteTFLite(ruta_paquete / "modelo.tflite")
    entradas = {d["name"].split(":")[0].removeprefix("serving_default_"): d for d in interprete.get_input_details()}
    valores = {"puntos": puntos}
    if regiones is not None and mascara is not None:
        valores["regiones"] = regiones
        valores["mascara_regiones"] = mascara
    for nombre, valor in valores.items():
        interprete.set_tensor(entradas[nombre]["index"], np.asarray(valor, dtype=np.float32))
    interprete.invoke()
    salida = interprete.get_output_details()[0]
    return np.asarray(interprete.get_tensor(salida["index"]), dtype=np.float32)


def test_conversion_float32_sin_operadores_flex_ni_personalizados(tmp_path: Path):
    paquete, modelo, metadata = _exportar(tmp_path, modo="puntos")
    contenido = (paquete / "modelo.tflite").read_bytes()
    assert contenido[4:8] == b"TFL3"
    assert len(contenido) > 1000
    assert b"Flex" not in contenido
    codigos, personalizados = _inspeccionar_operadores(contenido)
    assert codigos
    assert personalizados == []
    # 32 es CUSTOM; no debe aparecer en un artefacto de operadores integrados.
    assert 32 not in codigos

    # Igual comprobación para la variante con codificador convolucional.
    paquete_r, _, _ = _exportar(tmp_path, modo="regiones", nombre="paquete-regiones")
    contenido_r = (paquete_r / "modelo.tflite").read_bytes()
    assert contenido_r[4:8] == b"TFL3"
    assert b"Flex" not in contenido_r
    codigos_r, personalizados_r = _inspeccionar_operadores(contenido_r)
    assert codigos_r
    assert personalizados_r == []
    assert 32 not in codigos_r

    # La conversión directa entrega bytes TFLite no vacíos y float32.
    convertido = convertir_a_tflite(crear_modelo(2, CONFIG, modo="puntos"))
    assert convertido[4:8] == b"TFL3"


def test_paquete_de_puntos_declara_firmas_hash_umbrales_y_multiplicadores(
    tmp_path: Path,
):
    tf.keras.utils.set_random_seed(99)
    modelo = crear_modelo(3, CONFIG, modo="puntos")
    salida = tmp_path / "paquete"
    metadata = exportar_paquete(
        modelo,
        ["A", "B", "C"],
        salida,
        modo="puntos",
        config=CONFIG,
        umbrales=UMBRALES,
        version_modelo="glosas-1",
    )
    assert metadata["esquema"] == "clasificacion.paquete/1.0"
    assert metadata["contrato_version"] == "1.0"
    assert metadata["modo"] == "puntos"
    assert metadata["version_modelo"] == "glosas-1"
    assert metadata["vocabulario"] == ["A", "B", "C"]
    assert metadata["pasos_temporales"] == 10
    assert metadata["valores_por_punto"] == 5
    assert metadata["dimension_entrada"] == 425
    assert metadata["umbral_confianza"] == pytest.approx(0.61)
    assert metadata["cobertura_minima"] == pytest.approx(0.52)
    assert metadata["cobertura_minima_grupos"] == UMBRALES["cobertura_minima_grupos"]
    assert metadata["firma_entrada"] == [
        {"nombre": "puntos", "forma": [1, 10, 425], "tipo": "float32"}
    ]
    assert metadata["firma_salida"] == [
        {"nombre": "probabilidades", "forma": [1, 3], "tipo": "float32"}
    ]
    assert metadata["orden_puntos"] == CONFIG["orden_puntos"]
    assert metadata["modelo"] == "modelo.tflite"
    assert metadata["preprocesamiento_version"] == "puntos-v1"
    assert metadata["regiones"] is None
    assert len(metadata["multiplicadores"]) == 10
    assert metadata["multiplicadores"] == [
        {
            "id": unidad["id"],
            "seccion": unidad["seccion"],
            "valor": unidad["multiplicador"],
        }
        for unidad in obtener_unidades(modelo)
    ]
    # El hash del archivo y el hash canónico del paquete son verificables.
    import hashlib

    assert metadata["sha256_modelo"] == hashlib.sha256(
        (salida / "modelo.tflite").read_bytes()
    ).hexdigest()
    validado = validar_paquete(salida)
    assert validado.paquete.hash_paquete == metadata["hash_paquete"]
    assert validado.paquete.umbral_confianza == pytest.approx(0.61)
    assert validado.metadatos["version_modelo"] == "glosas-1"

    # Los umbrales y el vocabulario se pueden omitir usando defaults de config.
    default = exportar_paquete(
        crear_modelo(2, CONFIG), ["A", "B"], tmp_path / "default", modo="puntos"
    )
    assert default["umbral_confianza"] == pytest.approx(0.6)
    assert default["cobertura_minima"] == pytest.approx(0.5)
    assert default["regiones"] is None


def test_paquete_de_regiones_declara_firmas_de_imagen_y_preprocesamiento(
    tmp_path: Path,
):
    paquete, _, metadata = _exportar(tmp_path, modo="regiones", clases=4)
    assert metadata["modo"] == "regiones"
    assert metadata["firma_entrada"] == [
        {"nombre": "puntos", "forma": [1, 10, 425], "tipo": "float32"},
        {"nombre": "regiones", "forma": [1, 10, 3, 32, 32, 1], "tipo": "float32"},
        {"nombre": "mascara_regiones", "forma": [1, 10, 3], "tipo": "float32"},
    ]
    assert metadata["firma_salida"] == [
        {"nombre": "probabilidades", "forma": [1, 4], "tipo": "float32"}
    ]
    assert metadata["regiones"] == CONFIG["regiones"]
    assert metadata["preprocesamiento_version"] == "gray-pad-v1"
    assert paquete.joinpath("modelo.tflite").is_file()
    validado = validar_paquete(paquete)
    assert validado.paquete.modo == "regiones"
    assert validado.paquete.vocabulario == ["G0", "G1", "G2", "G3"]


def test_paridad_keras_tflite_para_firma_de_puntos(tmp_path: Path):
    paquete, modelo, _ = _exportar(tmp_path, modo="puntos", clases=3)
    rng = np.random.default_rng(2024)
    x = rng.normal(size=(1, 10, 425)).astype(np.float32)
    # Entrada realista: primeros valores normalizados, resto máscaras 0/1.
    x[:, :, 4::5] = (rng.random((1, 10, 85)) > 0.3).astype(np.float32)
    salida_keras = modelo.predict(x, verbose=0).astype(np.float32)
    salida_tflite = _predecir_tflite(paquete, x)
    assert salida_tflite.shape == salida_keras.shape == (1, 3)
    assert salida_tflite.dtype == np.float32
    np.testing.assert_allclose(salida_keras, salida_tflite, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(salida_tflite.sum(axis=1), [1.0], atol=1e-5)

    # Paridad con un lote preparado de dos secuencias reales.
    from clasificacion_helpers import crear_secuencia
    from vision_pipeline.clasificacion.preparacion import preparar_secuencia

    secuencias = [
        preparar_secuencia(crear_secuencia(12, nombre="p1")).tensor_lote(),
        preparar_secuencia(crear_secuencia(10, nombre="p2")).tensor_lote(),
    ]
    for secuencia in secuencias:
        a = modelo.predict(secuencia, verbose=0)
        b = _predecir_tflite(paquete, secuencia)
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)


def test_paridad_keras_tflite_para_firma_de_regiones(tmp_path: Path):
    paquete, modelo, _ = _exportar(tmp_path, modo="regiones", clases=5)
    rng = np.random.default_rng(7)
    puntos = rng.normal(size=(1, 10, 425)).astype(np.float32)
    regiones = rng.random((1, 10, 3, 32, 32, 1)).astype(np.float32)
    mascara = np.ones((1, 10, 3), dtype=np.float32)
    # Región ausente con ceros y máscara cero.
    mascara[0, :, 0] = 0.0
    regiones[0, :, 0, :, :, 0] = 0.0
    salida_keras = modelo.predict(
        {
            "puntos": puntos,
            "regiones": regiones,
            "mascara_regiones": mascara,
        },
        verbose=0,
    )
    salida_tflite = _predecir_tflite(paquete, puntos, regiones, mascara)
    assert salida_tflite.shape == salida_keras.shape == (1, 5)
    np.testing.assert_allclose(salida_keras, salida_tflite, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(salida_tflite.sum(axis=1), [1.0], atol=1e-5)

    # Sin regiones, el intérprete expone las tres entradas esperadas.
    interprete = InterpreteTFLite(paquete / "modelo.tflite")
    nombres = {d["name"].split(":")[0].removeprefix("serving_default_") for d in interprete.get_input_details()}
    assert nombres == {"puntos", "regiones", "mascara_regiones"}
    assert len(interprete.get_output_details()) == 1


def test_exportacion_rechaza_vocabulario_invalido_y_fallo_de_conversion(
    tmp_path: Path,
):
    modelo = crear_modelo(2, CONFIG)
    with pytest.raises(ValueError, match="vocabulario"):
        exportar_paquete(modelo, [], tmp_path / "vacio")
    with pytest.raises(ValueError, match="vocabulario"):
        exportar_paquete(modelo, ["A", "A"], tmp_path / "duplicado")
    with pytest.raises(ValueError, match="modo"):
        exportar_paquete(modelo, ["A", "B"], tmp_path / "modo", modo="raro")

    def conversion_vacia(_modelo):
        return b""

    destino = tmp_path / "sin-modelo"
    with pytest.raises(RuntimeError, match="modelo vacío"):
        exportar_paquete(
            modelo, ["A", "B"], destino, convertir=conversion_vacia
        )
    assert not (destino / "modelo.tflite").exists()


def test_firmas_exportadas_coinciden_con_el_interprete_local(tmp_path: Path):
    for modo in ("puntos", "regiones"):
        paquete, _, metadata = _exportar(tmp_path, modo=modo, nombre=f"firma-{modo}")
        interprete = InterpreteTFLite(paquete / "modelo.tflite")
        entradas_reales = sorted(
            (
                d["name"].split(":")[0].removeprefix("serving_default_"),
                tuple(int(v) for v in d["shape"]),
                str(np.dtype(d["dtype"])),
            )
            for d in interprete.get_input_details()
        )
        entradas_meta = sorted(
            (f["nombre"], tuple(f["forma"]), f["tipo"])
            for f in metadata["firma_entrada"]
        )
        assert entradas_reales == entradas_meta
        salida = interprete.get_output_details()[0]
        assert tuple(int(v) for v in salida["shape"]) == tuple(
            metadata["firma_salida"][0]["forma"]
        )
        assert str(np.dtype(salida["dtype"])) == metadata["firma_salida"][0]["tipo"]
