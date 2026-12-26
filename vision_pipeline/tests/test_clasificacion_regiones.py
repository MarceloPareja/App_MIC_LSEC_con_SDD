"""Pruebas de regiones de manos y cara sin esqueletos dibujados."""

from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
import pytest

from clasificacion_helpers import (
    CONFIG,
    InterpreteFalso,
    actualizar_metadata,
    crear_paquete_sintetico,
    crear_secuencia,
    fabrica_con_registro,
    grupos_sinteticos,
)
from vision_pipeline.clasificacion.datos import ErrorModoRegiones, ErrorPaquete
from vision_pipeline.clasificacion.inferencia import ClasificadorLocal, validar_paquete
from vision_pipeline.clasificacion.regiones import (
    VERSION_PREPROCESAMIENTO,
    recortar_regiones,
)


def _escribir_imagen(ruta: Path, arreglo: np.ndarray) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(ruta), arreglo)
    return ruta


def _secuencia_con_imagenes(
    tmp_path: Path,
    *,
    nombre: str = "regiones",
    n: int = 12,
    **kwargs,
) -> "object":
    secuencia = crear_secuencia(n, nombre=nombre, **kwargs)
    # Gradiente horizontal BGR para distinguir izquierda, cara y derecha.
    gradiente = np.tile(
        np.arange(100, dtype=np.uint8)[np.newaxis, :], (100, 1)
    )
    imagen = cv2.cvtColor(gradiente, cv2.COLOR_GRAY2BGR)
    for i, cuadro in enumerate(secuencia.cuadros):
        ruta = _escribir_imagen(
            tmp_path / "frames" / nombre / f"frame_{i:02d}.png", imagen
        )
        cuadro.imagen = str(ruta)
    secuencia.raiz_salidas = str(tmp_path)
    return secuencia


def test_recortes_alineados_forma_escala_y_mascaras(tmp_path: Path):
    secuencia = _secuencia_con_imagenes(tmp_path)
    regiones, mascara = recortar_regiones(secuencia)
    assert regiones.shape == (10, 3, 32, 32, 1)
    assert regiones.dtype == np.float32
    assert mascara.shape == (10, 3)
    assert np.all(mascara == 1.0)
    assert np.all((regiones >= 0.0) & (regiones <= 1.0))

    # Con gradiente horizontal creciente: mano izquierda < cara < mano derecha.
    medias = regiones.mean(axis=(2, 3, 4))
    assert np.all(medias[:, 0] < medias[:, 2])
    assert np.all(medias[:, 2] < medias[:, 1])
    # El paso 0 y los demás usan los mismos cuadros/imágenes (determinista).
    regiones_2, mascara_2 = recortar_regiones(secuencia)
    np.testing.assert_array_equal(regiones, regiones_2)
    np.testing.assert_array_equal(mascara, mascara_2)


def test_mano_ausente_rellena_con_ceros_y_mascara_cero(tmp_path: Path):
    secuencia = _secuencia_con_imagenes(
        tmp_path, nombre="sin-izquierda", mano_izquierda=False
    )
    regiones, mascara = recortar_regiones(secuencia)
    assert np.all(mascara[:, 0] == 0.0)
    assert np.all(regiones[:, 0] == 0.0)
    assert np.all(mascara[:, 1] == 1.0)
    assert np.all(mascara[:, 2] == 1.0)
    assert np.any(regiones[:, 1] > 0)

    # Ambas manos y cara ausentes: regiones y máscaras vacías, sin error.
    secuencia_vacia = _secuencia_con_imagenes(
        tmp_path,
        nombre="sin-todo",
        mano_izquierda=False,
        mano_derecha=False,
        cara=False,
    )
    regiones_v, mascara_v = recortar_regiones(secuencia_vacia)
    assert np.all(regiones_v == 0.0)
    assert np.all(mascara_v == 0.0)


def test_imagen_ausente_o_inexistente_rechaza_modo_regiones(tmp_path: Path):
    secuencia = _secuencia_con_imagenes(tmp_path, nombre="sin-imagen")
    secuencia.cuadros[0].imagen = None
    with pytest.raises(ErrorModoRegiones, match="imagen alineada ausente"):
        recortar_regiones(secuencia)

    secuencia = _secuencia_con_imagenes(tmp_path, nombre="ruta-rota")
    # El cuadro 4 es uno de los seleccionados por la regla temporal para N=12.
    secuencia.cuadros[4].imagen = str(tmp_path / "no-existe.png")
    with pytest.raises(ErrorModoRegiones, match="no existe la imagen alineada"):
        recortar_regiones(secuencia)

    # Archivo que no es una imagen válida.
    secuencia = _secuencia_con_imagenes(tmp_path, nombre="corrupta")
    corrupta = tmp_path / "corrupta.png"
    corrupta.write_bytes(b"no-es-imagen")
    secuencia.cuadros[0].imagen = str(corrupta)
    with pytest.raises(ErrorModoRegiones, match="no se pudo leer"):
        recortar_regiones(secuencia)


def test_imagen_sin_raiz_o_fuera_de_raiz_autorizada_se_rechaza(tmp_path: Path):
    secuencia = _secuencia_con_imagenes(tmp_path, nombre="sin-raiz")
    secuencia.raiz_salidas = None
    with pytest.raises(ErrorModoRegiones, match="raíz de salidas autorizada"):
        recortar_regiones(secuencia)

    raiz = tmp_path / "dataset_out"
    raiz.mkdir()
    secuencia = _secuencia_con_imagenes(tmp_path, nombre="ajena")
    secuencia.raiz_salidas = str(raiz)
    with pytest.raises(ErrorModoRegiones, match="fuera de la raíz autorizada"):
        recortar_regiones(secuencia)

    # Una ruta relativa que escapa de la raíz también se rechaza.
    secuencia = _secuencia_con_imagenes(tmp_path, nombre="escape-relativo")
    secuencia.raiz_salidas = str(raiz)
    secuencia.cuadros[0].imagen = "../frames/escape-relativo/frame_00.png"
    with pytest.raises(ErrorModoRegiones, match="fuera de la raíz autorizada"):
        recortar_regiones(secuencia)


def test_imagenes_renderizadas_se_rechazan(tmp_path: Path):
    secuencia = _secuencia_con_imagenes(tmp_path, nombre="render")
    secuencia.cuadros[0].renderizada = True
    with pytest.raises(ErrorModoRegiones, match="renderizadas"):
        recortar_regiones(secuencia)

    secuencia = _secuencia_con_imagenes(tmp_path, nombre="render-decl")
    secuencia.imagen_renderizada = True
    with pytest.raises(ErrorModoRegiones, match="renderizadas"):
        recortar_regiones(secuencia)


def test_secuencia_invalida_no_genera_regiones(tmp_path: Path):
    secuencia = _secuencia_con_imagenes(tmp_path, nombre="corta", n=5)
    with pytest.raises(Exception, match="insuficiente"):
        recortar_regiones(secuencia)


def test_paquete_regiones_declara_tres_entradas_y_ejecuta_ambas_firmas(tmp_path: Path):
    paquete_puntos = crear_paquete_sintetico(tmp_path / "puntos", modo="puntos")
    validado_p = validar_paquete(paquete_puntos)
    assert validado_p.paquete.modo == "puntos"
    assert [f["nombre"] for f in validado_p.paquete.firma_entrada] == ["puntos"]
    assert validado_p.paquete.regiones is None

    paquete_regiones = crear_paquete_sintetico(
        tmp_path / "regiones", modo="regiones", tamano_region=32
    )
    validado_r = validar_paquete(paquete_regiones)
    assert validado_r.paquete.modo == "regiones"
    assert [f["nombre"] for f in validado_r.paquete.firma_entrada] == [
        "puntos",
        "regiones",
        "mascara_regiones",
    ]
    assert validado_r.paquete.firma_entrada[1]["forma"] == [1, 10, 3, 32, 32, 1]
    assert validado_r.paquete.firma_entrada[2]["forma"] == [1, 10, 3]
    assert validado_r.paquete.preprocesamiento_version == "gray-pad-v1"
    assert validado_r.paquete.regiones["tamano"] == 32
    assert VERSION_PREPROCESAMIENTO == "gray-pad-v1"

    # Un paquete de regiones sin imágenes alineadas informa inválido y no invoca.
    interprete = InterpreteFalso(modo="regiones", vocabulario=["A", "B"])
    fabrica, registro = fabrica_con_registro(interprete)
    clasificador = ClasificadorLocal(paquete_regiones, fabrica_interprete=fabrica)
    resultado = clasificador.clasificar(crear_secuencia(12, nombre="sin-fotos"))
    assert resultado.estado == "invalido"
    assert resultado.glosa is None
    assert "imagen" in (resultado.motivo or "")
    assert interprete.llamadas_invoke == 0

    # Con imágenes válidas se envía la firma de regiones y se decide el estado.
    secuencia = _secuencia_con_imagenes(tmp_path, nombre="con-fotos")
    resultado_ok = clasificador.clasificar(secuencia)
    assert resultado_ok.estado == "reconocido"
    assert resultado_ok.glosa == "A"
    assert resultado_ok.confianza == pytest.approx(0.8)
    assert interprete.llamadas_invoke == 1
    assert set(interprete.tensores.keys()) == {0, 1, 2}
    regiones_enviadas = interprete.tensores[1]
    assert regiones_enviadas.shape == (1, 10, 3, 32, 32, 1)
    np.testing.assert_array_equal(interprete.tensores[2], np.ones((1, 10, 3)))

    # La firma de puntos no requiere regiones ni imágenes.
    interprete_p = InterpreteFalso(modo="puntos", vocabulario=["A", "B"])
    fabrica_p, _ = fabrica_con_registro(interprete_p)
    clasificador_p = ClasificadorLocal(paquete_puntos, fabrica_interprete=fabrica_p)
    resultado_p = clasificador_p.clasificar(crear_secuencia(12, nombre="solo-puntos"))
    assert resultado_p.estado == "reconocido"
    assert set(interprete_p.tensores.keys()) == {0}
    assert interprete_p.tensores[0].shape == (1, 10, 450)

    # Cambiar la imagen no altera el tensor de puntos, pero sí las regiones.
    secuencia_oscura = _secuencia_con_imagenes(tmp_path, nombre="oscura")
    for cuadro in secuencia_oscura.cuadros:
        cuadro.imagen = str(
            _escribir_imagen(
                tmp_path / "frames" / "oscura" / f"{cuadro.indice}.png",
                np.zeros((100, 100, 3), dtype=np.uint8),
            )
        )
    clasificador.clasificar(secuencia_oscura)
    assert not np.array_equal(interprete.tensores[1], regiones_enviadas)
    assert np.all(interprete.tensores[1] == 0.0)


def test_inferencia_de_regiones_usa_configuracion_del_paquete(tmp_path: Path):
    paquete = crear_paquete_sintetico(
        tmp_path / "regiones-paquete", modo="regiones", tamano_region=16
    )
    validado = validar_paquete(paquete)
    assert validado.paquete.regiones["tamano"] == 16

    # Configuración local distinta en tamaño, margen y orden de regiones.
    config_local = copy.deepcopy(CONFIG)
    config_local["regiones"] = {
        "nombres": ["face", "left_hand", "right_hand"],
        "tamano": 8,
        "margen": 0.9,
        "modo_color": "grayscale",
        "version_preprocesamiento": VERSION_PREPROCESAMIENTO,
    }
    interprete = InterpreteFalso(
        modo="regiones", vocabulario=["A", "B"], tamano_region=16
    )
    fabrica, _ = fabrica_con_registro(interprete)
    clasificador = ClasificadorLocal(
        paquete, fabrica_interprete=fabrica, config=config_local
    )
    secuencia = _secuencia_con_imagenes(tmp_path, nombre="paridad-paquete")
    resultado = clasificador.clasificar(secuencia)
    assert resultado.estado == "reconocido"
    enviadas = interprete.tensores[1]
    assert enviadas.shape == (1, 10, 3, 16, 16, 1)

    # Las regiones coinciden con la configuración congelada del paquete,
    # no con la configuración local del clasificador.
    esperadas, mascara_esperada = recortar_regiones(
        secuencia,
        config={**CONFIG, "regiones": dict(validado.paquete.regiones)},
    )
    np.testing.assert_allclose(enviadas[0], esperadas, atol=0)
    np.testing.assert_array_equal(interprete.tensores[2][0], mascara_esperada)


def test_paquete_regiones_rechaza_configuracion_incompatible(tmp_path: Path):
    base = copy.deepcopy(CONFIG["regiones"])
    casos = [
        {"regiones": {**base, "tamano": 0}},
        {"regiones": {**base, "tamano": True}},
        {"regiones": {**base, "margen": -0.1}},
        {"regiones": {**base, "nombres": ["left_hand", "right_hand"]}},
        {
            "regiones": {
                **base,
                "nombres": ["left_hand", "right_hand", "left_hand"],
            }
        },
        {"regiones": {**base, "modo_color": "rgb"}},
        {
            "regiones": {
                **base,
                "version_preprocesamiento": "otro-preprocesamiento",
            }
        },
        {"preprocesamiento_version": "otro-preprocesamiento"},
    ]
    for indice, cambios in enumerate(casos):
        paquete = crear_paquete_sintetico(
            tmp_path / f"incompatible-{indice}", modo="regiones"
        )
        actualizar_metadata(paquete, **cambios)
        with pytest.raises(ErrorPaquete):
            validar_paquete(paquete)
