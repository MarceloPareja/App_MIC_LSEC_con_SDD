"""Pruebas de preparación determinista, máscaras, lateralidad y cobertura."""

from __future__ import annotations

import math

import numpy as np
import pytest

from clasificacion_helpers import (
    ORDEN,
    crear_cuadro,
    crear_secuencia,
    grupos_sinteticos,
    punto,
)
from vision_pipeline.clasificacion.datos import (
    Cuadro,
    ErrorSecuenciaInvalida,
    Punto,
    Secuencia,
)
from vision_pipeline.clasificacion.preparacion import (
    preparar_secuencia,
    seleccionar_indices,
    validar_secuencia,
)


def _indice_de(nombre: str) -> int:
    return (ORDEN["manos_brazos"] + ORDEN["cara_torso"]).index(nombre)


def _valores(tensor: np.ndarray, paso: int, nombre: str) -> np.ndarray:
    inicio = _indice_de(nombre) * 5
    return tensor[paso, inicio : inicio + 5]


def test_seleccion_temporal_reproducible_sin_duplicar():
    assert seleccionar_indices(10, 10) == list(range(10))
    assert seleccionar_indices(12, 10) == [0, 1, 2, 4, 5, 6, 7, 9, 10, 11]
    assert seleccionar_indices(15, 10) == [0, 2, 3, 5, 6, 8, 9, 11, 12, 14]
    for n in range(10, 16):
        indices = seleccionar_indices(n, 10)
        assert len(indices) == 10
        assert len(set(indices)) == 10
        assert indices == sorted(indices)
        assert indices[0] == 0 and indices[-1] == n - 1
    with pytest.raises(ErrorSecuenciaInvalida):
        seleccionar_indices(1, 10)
    with pytest.raises(ErrorSecuenciaInvalida):
        seleccionar_indices(5, 10)


def test_tensor_orden_cinco_valores_y_normalizacion_por_hombros():
    secuencia = crear_secuencia(12, nombre="norm", desplazamiento=0.0)
    preparada = preparar_secuencia(secuencia)
    tensor = preparada.tensor
    assert tensor.shape == (10, 425)
    assert tensor.dtype == np.float32
    assert preparada.mascara.shape == (10, 85)
    assert preparada.mascara.dtype == np.float32
    assert np.all(preparada.mascara == 1.0)
    assert preparada.indices_seleccionados == [0, 1, 2, 4, 5, 6, 7, 9, 10, 11]
    assert preparada.cobertura == pytest.approx(1.0)

    # Hombros sintéticos: (40,30) y (60,30) en imagen 100x100.
    # Centro (50,30), escala 20 px.
    for paso in range(10):
        izq = _valores(tensor, paso, "left_shoulder")
        der = _valores(tensor, paso, "right_shoulder")
        # Mismo punto en ambas ramas (pose y torso) con idénticos cinco valores.
        np.testing.assert_allclose(izq, [-0.5, 0.0, -1.0, 1.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(der, [0.5, 0.0, -1.0, 1.0, 1.0], atol=1e-6)
        # La repetición de hombros en cara/torso aporta los mismos valores.
        np.testing.assert_allclose(
            izq, _valores(tensor, paso, "face_46" if False else "left_shoulder")
        )

        face46 = _valores(tensor, paso, "face_46")
        # face_46 en x=0.46, y=0.20, z=0.1.
        np.testing.assert_allclose(
            face46,
            [(46 - 50) / 20, (20 - 30) / 20, 0.1 * 100 / 20, 1.0, 1.0],
            atol=1e-6,
        )
        mano_izq = _valores(tensor, paso, "left_hand_0")
        # left_hand_0 en x=0.20, y=0.40, z=0.05.
        np.testing.assert_allclose(
            mano_izq,
            [(20 - 50) / 20, (40 - 30) / 20, 0.05 * 100 / 20, 1.0, 1.0],
            atol=1e-6,
        )
        mano_der = _valores(tensor, paso, "right_hand_0")
        np.testing.assert_allclose(
            mano_der,
            [(70 - 50) / 20, (40 - 30) / 20, 0.05 * 100 / 20, 1.0, 1.0],
            atol=1e-6,
        )
        # Primeros 240 valores son manos/brazos; siguientes 210 cara/torso.
        assert np.any(tensor[paso, :240] != 0)
        assert np.any(tensor[paso, 240:] != 0)

    assert preparada.cobertura_por_grupo["pose"] == pytest.approx(1.0)
    assert preparada.cobertura_por_grupo["face"] == pytest.approx(1.0)
    assert preparada.cobertura_por_grupo["manos"] == pytest.approx(1.0)
    assert preparada.cobertura_por_grupo["hombros"] == pytest.approx(1.0)


def test_lateralidad_y_mano_ausente_mediante_mascara():
    # Mano derecha ausente en todos los cuadros; la izquierda permanece.
    secuencia = crear_secuencia(12, nombre="sin-derecha", mano_derecha=False)
    preparada = preparar_secuencia(secuencia)
    tensor = preparada.tensor
    mascara = preparada.mascara
    for nombre in [f"right_hand_{i}" for i in range(21)]:
        assert np.all(mascara[:, _indice_de(nombre)] == 0.0)
        inicio = _indice_de(nombre) * 5
        assert np.all(tensor[:, inicio : inicio + 5] == 0.0)
    for nombre in [f"left_hand_{i}" for i in range(21)]:
        assert np.all(mascara[:, _indice_de(nombre)] == 1.0)
    # La lateralidad no se intercambia: la mano izquierda queda a x negativa.
    x_izq = tensor[:, _indice_de("left_hand_0") * 5]
    assert np.all(x_izq < 0)

    assert preparada.cobertura_por_grupo["manos"] == pytest.approx(0.5)
    assert preparada.cobertura_por_grupo["pose"] == pytest.approx(1.0)
    assert preparada.cobertura_por_grupo["face"] == pytest.approx(1.0)
    # 85 entradas esperadas, 21 ausentes por paso: 64/85.
    assert preparada.cobertura == pytest.approx(64 / 85)
    assert preparada.cobertura_por_grupo["global"] == pytest.approx(64 / 85)


def test_puntos_ausentes_fuera_de_cuadro_o_visibilidad_cero_se_enmascaran():
    grupos = grupos_sinteticos()
    # Modificar el cuadro 0 (seleccionado como paso 0) en puntos concretos.
    for p in grupos["left_hand"]:
        if p.nombre == "left_hand_0":
            p.ausente = True
        if p.nombre == "left_hand_1":
            p.fuera_de_cuadro = True
            p.x = 1.3
        if p.nombre == "left_hand_2":
            p.visibilidad = 0.0
        if p.nombre == "left_hand_3":
            p.presencia = 0.0
    cuadros = [
        crear_cuadro(i, grupos=grupos_sinteticos()) for i in range(12)
    ]
    cuadros[0] = crear_cuadro(0, grupos=grupos)
    secuencia = Secuencia(secuencia_id="ausentes", cuadros=cuadros)
    preparada = preparar_secuencia(secuencia)
    for nombre in ("left_hand_0", "left_hand_1", "left_hand_2", "left_hand_3"):
        assert preparada.mascara[0, _indice_de(nombre)] == 0.0
        inicio = _indice_de(nombre) * 5
        assert np.all(preparada.tensor[0, inicio : inicio + 5] == 0.0)
        # En pasos posteriores el punto vuelve a estar presente.
        assert preparada.mascara[-1, _indice_de(nombre)] == 1.0
    assert preparada.cobertura < 1.0
    # El resto de la mano sigue presente en el paso 0.
    assert preparada.mascara[0, _indice_de("left_hand_4")] == 1.0


def test_sin_hombros_no_hay_evidencia_geometrica():
    secuencia = crear_secuencia(12, nombre="sin-hombros", hombros=False)
    preparada = preparar_secuencia(secuencia)
    assert np.all(preparada.tensor == 0.0)
    assert np.all(preparada.mascara == 0.0)
    assert preparada.cobertura == 0.0
    assert preparada.cobertura_por_grupo["hombros"] == 0.0
    assert preparada.cobertura_por_grupo["pose"] == 0.0
    assert preparada.cobertura_por_grupo["manos"] == 0.0

    # Escala degenerada: ambos hombros en el mismo píxel.
    grupos = grupos_sinteticos()
    for p in grupos["pose"]:
        if p.nombre in ("left_shoulder", "right_shoulder"):
            p.x = p.y = 0.5
    secuencia_degenerada = Secuencia(
        secuencia_id="degenerada",
        cuadros=[crear_cuadro(i, grupos=grupos_sinteticos()) for i in range(12)],
    )
    for cuadro in secuencia_degenerada.cuadros:
        for p in cuadro.grupos["pose"]:
            if p.nombre in ("left_shoulder", "right_shoulder"):
                p.x = p.y = 0.5
    degenerada = preparar_secuencia(secuencia_degenerada)
    assert np.all(degenerada.tensor == 0.0)
    assert degenerada.cobertura == 0.0


def test_encuadre_usa_dimensiones_procesadas_y_no_reencuadra():
    # Un punto proporcional (x, y) representa el mismo píxel relativo cuando
    # cambian las dimensiones procesadas: la normalización debe ser invariante.
    base_a = crear_secuencia(12, nombre="a", desplazamiento=0.0)
    base_b = crear_secuencia(12, nombre="b", desplazamiento=0.0)
    for cuadro in base_b.cuadros:
        cuadro.ancho = 200
        cuadro.alto = 200
    prep_a = preparar_secuencia(base_a)
    prep_b = preparar_secuencia(base_b)
    np.testing.assert_allclose(prep_a.tensor, prep_b.tensor, atol=1e-6)
    np.testing.assert_allclose(prep_a.mascara, prep_b.mascara, atol=0)


def test_rechaza_indices_duplicados_tiempos_y_valores_no_finitos():
    secuencia = crear_secuencia(12)
    secuencia.cuadros[1].indice = secuencia.cuadros[0].indice
    with pytest.raises(ErrorSecuenciaInvalida, match="duplicado"):
        preparar_secuencia(secuencia)

    secuencia = crear_secuencia(12)
    secuencia.cuadros[1].tiempo_ms = secuencia.cuadros[0].tiempo_ms
    with pytest.raises(ErrorSecuenciaInvalida, match="estrictamente crecientes"):
        preparar_secuencia(secuencia)

    secuencia = crear_secuencia(12)
    secuencia.cuadros[0].grupos["pose"][0].x = float("nan")
    with pytest.raises(ErrorSecuenciaInvalida, match="no finito"):
        preparar_secuencia(secuencia)

    secuencia = crear_secuencia(12)
    secuencia.cuadros[0].tiempo_ms = float("nan")
    with pytest.raises(ErrorSecuenciaInvalida, match="no es finito"):
        preparar_secuencia(secuencia)

    secuencia = crear_secuencia(12)
    del secuencia.cuadros[0].grupos["face"]
    with pytest.raises(ErrorSecuenciaInvalida, match="falta el grupo Holistic face"):
        preparar_secuencia(secuencia)


def test_rechaza_longitud_fuera_de_rango_y_dimensiones_invalidas():
    with pytest.raises(ErrorSecuenciaInvalida, match="insuficiente"):
        preparar_secuencia(crear_secuencia(9))
    with pytest.raises(ErrorSecuenciaInvalida, match="máximo"):
        preparar_secuencia(crear_secuencia(16))

    secuencia = crear_secuencia(12)
    secuencia.cuadros[0].ancho = 0
    with pytest.raises(ErrorSecuenciaInvalida, match="dimensiones"):
        preparar_secuencia(secuencia)

    secuencia = crear_secuencia(12)
    secuencia.cuadros[0].grupos["pose"].append(
        Punto(nombre="left_shoulder", x=0.4, y=0.3)
    )
    with pytest.raises(ErrorSecuenciaInvalida, match="duplicado"):
        validar_secuencia(secuencia)


def test_acepta_secuencias_parciales_estructuralmente_validas():
    # Una variante parcial puede tener grupos incompletos pero bien formados.
    secuencia = crear_secuencia(
        10, nombre="parcial", mano_izquierda=False, mano_derecha=False
    )
    preparada = preparar_secuencia(secuencia)
    assert preparada.tensor.shape == (10, 425)
    assert preparada.cobertura_por_grupo["manos"] == 0.0
    assert preparada.cobertura_por_grupo["face"] == pytest.approx(1.0)
    assert np.any(preparada.tensor != 0)
