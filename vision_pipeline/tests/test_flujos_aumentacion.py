"""Pruebas de aumentación geométrica determinista sobre keypoints."""

from __future__ import annotations

import math

import pytest

from clasificacion_helpers import crear_secuencia
from vision_pipeline.flujos.aumentacion import (
    TECNICAS_DISPONIBLES,
    aplicar_subconjunto,
    derivar_sub_semilla,
    generar_aumentadas,
    parametros_efectivos,
    validar_tecnicas,
)


def _punto(secuencia, nombre: str):
    for cuadro in secuencia.cuadros:
        for puntos in cuadro.grupos.values():
            for punto in puntos:
                if punto.nombre == nombre:
                    return punto
    raise AssertionError(f"No existe el punto {nombre}")


def test_catalogo_de_tecnicas_y_rechazo_de_pospuestas():
    assert set(TECNICAS_DISPONIBLES) == {
        "espejado_horizontal",
        "rotacion_ligera",
        "traslacion",
        "escala",
    }
    assert validar_tecnicas(["espejado_horizontal", "escala"]) == [
        "espejado_horizontal",
        "escala",
    ]
    for pospuesta in ("rotacion_perspectiva", "rotacion_articulaciones"):
        with pytest.raises(ValueError, match="pospuesta|desconocida"):
            validar_tecnicas([pospuesta])
    with pytest.raises(ValueError, match="desconocida"):
        validar_tecnicas(["inventada"])
    with pytest.raises(ValueError, match="repetirse"):
        validar_tecnicas(["escala", "escala"])


@pytest.mark.parametrize(
    "tecnicas, parametros",
    [
        (["rotacion_ligera"], {"rotacion_ligera": {"angulo_max_grados": 15}}),
        (["rotacion_ligera"], {"rotacion_ligera": {"angulo_max_grados": 0}}),
        (["rotacion_ligera"], {"rotacion_ligera": {"angulo_max_grados": -1}}),
        (["rotacion_ligera"], {"rotacion_ligera": {"angulo_max_grados": math.nan}}),
        (["traslacion"], {"traslacion": {"max_px_x": 15.01}}),
        (["traslacion"], {"traslacion": {"max_px_y": 0}}),
        (["traslacion"], {"traslacion": {"max_px_x": -3}}),
        (["escala"], {"escala": {"factor_min": 0.84, "factor_max": 1.0}}),
        (["escala"], {"escala": {"factor_min": 1.0, "factor_max": 1.16}}),
        (["escala"], {"escala": {"factor_min": 1.1, "factor_max": 1.0}}),
        (["espejado_horizontal"], {"espejado_horizontal": {"x": 1}}),
    ],
)
def test_parametros_fuera_de_limite_se_rechazan(tecnicas, parametros):
    with pytest.raises(ValueError):
        parametros_efectivos(tecnicas, parametros)


def test_parametros_por_defecto():
    efectivos = parametros_efectivos(
        ["espejado_horizontal", "rotacion_ligera", "traslacion", "escala"]
    )
    assert efectivos["espejado_horizontal"] == {}
    assert efectivos["rotacion_ligera"]["angulo_max_grados"] == pytest.approx(14.0)
    assert efectivos["traslacion"] == {"max_px_x": 15.0, "max_px_y": 15.0}
    assert efectivos["escala"] == {"factor_min": 0.85, "factor_max": 1.15}


def test_espejado_intercambia_lados_x_y_conserva_ausentes():
    base = crear_secuencia(12, nombre="orig-esp")
    # Un punto marcado como ausente debe quedar ausente con su nombre espejado.
    base.cuadros[0].grupos["left_hand"][0] = base.cuadros[0].grupos[
        "left_hand"
    ][0].model_copy(update={"ausente": True, "presencia": 0.0})
    original_left = _punto(base, "left_shoulder")
    original_right = _punto(base, "right_shoulder")
    original_left_hand_x = base.cuadros[0].grupos["left_hand"][1].x
    original_right_hand_x = base.cuadros[0].grupos["right_hand"][1].x

    copia = aplicar_subconjunto(
        base, ["espejado_horizontal"], {}, sub_semilla=1
    )
    assert copia is not base
    nuevo_left = _punto(copia, "left_shoulder")
    nuevo_right = _punto(copia, "right_shoulder")
    # left_shoulder original pasa a right_shoulder con x invertida.
    assert nuevo_right.x == pytest.approx(1.0 - original_left.x)
    assert nuevo_left.x == pytest.approx(1.0 - original_right.x)
    # Los grupos de manos se intercambian.
    assert copia.cuadros[0].grupos["right_hand"][1].x == pytest.approx(
        1.0 - original_left_hand_x
    )
    assert copia.cuadros[0].grupos["left_hand"][1].x == pytest.approx(
        1.0 - original_right_hand_x
    )
    # Punto ausente permanece ausente (ahora con nombre right_hand_0).
    ausente = copia.cuadros[0].grupos["right_hand"][0]
    assert ausente.ausente is True
    assert ausente.presencia == 0.0
    # El original no se modifica.
    assert _punto(base, "left_shoulder").x == pytest.approx(original_left.x)


def test_rotacion_traslacion_y_escala_dentro_de_limites_y_conservan_ausentes():
    base = crear_secuencia(12, nombre="orig-geom")
    base.cuadros[0].grupos["pose"][0] = base.cuadros[0].grupos["pose"][0].model_copy(
        update={"ausente": True, "presencia": 0.0}
    )
    left = _punto(base, "left_shoulder")
    right = _punto(base, "right_shoulder")
    cx, cy = (left.x + right.x) / 2.0, (left.y + right.y) / 2.0
    for tecnica, parametros in (
        ("rotacion_ligera", {"angulo_max_grados": 14.0}),
        ("traslacion", {"max_px_x": 15.0, "max_px_y": 15.0}),
        ("escala", {"factor_min": 0.85, "factor_max": 1.15}),
    ):
        copia = aplicar_subconjunto(
            base, [tecnica], {tecnica: parametros}, sub_semilla=1234
        )
        # Todos los puntos finitos y el ausente sigue ausente.
        for cuadro in copia.cuadros:
            for puntos in cuadro.grupos.values():
                for punto in puntos:
                    assert math.isfinite(punto.x)
                    assert math.isfinite(punto.y)
        assert copia.cuadros[0].grupos["pose"][0].ausente is True
        assert copia.cuadros[0].grupos["pose"][0].presencia == 0.0
        nuevo_left = _punto(copia, "left_shoulder")
        nuevo_right = _punto(copia, "right_shoulder")
        if tecnica == "rotacion_ligera":
            # La distancia al centro de hombros se conserva con aspecto 1:1.
            antes = math.hypot(left.x - cx, left.y - cy)
            despues = math.hypot(nuevo_left.x - cx, nuevo_left.y - cy)
            assert despues == pytest.approx(antes, rel=1e-6)
            # Ángulo girado < 15 grados.
            assert abs(nuevo_left.x - left.x) < 0.2
        elif tecnica == "traslacion":
            assert abs(nuevo_left.x - left.x) <= 15.0 / 100 + 1e-9
            assert abs(nuevo_left.y - left.y) <= 15.0 / 100 + 1e-9
            # Todos los cuadros comparten el mismo desplazamiento.
            otra = _punto(copia, "left_shoulder")
            assert otra.x == pytest.approx(nuevo_left.x)
        elif tecnica == "escala":
            antes = math.hypot(left.x - cx, left.y - cy)
            despues = math.hypot(nuevo_left.x - cx, nuevo_left.y - cy)
            factor = despues / antes
            assert 0.85 - 1e-9 <= factor <= 1.15 + 1e-9


def test_generar_aumentadas_dos_tecnicas_genera_tres_en_orden():
    base = crear_secuencia(12, nombre="orig-3")
    resultado = generar_aumentadas(
        base,
        ["espejado_horizontal", "rotacion_ligera"],
        {"rotacion_ligera": {"angulo_max_grados": 10.0}},
        semilla=42,
        identidad="lexical_level/s1/uniform",
    )
    assert len(resultado) == 3
    assert [m.tecnicas for m in resultado] == [
        ("espejado_horizontal",),
        ("rotacion_ligera",),
        ("espejado_horizontal", "rotacion_ligera"),
    ]
    for muestra in resultado:
        copia = muestra.secuencia
        assert copia.secuencia_id.startswith("orig-3__aum_")
        assert copia.sample_id == base.sample_id
        assert copia.subset == base.subset
        assert copia.class_label == base.class_label
        assert copia.variante == base.variante
        assert copia.secuencia_id != base.secuencia_id
        assert copia.aumentada is True
        assert copia.secuencia_original_id == base.secuencia_id
        assert copia.tecnicas_aumentacion == list(muestra.tecnicas)


def test_cuatro_tecnicas_generan_quince_copias():
    base = crear_secuencia(10, nombre="orig-15")
    resultado = generar_aumentadas(
        base,
        ["espejado_horizontal", "rotacion_ligera", "traslacion", "escala"],
        semilla=7,
        identidad="x",
    )
    assert len(resultado) == 2**4 - 1 == 15
    assert len({m.secuencia.secuencia_id for m in resultado}) == 15


def test_determinismo_por_sub_semilla():
    base = crear_secuencia(12, nombre="orig-det")
    tecnicas = ["rotacion_ligera", "traslacion"]
    parametros = {"rotacion_ligera": {"angulo_max_grados": 12.0}}
    a = generar_aumentadas(base, tecnicas, parametros, semilla=42, identidad="id-1")
    b = generar_aumentadas(base, tecnicas, parametros, semilla=42, identidad="id-1")
    c = generar_aumentadas(base, tecnicas, parametros, semilla=43, identidad="id-1")
    for primero, segundo in zip(a, b):
        assert primero.sub_semilla == segundo.sub_semilla
        assert primero.secuencia.model_dump() == segundo.secuencia.model_dump()
    assert [m.sub_semilla for m in a] != [m.sub_semilla for m in c]
    assert derivar_sub_semilla(42, ["escala"], "id", {}) == derivar_sub_semilla(
        42, ["escala"], "id", {}
    )


def test_sin_tecnicas_no_genera_copias():
    base = crear_secuencia(10, nombre="orig-0")
    assert generar_aumentadas(base, [], {}, semilla=1, identidad="x") == []
