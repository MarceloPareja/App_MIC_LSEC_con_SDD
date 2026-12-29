"""Pruebas de cobertura 324/324, normalización y validación del diccionario (T005)."""

from __future__ import annotations

import pytest

from generador_oraciones.diccionario import (
    DiccionarioGlosas,
    cargar_diccionario,
    normalizar_glosa,
)

FRUTAS_ESPERADAS = {
    "badea",
    "capuli",
    "cana",
    "ciruela",
    "coco",
    "guaba",
    "limon",
    "mango",
    "naranjilla",
    "orito",
    "sandia",
    "taxo",
    "tomate_de_arbol",
    "toronja",
    "tuna",
    "uvilla",
}

MUESTRA_LEXICAL_ESPERADA = {
    "abajo",
    "actuar_agente",
    "ah_claro",
    "alguien_uno",
    "audicion_persona",
    "audiologia_agente",
    "auto_agente",
    "barato_1h_mas",
    "cada_uno_uno",
    "cara_mismo",
    "chica_amiga",
    "comprar",
    "cuatro_dolares",
    "d",
    "despues_de_la_escuela",
    "el_ano_pasado",
    "encendido_encendido",
    "engorgar",
    "escuchar_1h_rumble",
    "escuchar_ruido",
    "esta_bien",
    "hace_mucho_tiempo",
    "incluirinvolucrar",
    "interpret_agente",
    "la_proxima_semana",
    "limon",
    "madre_padre",
    "manzana",
    "nivel_a_arriba",
    "no_bueno",
    "no_debe",
    "no_preocuparse",
    "no_saber_nada",
    "nueces_mantequilla",
    "por_que",
    "por_supuesto",
    "todos_los_anos_hs",
    "vamos",
}


def test_diccionario_cubre_324_glosas_unicas() -> None:
    diccionario = cargar_diccionario()
    assert len(diccionario) == 324

    sub_lexical = [e for e in diccionario.entradas if "lexical_level" in e.subconjuntos]
    sub_frutas = [e for e in diccionario.entradas if "fruits_subset" in e.subconjuntos]
    assert len(sub_lexical) == 309
    assert len(sub_frutas) == 16

    ids = {e.id for e in diccionario.entradas}
    assert FRUTAS_ESPERADAS.issubset(ids)
    assert MUESTRA_LEXICAL_ESPERADA.issubset(ids)

    entrada_limon = diccionario.buscar("limon")
    assert entrada_limon is not None
    assert set(entrada_limon.subconjuntos) == {"fruits_subset", "lexical_level"}


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        ("LIMÓN", "limon"),
        ("limon", "limon"),
        ("TOMATE_DE_ÁRBOL", "tomate_de_arbol"),
        ("Tomate de árbol", "tomate_de_arbol"),
        ("CAPULÍ", "capuli"),
        ("CAÑA", "cana"),
        ("ACTUAR+AGENTE", "actuar_agente"),
        ("BARATO+(1h)MÁS", "barato_1h_mas"),
        ("AH,CLARO", "ah_claro"),
        ("CADA UNO+UNO", "cada_uno_uno"),
        ("TODOS LOS AÑOS-HS", "todos_los_anos_hs"),
        ("NIVEL A-ARRIBA", "nivel_a_arriba"),
        ("EL AÑO PASADO", "el_ano_pasado"),
        ("¿POR QUÉ?", "por_que"),
    ],
)
def test_normalizacion_y_resolucion_variantes(entrada: str, esperado: str) -> None:
    diccionario = cargar_diccionario()
    assert normalizar_glosa(entrada) == esperado
    resuelta = diccionario.buscar(entrada)
    assert resuelta is not None
    assert resuelta.id == esperado


def test_todas_las_formas_espanol_estan_limpias() -> None:
    diccionario = cargar_diccionario()
    for entrada in diccionario.entradas:
        texto = entrada.forma_espanol
        assert texto.strip() == texto
        assert "_" not in texto
        assert "+" not in texto
        assert "(1h)" not in texto
        assert "-HS" not in texto
        assert "engorgar" not in texto.lower()
        assert "incluirinvolucrar" not in texto.lower()


def test_validacion_reporta_valido_sin_errores() -> None:
    diccionario = cargar_diccionario()
    reporte = diccionario.validar()
    assert reporte["valido"] is True
    assert reporte["total_glosas"] == 324
    assert reporte["errores"] == []
    assert isinstance(diccionario, DiccionarioGlosas)
