"""Suite de ≥40 escenarios lingüísticos LSEC -> español (T010)."""

from __future__ import annotations

import pytest

from generador_oraciones.motor import GeneradorOraciones


def _entrada(glosas: list[str], confianza: float = 0.90) -> list[dict]:
    return [
        {"glosa": g, "confianza": confianza, "timestamp_ms": float(i * 1000)}
        for i, g in enumerate(glosas)
    ]


ESCENARIOS_COHERENCIA: list[tuple[list[str], list[str]]] = [
    # --- Expresiones hechas e individuales ---
    (["esta_bien"], ["Está bien."]),
    (["por_supuesto"], ["Por supuesto."]),
    (["ah_claro"], ["Ah, claro"]),
    (["no_preocuparse"], ["No te preocupes."]),
    (["no_saber_nada"], ["No sé nada.", "No sabe nada."]),
    (["lo_mismo_de_siempre"], ["Lo mismo de siempre."]),
    (["olvidalo"], ["Olvídalo."]),
    (["vamos"], ["Vamos."]),
    (["no_bueno"], ["No es bueno."]),
    (["no_debe"], ["No debe."]),
    # --- Compras, frutas y numerales ---
    (["comprar", "manzana"], ["comprar", "manzana"]),
    (["comprar", "cinco", "manzana"], ["cinco manzanas"]),
    (["comprar", "tomate_de_arbol"], ["tomate de árbol"]),
    (["comprar", "cinco", "naranjilla"], ["cinco naranjillas"]),
    (["comprar", "capuli", "barato"], ["capulí", "barato"]),
    (["comprar", "sandia", "grande"], ["sandía", "grande"]),
    (["comprar", "limon", "fresco"], ["limón", "fresco"]),
    (["badea", "delicioso"], ["badea", "deliciosa"]),
    (["mango", "caro"], ["mango", "caro"]),
    (["guaba", "barato_1h_mas"], ["guaba", "más barata"]),
    (["cuatro_dolares", "pizza"], ["cuatro dólares", "pizza"]),
    (["muchos", "uvilla"], ["muchas uvillas"]),
    (["un_poco", "helado"], ["un poco de helado"]),
    # --- Sujeto + Verbo + Objeto / Lugar (SOV y SVO) ---
    (["hermano", "comprar", "casa"], ["hermano", "compra", "casa"]),
    (["hija", "escuchar", "guitarra"], ["hija", "escucha", "guitarra"]),
    (["jefe", "organizar", "reunion"], ["jefe", "organiza", "reunión"]),
    (["chica_amiga", "caminar", "escuela"], ["amiga", "camina", "escuela"]),
    (["madre_padre", "esperar", "hospital"], ["padres", "esperan", "hospital"]),
    (["actuar_agente", "famoso"], ["actor", "famoso"]),
    (["auto_agente", "estacionar", "afuera"], ["conductor", "estaciona", "afuera"]),
    (["interpret_agente", "amable"], ["intérprete", "amable"]),
    (["audicion_persona", "conversar", "cafeteria"], ["persona oyente", "conversa", "cafetería"]),
    (["gato", "dormir", "casa"], ["gato", "duerme", "casa"]),
    # --- Tiempos verbales (pasado y futuro) ---
    (["el_ano_pasado", "hermano", "comprar", "casa"], ["El año pasado", "compró", "casa"]),
    (["hace_mucho_tiempo", "jefe", "decidir", "meta"], ["Hace mucho tiempo", "decidió", "meta"]),
    (["la_proxima_semana", "hermano", "comprar", "computadora"], ["La próxima semana", "comprará", "computadora"]),
    (["la_proxima_semana", "madre_padre", "mudarse"], ["La próxima semana", "padres", "mudarán"]),
    (["siempre", "hija", "descansar", "noche"], ["Siempre", "descansa", "noche"]),
    # --- Negación e interrogación ---
    (["no", "comprar", "carne"], ["No", "compra", "carne"]),
    (["hermano", "no", "dormir"], ["hermano", "no", "duerme"]),
    (["por_que", "hija", "llorar"], ["¿Por qué", "llora", "?"]),
    (["cuantos", "manzana"], ["¿Cuántas", "manzanas", "?"]),
    (["cuantos", "dinero"], ["¿Cuánto", "dinero", "?"]),
    # --- Compuestos, reflexivos y ruidosos del dataset ---
    (["nueces_mantequilla", "delicioso"], ["mantequilla de maní", "deliciosa"]),
    (["escuchar_ruido", "afuera"], ["ruido", "afuera"]),
    (["hermano", "acostarse", "noche"], ["hermano", "se acuesta", "noche"]),
    (["engorgar", "chocolate"], ["engorda", "chocolate"]),
    (["incluirinvolucrar", "colega"], ["incluye", "colega"]),
    (["todos_los_anos_hs", "navidad", "feliz"], ["Todos los años", "Navidad", "feliz"]),
]


@pytest.mark.parametrize(("glosas", "fragmentos_esperados"), ESCENARIOS_COHERENCIA)
def test_escenarios_coherencia_espanol(
    glosas: list[str],
    fragmentos_esperados: list[str],
) -> None:
    generador = GeneradorOraciones()
    resultado = generador.generar(_entrada(glosas))

    assert resultado.estado == "ok"
    assert resultado.oracion
    # Sin artefactos crudos del dataset
    for prohibido in ("_", "+", "(1h)", "-HS"):
        assert prohibido not in resultado.oracion
    # Capitalización y puntuación final válida
    assert resultado.oracion[0].isupper() or resultado.oracion[0] in ("¿", "¡")
    assert resultado.oracion[-1] in (".", "?", "!")

    oracion_norm = resultado.oracion.lower()
    # Si hay varias alternativas exactas (lista con frases completas con punto final), basta una;
    # si son fragmentos clave, deben aparecer todos.
    if all(f.endswith((".", "!", "?")) and len(f.split()) >= 2 for f in fragmentos_esperados) and len(fragmentos_esperados) > 1:
        assert any(f.lower() in oracion_norm for f in fragmentos_esperados), (
            f"Oración '{resultado.oracion}' no coincide con ninguna alternativa {fragmentos_esperados}"
        )
    else:
        for frag in fragmentos_esperados:
            assert frag.lower() in oracion_norm, (
                f"Falta '{frag}' en oración '{resultado.oracion}' para glosas {glosas}"
            )


def test_glosa_desconocida_no_aborta_y_emite_advertencia() -> None:
    generador = GeneradorOraciones()
    resultado = generador.generar(_entrada(["comprar", "frutilla_silvestre"]))
    assert resultado.estado in ("ok", "low_confidence")
    assert "GLOSA_DESCONOCIDA" in resultado.advertencias
    assert "_" not in resultado.oracion
    assert "frutilla silvestre" in resultado.oracion.lower()


def test_contracciones_espanol_al_y_del() -> None:
    generador = GeneradorOraciones()
    resultado = generador.generar(_entrada(["hermano", "caminar", "hospital"]))
    assert "al hospital" in resultado.oracion.lower()
