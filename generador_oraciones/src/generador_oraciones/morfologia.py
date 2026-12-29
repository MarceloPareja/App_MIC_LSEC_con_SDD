"""Realizador morfológico en español: artículos, plurales, concordancia, conjugación y contracciones."""

from __future__ import annotations

import re

from .modelos import EntradaDiccionario

# Conjugaciones explícitas para verbos irregulares o de cambio vocálico/ortográfico del diccionario.
# Clave: forma base en infinitivo -> {tiempo: (3sg, 3pl)}
VERBOS_IRREGULARES: dict[str, dict[str, tuple[str, str]]] = {
    "dormir": {
        "presente": ("duerme", "duermen"),
        "pasado": ("durmió", "durmieron"),
        "futuro": ("dormirá", "dormirán"),
    },
    "empezar": {
        "presente": ("empieza", "empiezan"),
        "pasado": ("empezó", "empezaron"),
        "futuro": ("empezará", "empezarán"),
    },
    "elegir": {
        "presente": ("elige", "eligen"),
        "pasado": ("eligió", "eligieron"),
        "futuro": ("elegirá", "elegirán"),
    },
    "escoger": {
        "presente": ("escoge", "escogen"),
        "pasado": ("escogió", "escogieron"),
        "futuro": ("escogerá", "escogerán"),
    },
    "poner": {
        "presente": ("pone", "ponen"),
        "pasado": ("puso", "pusieron"),
        "futuro": ("pondrá", "pondrán"),
    },
    "descomponer": {
        "presente": ("descompone", "descomponen"),
        "pasado": ("descompuso", "descompusieron"),
        "futuro": ("descompondrá", "descompondrán"),
    },
    "mover": {
        "presente": ("mueve", "mueven"),
        "pasado": ("movió", "movieron"),
        "futuro": ("moverá", "moverán"),
    },
    "crecer": {
        "presente": ("crece", "crecen"),
        "pasado": ("creció", "crecieron"),
        "futuro": ("crecerá", "crecerán"),
    },
    "parecer": {
        "presente": ("parece", "parecen"),
        "pasado": ("pareció", "parecieron"),
        "futuro": ("parecerá", "parecerán"),
    },
    "destruir": {
        "presente": ("destruye", "destruyen"),
        "pasado": ("destruyó", "destruyeron"),
        "futuro": ("destruirá", "destruirán"),
    },
    "incluir": {
        "presente": ("incluye", "incluyen"),
        "pasado": ("incluyó", "incluyeron"),
        "futuro": ("incluirá", "incluirán"),
    },
    "acostar": {
        "presente": ("acuesta", "acuestan"),
        "pasado": ("acostó", "acostaron"),
        "futuro": ("acostará", "acostarán"),
    },
    "organizar": {
        "presente": ("organiza", "organizan"),
        "pasado": ("organizó", "organizaron"),
        "futuro": ("organizará", "organizarán"),
    },
    "analizar": {
        "presente": ("analiza", "analizan"),
        "pasado": ("analizó", "analizaron"),
        "futuro": ("analizará", "analizarán"),
    },
    "garantizar": {
        "presente": ("garantiza", "garantizan"),
        "pasado": ("garantizó", "garantizaron"),
        "futuro": ("garantizará", "garantizarán"),
    },
    "avergonzar": {
        "presente": ("avergüenza", "avergüenzan"),
        "pasado": ("avergonzó", "avergonzaron"),
        "futuro": ("avergonzará", "avergonzarán"),
    },
    "aplicar": {
        "presente": ("aplica", "aplican"),
        "pasado": ("aplicó", "aplicaron"),
        "futuro": ("aplicará", "aplicarán"),
    },
    "identificar": {
        "presente": ("identifica", "identifican"),
        "pasado": ("identificó", "identificaron"),
        "futuro": ("identificará", "identificarán"),
    },
    "chocar": {
        "presente": ("choca", "chocan"),
        "pasado": ("chocó", "chocaron"),
        "futuro": ("chocará", "chocarán"),
    },
    "aprobar": {
        "presente": ("aprueba", "aprueban"),
        "pasado": ("aprobó", "aprobaron"),
        "futuro": ("aprobará", "aprobarán"),
    },
    "despedir": {
        "presente": ("despide", "despiden"),
        "pasado": ("despidió", "despidieron"),
        "futuro": ("despedirá", "despedirán"),
    },
    "hacer": {
        "presente": ("hace", "hacen"),
        "pasado": ("hizo", "hicieron"),
        "futuro": ("hará", "harán"),
    },
    "perder": {
        "presente": ("pierde", "pierden"),
        "pasado": ("perdió", "perdieron"),
        "futuro": ("perderá", "perderán"),
    },
    "obtener": {
        "presente": ("obtiene", "obtienen"),
        "pasado": ("obtuvo", "obtuvieron"),
        "futuro": ("obtendrá", "obtendrán"),
    },
    "reír": {
        "presente": ("ríe", "ríen"),
        "pasado": ("rio", "rieron"),
        "futuro": ("reirá", "reirán"),
    },
    "deber": {
        "presente": ("debe", "deben"),
        "pasado": ("debió", "debieron"),
        "futuro": ("deberá", "deberán"),
    },
    "debería": {
        "presente": ("debería", "deberían"),
        "pasado": ("debería", "deberían"),
        "futuro": ("debería", "deberían"),
    },
}

VOCALES = set("aeiouáéíóúü")


def articulo_definido(genero: str | None, numero: str | None) -> str:
    es_pl = numero == "pl"
    if genero == "f":
        return "las" if es_pl else "la"
    return "los" if es_pl else "el"


def articulo_indefinido(genero: str | None, numero: str | None) -> str:
    es_pl = numero == "pl"
    if genero == "f":
        return "unas" if es_pl else "una"
    return "unos" if es_pl else "un"


def pluralizar_palabra(palabra: str) -> str:
    """Pluraliza una palabra simple del español siguiendo reglas ortográficas estándar."""
    if not palabra:
        return palabra
    baja = palabra.lower()
    if baja in ("gratis", "cumpleaños", "crisis", "lunes", "martes", "miércoles", "jueves", "viernes"):
        return palabra
    if baja.endswith("z"):
        return palabra[:-1] + "ces"
    if baja.endswith("ón"):
        return palabra[:-2] + "ones"
    if baja.endswith("án"):
        return palabra[:-2] + "anes"
    if baja.endswith("ín"):
        return palabra[:-2] + "ines"
    if baja.endswith("í") or baja.endswith("ú"):
        return palabra + "es"
    if baja[-1] in "aeiouáéó":
        return palabra + "s"
    if baja.endswith("s") and len(baja) > 3:
        return palabra
    return palabra + "es"


def pluralizar_sustantivo(entrada: EntradaDiccionario) -> str:
    """Devuelve el sustantivo en plural respetando plurales irregulares del diccionario."""
    if entrada.numero == "pl":
        return entrada.forma_espanol
    if entrada.plural_irregular:
        return entrada.plural_irregular
    if " " in entrada.forma_espanol:
        partes = entrada.forma_espanol.split(" ")
        partes[0] = pluralizar_palabra(partes[0])
        return " ".join(partes)
    return pluralizar_palabra(entrada.forma_espanol)


def concordar_adjetivo(
    entrada: EntradaDiccionario,
    genero: str | None,
    numero: str | None,
) -> str:
    """Ajusta un adjetivo simple o comparativo (p. ej. 'más barato') al género y número."""
    forma = entrada.forma_espanol
    es_fem = genero == "f"
    es_pl = numero == "pl"

    prefijo = ""
    nucleo = forma
    if forma.startswith("más "):
        prefijo = "más "
        nucleo = forma[4:]
    elif " " in forma:
        return forma

    if entrada.genero != "invariable":
        if es_fem and nucleo.endswith("o"):
            nucleo = nucleo[:-1] + "a"
        elif es_fem and nucleo.endswith("dor"):
            nucleo = nucleo + "a"

    if es_pl:
        if entrada.plural_irregular and not es_fem:
            return entrada.plural_irregular
        nucleo = pluralizar_palabra(nucleo)

    return f"{prefijo}{nucleo}"


def concordar_cuantificador(
    entrada: EntradaDiccionario,
    sustantivo: EntradaDiccionario | None,
) -> tuple[str, bool]:
    """Concordancia de cuantificador/numeral y si exige pluralizar el sustantivo."""
    gid = entrada.id
    genero = sustantivo.genero if sustantivo else "m"
    incontable = bool(sustantivo and sustantivo.subcategoria == "incontable")

    if gid == "muchos":
        if incontable:
            return ("mucha" if genero == "f" else "mucho"), False
        return ("muchas" if genero == "f" else "muchos"), True
    if gid == "alguno":
        if genero == "f":
            return "alguna", False
        return "algún", False
    if gid == "un_poco":
        return "un poco de", False
    if gid == "cada":
        return "cada", False
    if gid == "cualquier":
        return "cualquier", False
    if gid == "doscientos":
        return ("doscientas" if genero == "f" else "doscientos"), True
    if entrada.categoria_gramatical == "numeral":
        return entrada.forma_espanol, True
    return entrada.forma_espanol, False


def concordar_interrogativo_cantidad(sustantivo: EntradaDiccionario | None) -> tuple[str, bool]:
    """Devuelve ('cuánto'|'cuánta'|'cuántos'|'cuántas', pluralizar_sustantivo)."""
    if sustantivo is None:
        return "cuántos", False
    es_fem = sustantivo.genero == "f"
    if sustantivo.subcategoria == "incontable":
        return ("cuánta" if es_fem else "cuánto"), False
    return ("cuántas" if es_fem else "cuántos"), True


def conjugar_verbo_simple(
    infinitivo: str,
    tiempo: str = "presente",
    plural: bool = False,
) -> str:
    """Conjuga un verbo en 3.ª persona (singular o plural) en presente, pasado o futuro."""
    reflexivo = False
    base = infinitivo.strip().lower()
    if base.endswith("se") and len(base) > 4 and base[:-2].endswith(("ar", "er", "ir")):
        reflexivo = True
        base = base[:-2]

    if base in VERBOS_IRREGULARES:
        sg, pl = VERBOS_IRREGULARES[base].get(tiempo, VERBOS_IRREGULARES[base]["presente"])
        conjugado = pl if plural else sg
    elif base.endswith("ar"):
        raiz = base[:-2]
        if tiempo == "pasado":
            conjugado = f"{raiz}aron" if plural else f"{raiz}ó"
        elif tiempo == "futuro":
            conjugado = f"{base}án" if plural else f"{base}á"
        else:
            conjugado = f"{raiz}an" if plural else f"{raiz}a"
    elif base.endswith("er"):
        raiz = base[:-2]
        if tiempo == "pasado":
            conjugado = f"{raiz}ieron" if plural else f"{raiz}ió"
        elif tiempo == "futuro":
            conjugado = f"{base}án" if plural else f"{base}á"
        else:
            conjugado = f"{raiz}en" if plural else f"{raiz}e"
    elif base.endswith("ir"):
        raiz = base[:-2]
        if tiempo == "pasado":
            conjugado = f"{raiz}ieron" if plural else f"{raiz}ió"
        elif tiempo == "futuro":
            conjugado = f"{base}án" if plural else f"{base}á"
        else:
            conjugado = f"{raiz}en" if plural else f"{raiz}e"
    else:
        conjugado = base

    return f"se {conjugado}" if reflexivo else conjugado


def conjugar_verbo(
    entrada: EntradaDiccionario,
    *,
    tiempo: str = "presente",
    plural: bool = False,
) -> str:
    """Conjuga un verbo simple o locución verbal (p. ej. 'hacer clic', 'navegar en internet')."""
    forma = entrada.forma_espanol.strip()
    if " " in forma:
        partes = forma.split(" ", 1)
        primero = conjugar_verbo_simple(partes[0], tiempo=tiempo, plural=plural)
        return f"{primero} {partes[1]}"
    return conjugar_verbo_simple(forma, tiempo=tiempo, plural=plural)


def aplicar_contracciones(texto: str) -> str:
    """Aplica las contracciones obligatorias del español ('a el' -> 'al', 'de el' -> 'del')."""
    texto = re.sub(r"\ba el\b", "al", texto)
    texto = re.sub(r"\bA el\b", "Al", texto)
    texto = re.sub(r"\bde el\b", "del", texto)
    texto = re.sub(r"\bDe el\b", "Del", texto)
    return texto


def formatear_oracion(
    texto: str,
    *,
    interrogativa: bool = False,
    exclamativa: bool = False,
) -> str:
    """Limpia espacios, aplica contracciones, capitaliza y añade signos de puntuación."""
    limpio = re.sub(r"\s+", " ", texto).strip()
    limpio = re.sub(r"\s+([,.;!?])", r"\1", limpio)
    limpio = aplicar_contracciones(limpio)
    if not limpio:
        return ""

    if limpio.startswith(("¡", "¿")):
        cuerpo = limpio[1:]
        if cuerpo:
            limpio = limpio[0] + cuerpo[0].upper() + cuerpo[1:]
        return limpio

    limpio = limpio[0].upper() + limpio[1:]
    if interrogativa:
        limpio = limpio.rstrip(".!?")
        return f"¿{limpio}?"
    if exclamativa:
        limpio = limpio.rstrip(".!?")
        return f"¡{limpio}!"
    if not limpio.endswith((".", "!", "?")):
        limpio += "."
    return limpio
