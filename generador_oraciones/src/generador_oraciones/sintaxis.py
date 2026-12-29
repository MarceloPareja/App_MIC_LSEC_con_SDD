"""Planificador sintáctico determinista LSEC -> español (reordenamiento SVO, tiempos y concordancia)."""

from __future__ import annotations

from dataclasses import dataclass

from .modelos import EntradaDiccionario
from .morfologia import (
    articulo_definido,
    concordar_adjetivo,
    concordar_cuantificador,
    concordar_interrogativo_cantidad,
    conjugar_verbo,
    formatear_oracion,
    pluralizar_sustantivo,
)

SUBCATEGORIAS_SUJETO = {"persona", "animal"}
SUBCATEGORIAS_COPULA_ESTAR = {"estado"}
SUBCATEGORIAS_MOVIMIENTO = {"movimiento"}
SUSTANTIVOS_SIN_ARTICULO = {"incontable", "evento_propio"}


@dataclass
class ResultadoSintaxis:
    oracion: str
    reglas_aplicadas: list[str]


def _construir_sintagma_nominal(
    sustantivo: EntradaDiccionario,
    *,
    cuantificador: EntradaDiccionario | None = None,
    adjetivos: list[EntradaDiccionario] | None = None,
    con_articulo: bool = True,
    reglas: list[str],
) -> tuple[str, bool]:
    """Arma un sintagma nominal español y devuelve (texto, es_plural)."""
    adjetivos = adjetivos or []
    es_plural = sustantivo.numero == "pl"
    prefijo = ""

    if cuantificador is not None:
        texto_cuant, fuerza_plural = concordar_cuantificador(cuantificador, sustantivo)
        prefijo = texto_cuant
        if fuerza_plural:
            es_plural = True
            reglas.append("plural_cuantificador")
        else:
            reglas.append("cuantificador_singular")
    elif con_articulo and sustantivo.subcategoria not in SUSTANTIVOS_SIN_ARTICULO:
        prefijo = articulo_definido(sustantivo.genero, "pl" if es_plural else "sg")
        reglas.append("articulo_definido")

    nucleo = pluralizar_sustantivo(sustantivo) if es_plural else sustantivo.forma_espanol
    partes = [p for p in (prefijo, nucleo) if p]

    for adj in adjetivos:
        adj_conc = concordar_adjetivo(adj, sustantivo.genero, "pl" if es_plural else "sg")
        partes.append(adj_conc)
        reglas.append("concordancia_adjetivo")

    return " ".join(partes), es_plural


def _seleccionar_copula(
    adjetivo: EntradaDiccionario,
    *,
    tiempo: str,
    plural: bool,
) -> str:
    usar_estar = (
        adjetivo.subcategoria in SUBCATEGORIAS_COPULA_ESTAR
        or adjetivo.campo_semantico == "alimentos"
    )
    if usar_estar:
        tabla = {
            "presente": ("está", "están"),
            "pasado": ("estuvo", "estuvieron"),
            "futuro": ("estará", "estarán"),
        }
    else:
        tabla = {
            "presente": ("es", "son"),
            "pasado": ("fue", "fueron"),
            "futuro": ("será", "serán"),
        }
    sg, pl = tabla.get(tiempo, tabla["presente"])
    return pl if plural else sg


def componer_oracion(entradas: list[EntradaDiccionario]) -> ResultadoSintaxis:
    """Transforma una secuencia ordenada de entradas del diccionario en una oración en español."""
    if not entradas:
        return ResultadoSintaxis(oracion="", reglas_aplicadas=[])

    reglas: list[str] = []

    # Caso 1: glosa única
    if len(entradas) == 1:
        unica = entradas[0]
        if unica.categoria_gramatical == "frase_hecha":
            reglas.append("frase_hecha_directa")
            return ResultadoSintaxis(
                oracion=formatear_oracion(
                    unica.forma_espanol,
                    exclamativa=unica.forma_espanol.startswith("¡"),
                ),
                reglas_aplicadas=reglas,
            )
        if unica.categoria_gramatical == "interrogativo":
            reglas.append("interrogacion_directa")
            return ResultadoSintaxis(
                oracion=formatear_oracion(unica.forma_espanol, interrogativa=True),
                reglas_aplicadas=reglas,
            )
        reglas.append("glosa_individual")
        return ResultadoSintaxis(
            oracion=formatear_oracion(unica.forma_espanol),
            reglas_aplicadas=reglas,
        )

    # Clasificación de constituyentes conservando orden
    temporales: list[EntradaDiccionario] = []
    interrogativos: list[EntradaDiccionario] = []
    negaciones: list[EntradaDiccionario] = []
    verbos: list[EntradaDiccionario] = []
    cuantificadores: list[EntradaDiccionario] = []
    sustantivos: list[EntradaDiccionario] = []
    pronombres: list[EntradaDiccionario] = []
    adjetivos: list[EntradaDiccionario] = []
    adverbios: list[EntradaDiccionario] = []
    frases_hechas: list[EntradaDiccionario] = []
    conectores: list[EntradaDiccionario] = []
    otros: list[EntradaDiccionario] = []

    for e in entradas:
        cat = e.categoria_gramatical
        if cat == "temporal":
            temporales.append(e)
        elif cat == "interrogativo":
            interrogativos.append(e)
        elif cat == "negacion":
            negaciones.append(e)
        elif cat == "verbo":
            verbos.append(e)
        elif cat in ("cuantificador", "numeral"):
            cuantificadores.append(e)
        elif cat == "sustantivo":
            sustantivos.append(e)
        elif cat == "pronombre":
            pronombres.append(e)
        elif cat == "adjetivo":
            adjetivos.append(e)
        elif cat == "adverbio":
            adverbios.append(e)
        elif cat == "frase_hecha":
            frases_hechas.append(e)
        elif cat == "conector":
            conectores.append(e)
        else:
            otros.append(e)

    # Detectar tiempo verbal a partir de marcadores temporales
    tiempo = "presente"
    for temp in temporales:
        if temp.subcategoria == "pasado":
            tiempo = "pasado"
            reglas.append("tiempo_pasado")
            break
        if temp.subcategoria == "futuro":
            tiempo = "futuro"
            reglas.append("tiempo_futuro")
            break

    # Separar sustantivos temporales ('noche') cuando hay verbo/otro sustantivo
    momentos: list[EntradaDiccionario] = []
    precios: list[EntradaDiccionario] = []
    sust_restantes: list[EntradaDiccionario] = []
    for s in sustantivos:
        if s.subcategoria == "momento" and (verbos or len(sustantivos) > 1):
            momentos.append(s)
        elif s.subcategoria == "precio":
            precios.append(s)
        else:
            sust_restantes.append(s)
    sustantivos = sust_restantes

    # Caso 2: Pregunta de cantidad ("cuantos" + sustantivo sin verbo)
    if interrogativos and interrogativos[0].id == "cuantos" and not verbos and sustantivos:
        objetivo = sustantivos[0]
        pal_int, pl = concordar_interrogativo_cantidad(objetivo)
        nucleo = pluralizar_sustantivo(objetivo) if pl else objetivo.forma_espanol
        reglas.append("interrogacion_cantidad")
        partes_q = [pal_int, nucleo]
        for adj in adjetivos:
            partes_q.append(concordar_adjetivo(adj, objetivo.genero, "pl" if pl else "sg"))
        return ResultadoSintaxis(
            oracion=formatear_oracion(" ".join(partes_q), interrogativa=True),
            reglas_aplicadas=reglas,
        )

    # Caso 3: Precio + producto sin verbo (p. ej. "cuatro_dolares" + "pizza")
    if precios and sustantivos and not verbos:
        sn, es_pl = _construir_sintagma_nominal(sustantivos[0], adjetivos=adjetivos, reglas=reglas)
        verbo_costo = "cuestan" if es_pl else "cuesta"
        reglas.append("patron_precio")
        return ResultadoSintaxis(
            oracion=formatear_oracion(f"{sn} {verbo_costo} {precios[0].forma_espanol}"),
            reglas_aplicadas=reglas,
        )

    # Identificar sujeto, objeto y lugar
    sujeto: EntradaDiccionario | None = None
    objeto: EntradaDiccionario | None = None
    lugar: EntradaDiccionario | None = None
    sustantivos_extra: list[EntradaDiccionario] = []

    if pronombres:
        sujeto = pronombres[0]

    for s in sustantivos:
        if sujeto is None and s.subcategoria in SUBCATEGORIAS_SUJETO:
            # Si el verbo no tiene sujeto y es transitivo con persona como objeto (p. ej. incluir + colega),
            # mantener como objeto cuando el verbo aparece ANTES de la persona y no hay otro objeto.
            idx_s = entradas.index(s)
            idx_v = entradas.index(verbos[0]) if verbos else 999
            if verbos and idx_v < idx_s and len(sustantivos) == 1 and verbos[0].subcategoria == "transitivo":
                objeto = s
            else:
                sujeto = s
        elif lugar is None and s.subcategoria == "lugar":
            # Si el verbo es transitivo como 'comprar' + 'casa', 'casa' es objeto directo, no lugar.
            if verbos and verbos[0].id in ("comprar", "decorar", "abandonar", "destruir", "escoger", "elegir"):
                if objeto is None:
                    objeto = s
                else:
                    lugar = s
            else:
                lugar = s
        elif objeto is None:
            objeto = s
        else:
            sustantivos_extra.append(s)

    # Si no hubo sujeto pero tampoco verbo, promover objeto/lugar a tema de cláusula copulativa
    if not verbos and not frases_hechas:
        tema = sujeto or objeto or lugar
        if tema is not None and adjetivos:
            con_art = not bool(cuantificadores)
            sn_tema, es_pl = _construir_sintagma_nominal(
                tema,
                cuantificador=cuantificadores[0] if cuantificadores else None,
                con_articulo=con_art,
                reglas=reglas,
            )
            copula = _seleccionar_copula(adjetivos[0], tiempo=tiempo, plural=es_pl)
            adjs_conc = [
                concordar_adjetivo(a, tema.genero, "pl" if es_pl else "sg") for a in adjetivos
            ]
            reglas.append("oracion_copulativa")
            clausula: list[str] = []
            if temporales:
                clausula.append(f"{temporales[0].forma_espanol},")
            if interrogativos:
                clausula.append(interrogativos[0].forma_espanol)
            clausula.append(sn_tema)
            if negaciones:
                clausula.append("no")
                reglas.append("negacion")
            clausula.append(copula)
            clausula.append(" y ".join(adjs_conc))
            if adverbios:
                clausula.extend(a.forma_espanol for a in adverbios)
            return ResultadoSintaxis(
                oracion=formatear_oracion(
                    " ".join(clausula),
                    interrogativa=bool(interrogativos),
                ),
                reglas_aplicadas=reglas,
            )
        if tema is not None and cuantificadores:
            sn_tema, _ = _construir_sintagma_nominal(
                tema,
                cuantificador=cuantificadores[0],
                adjetivos=adjetivos,
                con_articulo=False,
                reglas=reglas,
            )
            reglas.append("sintagma_cuantificado")
            return ResultadoSintaxis(
                oracion=formatear_oracion(sn_tema, interrogativa=bool(interrogativos)),
                reglas_aplicadas=reglas,
            )

    # Caso 4: Cláusula verbal (SVO en español)
    partes: list[str] = []
    es_interrogativa = bool(interrogativos)

    if temporales:
        marco = ", ".join(t.forma_espanol for t in temporales)
        if verbos or sujeto or objeto:
            partes.append(f"{marco},")
        else:
            partes.append(marco)
        reglas.append("marco_temporal")

    if interrogativos:
        partes.append(interrogativos[0].forma_espanol)
        reglas.append("interrogacion")

    sujeto_plural = False
    if sujeto is not None:
        if sujeto.categoria_gramatical == "pronombre":
            partes.append(sujeto.forma_espanol)
        else:
            sn_suj, sujeto_plural = _construir_sintagma_nominal(
                sujeto,
                con_articulo=True,
                reglas=reglas,
            )
            partes.append(sn_suj)
        reglas.append("orden_svo")

    if negaciones:
        partes.append(negaciones[0].forma_espanol)
        reglas.append("negacion")

    if verbos:
        principal = verbos[0]
        # Si hay modal + otro verbo (p. ej. debe + comprar)
        if principal.subcategoria in ("modal", "modal_condicional") and len(verbos) > 1:
            partes.append(conjugar_verbo(principal, tiempo=tiempo, plural=sujeto_plural))
            partes.append(verbos[1].forma_espanol)
            reglas.append("perifrasis_modal")
        # Patrón natural de compra sin sujeto explícito en presente afirmativo
        elif (
            principal.id == "comprar"
            and sujeto is None
            and not negaciones
            and tiempo == "presente"
            and not es_interrogativa
        ):
            partes.append("quiero comprar")
            reglas.append("intencion_compra")
        else:
            partes.append(conjugar_verbo(principal, tiempo=tiempo, plural=sujeto_plural))
            reglas.append(f"conjugacion_{tiempo}")
    elif frases_hechas:
        partes.append(frases_hechas[0].forma_espanol.rstrip(".!?"))
        reglas.append("frase_hecha_integrada")

    # Objeto directo
    if objeto is not None:
        usar_art = (
            cuantificadores == []
            and objeto.subcategoria not in SUSTANTIVOS_SIN_ARTICULO
            and not (verbos and verbos[0].id == "comprar" and objeto.subcategoria == "fruta" and (adjetivos or objeto.id == "tomate_de_arbol"))
        )
        # Preposición personal 'a' para persona como objeto directo de verbo transitivo
        prefijo_prep = ""
        if objeto.subcategoria == "persona" and verbos and verbos[0].subcategoria == "transitivo":
            prefijo_prep = "a "
            usar_art = True
            reglas.append("preposicion_personal_a")

        sn_obj, _ = _construir_sintagma_nominal(
            objeto,
            cuantificador=cuantificadores[0] if cuantificadores else None,
            adjetivos=adjetivos,
            con_articulo=usar_art,
            reglas=reglas,
        )
        partes.append(f"{prefijo_prep}{sn_obj}")
    elif adjetivos:
        partes.extend(a.forma_espanol for a in adjetivos)

    # Lugar con preposición apropiada ('a' para movimiento, 'en' para estático)
    if lugar is not None:
        es_mov = bool(verbos and verbos[0].subcategoria in SUBCATEGORIAS_MOVIMIENTO)
        prep = "a" if es_mov else "en"
        sn_lug, _ = _construir_sintagma_nominal(lugar, con_articulo=True, reglas=reglas)
        partes.append(f"{prep} {sn_lug}")
        reglas.append("preposicion_lugar")

    # Complementos adicionales (precios, sustantivos extra, momentos, adverbios, conectores, otros)
    for precio in precios:
        partes.append(f"por {precio.forma_espanol}")
    for extra in sustantivos_extra:
        sn_ex, _ = _construir_sintagma_nominal(extra, con_articulo=True, reglas=reglas)
        partes.append(sn_ex)
    for mom in momentos:
        if mom.id == "noche":
            partes.append("en la noche")
            reglas.append("complemento_momento")
        else:
            partes.append(mom.forma_espanol)
    for adv in adverbios:
        partes.append(adv.forma_espanol)
    for con in conectores:
        partes.append(con.forma_espanol)
    for otro in otros:
        partes.append(otro.forma_espanol)

    oracion = formatear_oracion(" ".join(partes), interrogativa=es_interrogativa)
    # Deduplicar reglas manteniendo orden
    reglas_unicas = list(dict.fromkeys(reglas))
    return ResultadoSintaxis(oracion=oracion, reglas_aplicadas=reglas_unicas)
