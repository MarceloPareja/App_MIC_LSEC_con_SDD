"""Pruebas de VentanaOracion (límite 4, contexto, duplicados) y resiliencia (T013)."""

from __future__ import annotations

import pytest

from generador_oraciones.modelos import ConfiguracionGenerador, ErrorRecuperableGeneracion
from generador_oraciones.motor import GeneradorOraciones, VentanaOracion


class RefinadorTransitorio:
    """Falla la primera vez y triunfa en el reintento."""

    nombre = "refinador_transitorio"

    def __init__(self, fallos_antes_exito: int = 1) -> None:
        self.fallos_restantes = fallos_antes_exito
        self.llamadas = 0

    def refinar(self, oracion_base: str, glosas_usadas: list[str], contexto: dict) -> str:
        self.llamadas += 1
        if self.fallos_restantes > 0:
            self.fallos_restantes -= 1
            raise ErrorRecuperableGeneracion("Fallo transitorio simulado")
        return f"{oracion_base[:-1]} (refinada)."


def test_ventana_emite_al_llegar_a_4_glosas_y_reinicia() -> None:
    generador = GeneradorOraciones()
    ventana = VentanaOracion(generador)

    secuencia = [
        {"glosa": "el_ano_pasado", "confianza": 0.90, "timestamp_ms": 0.0},
        {"glosa": "hermano", "confianza": 0.92, "timestamp_ms": 1000.0},
        {"glosa": "comprar", "confianza": 0.91, "timestamp_ms": 2000.0},
        {"glosa": "casa", "confianza": 0.95, "timestamp_ms": 3000.0},
        {"glosa": "comprar", "confianza": 0.89, "timestamp_ms": 4000.0},
        {"glosa": "manzana", "confianza": 0.94, "timestamp_ms": 5000.0},
    ]

    emitidas = ventana.procesar_lote(secuencia, cerrar_al_final=True)
    assert len(emitidas) == 2
    assert len(emitidas[0].glosas_usadas) == 4
    assert "LIMITE_VENTANA_ALCANZADO" in emitidas[0].advertencias
    assert len(emitidas[1].glosas_usadas) == 2
    assert "manzana" in emitidas[1].oracion.lower()


def test_ventana_reinicia_ante_salto_temporal_de_contexto() -> None:
    cfg = ConfiguracionGenerador(umbral_pausa_contexto_ms=3000.0)
    ventana = VentanaOracion(GeneradorOraciones(config=cfg))

    secuencia = [
        {"glosa": "comprar", "confianza": 0.9, "timestamp_ms": 0.0},
        {"glosa": "mango", "confianza": 0.9, "timestamp_ms": 1000.0},
        {"glosa": "hermano", "confianza": 0.9, "timestamp_ms": 8000.0},
        {"glosa": "dormir", "confianza": 0.9, "timestamp_ms": 9000.0},
    ]
    emitidas = ventana.procesar_lote(secuencia, cerrar_al_final=True)
    assert len(emitidas) == 2
    assert "CAMBIO_CONTEXTO" in emitidas[0].advertencias
    assert "mango" in emitidas[0].oracion.lower()
    assert "duerme" in emitidas[1].oracion.lower()


def test_ventana_colapsa_duplicados_consecutivos() -> None:
    generador = GeneradorOraciones()
    resultado = generador.generar(
        [
            {"glosa": "comprar", "confianza": 0.9, "timestamp_ms": 0.0},
            {"glosa": "manzana", "confianza": 0.88, "timestamp_ms": 500.0},
            {"glosa": "manzana", "confianza": 0.95, "timestamp_ms": 1000.0},
        ]
    )
    assert [g.glosa_canonica for g in resultado.glosas_usadas] == ["comprar", "manzana"]
    assert "DUPLICADO_COLAPSADO" in resultado.advertencias


def test_reintento_con_exito_y_respaldo_determinista() -> None:
    # Caso 1: falla una vez y logra refinar al reintentar (RQF 3 flujo alterno 2.1)
    ref_ok = RefinadorTransitorio(fallos_antes_exito=1)
    gen_ok = GeneradorOraciones(refinador=ref_ok)
    res_ok = gen_ok.generar([{"glosa": "esta_bien", "confianza": 0.95}])
    assert res_ok.reintentos_realizados == 1
    assert ref_ok.llamadas == 2
    assert "(refinada)" in res_ok.oracion
    assert res_ok.refinador_usado == "refinador_transitorio"

    # Caso 2: falla más allá de max_reintentos -> respaldo determinista sin perder glosas
    ref_fail = RefinadorTransitorio(fallos_antes_exito=5)
    gen_fail = GeneradorOraciones(refinador=ref_fail)
    res_fail = gen_fail.generar([{"glosa": "esta_bien", "confianza": 0.95}])
    assert res_fail.reintentos_realizados == 1
    assert "RESPALDO_DETERMINISTA" in res_fail.advertencias
    assert res_fail.oracion == "Está bien."
    assert res_fail.refinador_usado == "ninguno"


def test_baja_confianza_e_indeterminado() -> None:
    generador = GeneradorOraciones()

    # Todas indeterminadas o descartadas -> estado indeterminado, sin inventar texto
    res_vacio = generador.generar(
        [
            {"estado": "indeterminado", "glosa": None, "confianza": 0.2, "motivo": "cobertura_insuficiente"},
            {"estado": "reconocido", "glosa": "casa", "confianza": 0.20},
        ]
    )
    assert res_vacio.estado == "indeterminado"
    assert res_vacio.oracion == ""
    assert res_vacio.motivo is not None
    assert len(res_vacio.glosas_descartadas) == 2

    # Confianza entre umbral_descarte (0.35) y umbral_confianza (0.60) -> low_confidence
    res_baja = generador.generar([{"glosa": "comprar", "confianza": 0.50}, {"glosa": "mango", "confianza": 0.52}])
    assert res_baja.estado == "low_confidence"
    assert "LOW_CONFIDENCE" in res_baja.advertencias
    assert res_baja.oracion != ""
