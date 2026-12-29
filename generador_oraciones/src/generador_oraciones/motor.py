"""Orquestador principal: GeneradorOraciones, VentanaOracion, reintentos y evaluación de rendimiento."""

from __future__ import annotations

import platform
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from .adaptadores import adaptar_entrada
from .diccionario import DiccionarioGlosas, cargar_diccionario, normalizar_glosa
from .modelos import (
    ConfiguracionGenerador,
    EntradaDiccionario,
    ErrorRecuperableGeneracion,
    GlosaDetectada,
    OracionGenerada,
    TrazaDescarte,
    TrazaGlosa,
)
from .refinador import RefinadorNulo, RefinadorOracion
from .sintaxis import componer_oracion


def _nuevo_solicitud_id() -> str:
    sello = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"ora_{sello}_{uuid.uuid4().hex[:8]}"


def _entrada_desconocida(glosa_canonica: str, glosa_original: str | None) -> EntradaDiccionario:
    texto_limpio = glosa_canonica.replace("_", " ").strip() or (glosa_original or "desconocida")
    return EntradaDiccionario(
        id=glosa_canonica if glosa_canonica else "desconocida",
        etiqueta_dataset=glosa_original or texto_limpio,
        subconjuntos=["lexical_level"],
        forma_espanol=texto_limpio,
        categoria_gramatical="sustantivo",
        genero="m",
        numero="sg",
        subcategoria="desconocida",
        campo_semantico="general",
        plural_irregular=None,
        aliases=[],
    )


class GeneradorOraciones:
    """Genera oraciones coherentes en español a partir de respuestas JSON de modelos LSEC."""

    def __init__(
        self,
        *,
        diccionario: DiccionarioGlosas | None = None,
        config: ConfiguracionGenerador | None = None,
        refinador: RefinadorOracion | None = None,
    ) -> None:
        self.diccionario = diccionario or cargar_diccionario()
        self.config = config or ConfiguracionGenerador()
        self.refinador: RefinadorOracion = refinador or RefinadorNulo()

    def generar(
        self,
        carga: Any,
        *,
        advertencias_extra: list[str] | None = None,
    ) -> OracionGenerada:
        """Adapta cualquier formato JSON soportado y genera una OracionGenerada."""
        glosas = adaptar_entrada(carga)
        return self.generar_desde_glosas(glosas, advertencias_extra=advertencias_extra)

    def generar_desde_glosas(
        self,
        glosas: list[GlosaDetectada],
        *,
        advertencias_extra: list[str] | None = None,
    ) -> OracionGenerada:
        """Filtra, resuelve, compone y refina una secuencia de GlosaDetectada."""
        inicio = time.perf_counter()
        advertencias: list[str] = list(advertencias_extra or [])
        descartadas: list[TrazaDescarte] = []
        aceptadas: list[GlosaDetectada] = []

        ultima_glosa_aceptada: str | None = None
        for glosa in glosas:
            if glosa.estado != "reconocido" or not glosa.glosa_canonica:
                descartadas.append(
                    TrazaDescarte(
                        glosa_original=glosa.glosa_original,
                        confianza=glosa.confianza,
                        motivo=glosa.motivo_modelo or f"estado_{glosa.estado}",
                        orden=glosa.orden,
                    )
                )
                advertencias.append("GLOSA_DESCARTADA")
                continue

            confianza = glosa.confianza if glosa.confianza is not None else 1.0
            if confianza < self.config.umbral_descarte:
                descartadas.append(
                    TrazaDescarte(
                        glosa_original=glosa.glosa_original,
                        confianza=confianza,
                        motivo="confianza_bajo_umbral_descarte",
                        orden=glosa.orden,
                    )
                )
                advertencias.append("GLOSA_DESCARTADA")
                continue

            canon = normalizar_glosa(glosa.glosa_canonica)
            if self.config.deduplicar_consecutivas and canon == ultima_glosa_aceptada:
                descartadas.append(
                    TrazaDescarte(
                        glosa_original=glosa.glosa_original,
                        confianza=confianza,
                        motivo="duplicado_consecutivo",
                        orden=glosa.orden,
                    )
                )
                advertencias.append("DUPLICADO_COLAPSADO")
                continue

            aceptadas.append(glosa.model_copy(update={"glosa_canonica": canon, "confianza": confianza}))
            ultima_glosa_aceptada = canon

        if not aceptadas:
            latencia_ms = (time.perf_counter() - inicio) * 1000.0
            return OracionGenerada(
                solicitud_id=_nuevo_solicitud_id(),
                estado="indeterminado",
                oracion="",
                confianza=0.0,
                glosas_usadas=[],
                glosas_descartadas=descartadas,
                reglas_aplicadas=[],
                refinador_usado="ninguno",
                reintentos_realizados=0,
                motivo="sin_glosas_validas",
                advertencias=list(dict.fromkeys(advertencias)),
                latencia_ms=round(latencia_ms, 4),
            )

        if len(aceptadas) > self.config.max_glosas_ventana:
            excedentes = aceptadas[self.config.max_glosas_ventana :]
            aceptadas = aceptadas[: self.config.max_glosas_ventana]
            advertencias.append("LIMITE_VENTANA_ALCANZADO")
            for ex in excedentes:
                descartadas.append(
                    TrazaDescarte(
                        glosa_original=ex.glosa_original,
                        confianza=ex.confianza,
                        motivo="excede_max_glosas_ventana",
                        orden=ex.orden,
                    )
                )

        entradas_resueltas: list[EntradaDiccionario] = []
        trazas_usadas: list[TrazaGlosa] = []
        for g in aceptadas:
            canon = g.glosa_canonica or ""
            entrada = self.diccionario.buscar(canon) or self.diccionario.buscar(g.glosa_original)
            en_diccionario = entrada is not None
            if entrada is None:
                entrada = _entrada_desconocida(canon, g.glosa_original)
                advertencias.append("GLOSA_DESCONOCIDA")

            entradas_resueltas.append(entrada)
            trazas_usadas.append(
                TrazaGlosa(
                    glosa_canonica=entrada.id if en_diccionario else canon,
                    glosa_original=g.glosa_original,
                    forma_espanol=entrada.forma_espanol,
                    categoria_gramatical=entrada.categoria_gramatical,
                    confianza=float(g.confianza if g.confianza is not None else 1.0),
                    orden=g.orden,
                    timestamp_ms=g.timestamp_ms,
                    en_diccionario=en_diccionario,
                )
            )

        # Composición sintáctica determinista
        resultado_sintaxis = componer_oracion(entradas_resueltas)
        oracion_final = resultado_sintaxis.oracion
        refinador_usado = self.refinador.nombre
        reintentos = 0

        # Refinamiento opcional con política de reintento y respaldo determinista (RQF 3 flujo alterno 2.1)
        if not isinstance(self.refinador, RefinadorNulo):
            contexto_ref = {
                "reglas_aplicadas": resultado_sintaxis.reglas_aplicadas,
                "campos_semanticos": [e.campo_semantico for e in entradas_resueltas],
            }
            glosas_ids = [t.glosa_canonica for t in trazas_usadas]
            intento = 0
            exito_ref = False
            while intento <= self.config.max_reintentos:
                try:
                    candidata = self.refinador.refinar(oracion_final, glosas_ids, contexto_ref)
                    if isinstance(candidata, str) and candidata.strip():
                        oracion_final = candidata.strip()
                    exito_ref = True
                    break
                except ErrorRecuperableGeneracion:
                    if intento < self.config.max_reintentos:
                        reintentos += 1
                        intento += 1
                    else:
                        break
            if not exito_ref:
                refinador_usado = "ninguno"
                advertencias.append("RESPALDO_DETERMINISTA")

        # Confianza agregada: promedio ponderado con penalización ligera si hay glosa desconocida
        confianzas = [t.confianza for t in trazas_usadas]
        confianza_media = sum(confianzas) / len(confianzas)
        if "GLOSA_DESCONOCIDA" in advertencias:
            confianza_media = max(0.0, confianza_media * 0.85)
        confianza_media = round(min(1.0, max(0.0, confianza_media)), 4)

        estado: str = "ok"
        motivo: str | None = None
        if confianza_media < self.config.umbral_confianza:
            estado = "low_confidence"
            motivo = "confianza_baja"
            advertencias.append("LOW_CONFIDENCE")

        latencia_ms = (time.perf_counter() - inicio) * 1000.0
        return OracionGenerada(
            solicitud_id=_nuevo_solicitud_id(),
            estado=estado,  # type: ignore[arg-type]
            oracion=oracion_final,
            confianza=confianza_media,
            glosas_usadas=trazas_usadas,
            glosas_descartadas=descartadas,
            reglas_aplicadas=resultado_sintaxis.reglas_aplicadas,
            refinador_usado=refinador_usado,
            reintentos_realizados=reintentos,
            motivo=motivo,
            advertencias=list(dict.fromkeys(advertencias)),
            latencia_ms=round(latencia_ms, 4),
        )


class VentanaOracion:
    """Acumulador temporal con límite de 4 glosas y reinicio ante cambio de contexto (RQF 3)."""

    def __init__(self, generador: GeneradorOraciones) -> None:
        self.generador = generador
        self._buffer: list[GlosaDetectada] = []
        self._ultimo_ts_ms: float | None = None
        self._ultima_glosa_valida: str | None = None

    @property
    def pendientes(self) -> int:
        return len(self._buffer)

    def reiniciar(self) -> None:
        self._buffer.clear()
        self._ultimo_ts_ms = None
        self._ultima_glosa_valida = None

    def agregar(self, glosa: GlosaDetectada) -> OracionGenerada | None:
        """Agrega una glosa al buffer; devuelve OracionGenerada si se cierra la ventana."""
        cfg = self.generador.config
        emitida: OracionGenerada | None = None

        # Detección de cambio de contexto por bandera explícita o salto temporal
        hay_salto_temporal = (
            cfg.reiniciar_por_cambio_contexto
            and self._buffer
            and glosa.timestamp_ms is not None
            and self._ultimo_ts_ms is not None
            and (glosa.timestamp_ms - self._ultimo_ts_ms) > cfg.umbral_pausa_contexto_ms
        )
        hay_cambio_explicito = (
            cfg.reiniciar_por_cambio_contexto and self._buffer and glosa.cambio_contexto
        )
        if hay_salto_temporal or hay_cambio_explicito:
            emitida = self.generador.generar_desde_glosas(
                list(self._buffer),
                advertencias_extra=["CAMBIO_CONTEXTO"],
            )
            self.reiniciar()

        # Descartar entradas no reconocidas o bajo umbral sin ocupar cupo útil
        if glosa.estado != "reconocido" or not glosa.glosa_canonica:
            return emitida
        conf = glosa.confianza if glosa.confianza is not None else 1.0
        if conf < cfg.umbral_descarte:
            return emitida

        canon = normalizar_glosa(glosa.glosa_canonica)
        if cfg.deduplicar_consecutivas and canon == self._ultima_glosa_valida:
            if glosa.timestamp_ms is not None:
                self._ultimo_ts_ms = glosa.timestamp_ms
            return emitida

        self._buffer.append(glosa.model_copy(update={"glosa_canonica": canon, "confianza": conf}))
        self._ultima_glosa_valida = canon
        if glosa.timestamp_ms is not None:
            self._ultimo_ts_ms = glosa.timestamp_ms

        if len(self._buffer) >= cfg.max_glosas_ventana:
            oracion_completa = self.generador.generar_desde_glosas(
                list(self._buffer),
                advertencias_extra=["LIMITE_VENTANA_ALCANZADO"],
            )
            self.reiniciar()
            return oracion_completa

        return emitida

    def cerrar(self) -> OracionGenerada | None:
        """Emite la oración con las glosas acumuladas actualmente y limpia la ventana."""
        if not self._buffer:
            return None
        resultado = self.generador.generar_desde_glosas(list(self._buffer))
        self.reiniciar()
        return resultado

    def procesar_lote(
        self,
        carga: Any,
        *,
        cerrar_al_final: bool = True,
    ) -> list[OracionGenerada]:
        """Procesa una secuencia de entradas JSON emitiendo una oración por ventana completada."""
        glosas = adaptar_entrada(carga)
        salidas: list[OracionGenerada] = []
        for g in glosas:
            emitida = self.agregar(g)
            if emitida is not None:
                salidas.append(emitida)
        if cerrar_al_final:
            ultima = self.cerrar()
            if ultima is not None:
                salidas.append(ultima)
        return salidas


def evaluar_rendimiento(
    generador: GeneradorOraciones | None = None,
    *,
    repeticiones: int = 100,
) -> dict[str, Any]:
    """Ejecuta un benchmark reproducible de latencia media, p95 y tasa (Principio IV)."""
    motor = generador or GeneradorOraciones()
    casos = [
        [{"glosa": "esta_bien", "confianza": 0.95}],
        [{"glosa": "comprar", "confianza": 0.92}, {"glosa": "cinco", "confianza": 0.89}, {"glosa": "manzana", "confianza": 0.94}],
        [
            {"glosa": "el_ano_pasado", "confianza": 0.90},
            {"glosa": "hermano", "confianza": 0.91},
            {"glosa": "comprar", "confianza": 0.93},
            {"glosa": "casa", "confianza": 0.96},
        ],
        [{"glosa": "por_que", "confianza": 0.88}, {"glosa": "hija", "confianza": 0.92}, {"glosa": "llorar", "confianza": 0.90}],
        [{"glosa": "comprar", "confianza": 0.91}, {"glosa": "tomate_de_arbol", "confianza": 0.87}],
    ]

    latencias_ms: list[float] = []
    t_inicio = time.perf_counter()
    for i in range(max(1, repeticiones)):
        caso = casos[i % len(casos)]
        res = motor.generar(caso)
        latencias_ms.append(res.latencia_ms)
    duracion_s = max(time.perf_counter() - t_inicio, 1e-9)

    ordenadas = sorted(latencias_ms)
    idx_p95 = min(len(ordenadas) - 1, int(0.95 * (len(ordenadas) - 1)))
    p95 = ordenadas[idx_p95]
    media = sum(ordenadas) / len(ordenadas)

    return {
        "total_oraciones": len(ordenadas),
        "latencia_ms_media": round(media, 4),
        "latencia_ms_p95": round(p95, 4),
        "latencia_ms_max": round(ordenadas[-1], 4),
        "tasa_oraciones_s": round(len(ordenadas) / duracion_s, 2),
        "cumple_objetivo_p95_20ms": p95 < 20.0,
        "condiciones": {
            "equipo": platform.node() or "equipo_local",
            "sistema_operativo": platform.platform(),
            "python": platform.python_version(),
            "descripcion_carga": f"{len(ordenadas)} oraciones sobre 5 patrones representativos de 1 a 4 glosas (diccionario 324 glosas)",
        },
    }
