"""Interfaz CLI de generador_oraciones (generar, validar-diccionario, listar-glosas, evaluar-rendimiento)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from .adaptadores import adaptar_archivo
from .diccionario import cargar_diccionario
from .formato_salida import a_diccionario_canonico, a_respuesta_movil
from .modelos import (
    ConfiguracionGenerador,
    ErrorDiccionarioInvalido,
    ErrorEntradaInvalida,
)
from .motor import GeneradorOraciones, VentanaOracion, evaluar_rendimiento


def _cargar_glosas_manifiesto(ruta: Path) -> set[str]:
    if not ruta.is_file():
        raise ErrorEntradaInvalida(f"No existe el manifiesto de glosas: {ruta}")
    if ruta.suffix.lower() == ".csv":
        glosas: set[str] = set()
        with ruta.open(encoding="utf-8-sig", newline="") as f:
            for fila in csv.DictReader(f):
                val = (fila.get("label_clean") or fila.get("label_raw") or fila.get("glosa") or "").strip()
                if val:
                    glosas.add(val)
        return glosas
    datos = json.loads(ruta.read_text(encoding="utf-8-sig"))
    if isinstance(datos, list):
        return {str(x) for x in datos}
    if isinstance(datos, dict):
        if "glosas" in datos and isinstance(datos["glosas"], list):
            return {
                str(g["id"] if isinstance(g, dict) and "id" in g else g)
                for g in datos["glosas"]
            }
        if "words" in datos and isinstance(datos["words"], list):
            return {
                str(w["name"])
                for w in datos["words"]
                if isinstance(w, dict) and "name" in w
            }
    raise ErrorEntradaInvalida(f"Formato de manifiesto no soportado: {ruta}")


def _emitir_json(datos: Any, salida: str | None) -> None:
    texto = json.dumps(datos, ensure_ascii=False, indent=2) + "\n"
    if salida:
        ruta = Path(salida)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(texto, encoding="utf-8")
    else:
        sys.stdout.write(texto)


def _cmd_generar(args: argparse.Namespace) -> int:
    diccionario = cargar_diccionario(args.diccionario)
    config = ConfiguracionGenerador(
        max_glosas_ventana=args.max_glosas,
        umbral_confianza=args.umbral_confianza,
        umbral_descarte=args.umbral_descarte,
    )
    generador = GeneradorOraciones(diccionario=diccionario, config=config)

    if args.entrada:
        glosas = adaptar_archivo(args.entrada)
    else:
        partes = [p.strip() for p in args.glosas.split(",") if p.strip()]
        carga = [{"glosa": p, "confianza": 1.0, "timestamp_ms": float(i * 1000)} for i, p in enumerate(partes)]
        glosas = carga  # type: ignore[assignment]

    serializar = a_respuesta_movil if args.formato == "movil" else a_diccionario_canonico

    if args.modo_ventana:
        ventana = VentanaOracion(generador)
        oraciones = ventana.procesar_lote(glosas, cerrar_al_final=True)
        payload: Any = [serializar(o) for o in oraciones]
    else:
        if isinstance(glosas, list) and glosas and isinstance(glosas[0], dict):
            oracion = generador.generar(glosas)
        else:
            oracion = generador.generar_desde_glosas(glosas)
        payload = serializar(oracion)

    _emitir_json(payload, args.salida)
    return 0


def _cmd_validar_diccionario(args: argparse.Namespace) -> int:
    diccionario = cargar_diccionario(args.diccionario)
    requeridas = _cargar_glosas_manifiesto(Path(args.manifiesto_glosas)) if args.manifiesto_glosas else None
    reporte = diccionario.validar(glosas_requeridas=requeridas)
    _emitir_json(reporte, None)
    return 0 if reporte["valido"] else 1


def _cmd_listar_glosas(args: argparse.Namespace) -> int:
    diccionario = cargar_diccionario(args.diccionario)
    entradas = diccionario.filtrar(
        subconjunto=args.subconjunto,
        categoria=args.categoria,
        campo_semantico=args.campo,
    )
    if args.formato == "json":
        _emitir_json([e.model_dump(mode="json") for e in entradas], None)
    else:
        for e in entradas:
            sys.stdout.write(
                f"{e.id}\t{e.forma_espanol}\t{e.categoria_gramatical}\t{','.join(e.subconjuntos)}\n"
            )
    return 0


def _cmd_evaluar_rendimiento(args: argparse.Namespace) -> int:
    diccionario = cargar_diccionario(args.diccionario)
    generador = GeneradorOraciones(diccionario=diccionario)
    reporte = evaluar_rendimiento(generador, repeticiones=args.repeticiones)
    _emitir_json(reporte, args.salida)
    return 0


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="generador_oraciones",
        description="Generador determinista offline de oraciones en español desde glosas LSEC.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    p_gen = sub.add_parser("generar", help="Genera oraciones desde respuestas JSON/JSONL o glosas.")
    grupo = p_gen.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--entrada", help="Ruta a archivo JSON o JSONL de respuestas del modelo.")
    grupo.add_argument("--glosas", help="Lista de glosas separadas por coma (ej: comprar,cinco,manzana).")
    p_gen.add_argument("--salida", help="Ruta opcional para guardar el JSON resultante.")
    p_gen.add_argument("--formato", choices=("canonico", "movil"), default="canonico")
    p_gen.add_argument("--max-glosas", type=int, default=4)
    p_gen.add_argument("--umbral-confianza", type=float, default=0.60)
    p_gen.add_argument("--umbral-descarte", type=float, default=0.35)
    p_gen.add_argument("--modo-ventana", action="store_true")
    p_gen.add_argument("--diccionario", help="Ruta alternativa a diccionario_glosas.json.")
    p_gen.set_defaults(func=_cmd_generar)

    p_val = sub.add_parser("validar-diccionario", help="Valida integridad y cobertura del diccionario.")
    p_val.add_argument("--diccionario", help="Ruta alternativa a diccionario_glosas.json.")
    p_val.add_argument("--manifiesto-glosas", help="CSV o JSON con glosas requeridas para verificar cobertura.")
    p_val.set_defaults(func=_cmd_validar_diccionario)

    p_lis = sub.add_parser("listar-glosas", help="Lista las glosas registradas en el diccionario.")
    p_lis.add_argument("--subconjunto", choices=("lexical_level", "fruits_subset"))
    p_lis.add_argument("--categoria")
    p_lis.add_argument("--campo")
    p_lis.add_argument("--formato", choices=("texto", "json"), default="texto")
    p_lis.add_argument("--diccionario", help="Ruta alternativa a diccionario_glosas.json.")
    p_lis.set_defaults(func=_cmd_listar_glosas)

    p_ren = sub.add_parser("evaluar-rendimiento", help="Mide latencia media, p95 y tasa de procesamiento.")
    p_ren.add_argument("--repeticiones", type=int, default=100)
    p_ren.add_argument("--salida", help="Ruta opcional para guardar el reporte JSON.")
    p_ren.add_argument("--diccionario", help="Ruta alternativa a diccionario_glosas.json.")
    p_ren.set_defaults(func=_cmd_evaluar_rendimiento)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = construir_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ErrorEntradaInvalida, ErrorDiccionarioInvalido, ValueError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
