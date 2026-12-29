"""Pruebas CLI extremo a extremo y verificación de rendimiento p95 < 20 ms (T018)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

RAIZ_PAQUETE = Path(__file__).resolve().parents[1]


def _ejecutar_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {"PYTHONPATH": str(RAIZ_PAQUETE / "src")}
    import os

    entorno = os.environ.copy()
    entorno.update(env)
    return subprocess.run(
        [sys.executable, "-m", "generador_oraciones", *args],
        capture_output=True,
        text=True,
        env=entorno,
        check=False,
    )


def test_cli_validar_diccionario() -> None:
    proc = _ejecutar_cli("validar-diccionario")
    assert proc.returncode == 0, proc.stderr
    datos = json.loads(proc.stdout)
    assert datos["valido"] is True
    assert datos["total_glosas"] == 324


def test_cli_generar_desde_archivo_y_glosas(tmp_path: Path, ejemplo_lstm_002: list[dict]) -> None:
    entrada = tmp_path / "predicciones.json"
    salida = tmp_path / "oracion.json"
    entrada.write_text(json.dumps(ejemplo_lstm_002, ensure_ascii=False), encoding="utf-8")

    proc = _ejecutar_cli("generar", "--entrada", str(entrada), "--salida", str(salida))
    assert proc.returncode == 0, proc.stderr
    res = json.loads(salida.read_text(encoding="utf-8"))
    assert res["estado"] == "ok"
    assert "cinco manzanas" in res["oracion"].lower()

    proc_movil = _ejecutar_cli("generar", "--glosas", "comprar,tomate_de_arbol", "--formato", "movil")
    assert proc_movil.returncode == 0, proc_movil.stderr
    res_movil = json.loads(proc_movil.stdout)
    assert res_movil["outcome"] == "ok"
    assert "tomate de árbol" in res_movil["translation"]["text"].lower()


def test_cli_listar_glosas_por_subconjunto() -> None:
    proc = _ejecutar_cli("listar-glosas", "--subconjunto", "fruits_subset", "--formato", "json")
    assert proc.returncode == 0, proc.stderr
    items = json.loads(proc.stdout)
    assert len(items) == 16


def test_cli_evaluar_rendimiento_cumple_p95() -> None:
    proc = _ejecutar_cli("evaluar-rendimiento", "--repeticiones", "100")
    assert proc.returncode == 0, proc.stderr
    reporte = json.loads(proc.stdout)
    assert reporte["total_oraciones"] >= 100
    assert reporte["latencia_ms_p95"] < 20.0
    assert reporte["cumple_objetivo_p95_20ms"] is True
    assert "equipo" in reporte["condiciones"]
    assert "sistema_operativo" in reporte["condiciones"]
    assert "python" in reporte["condiciones"]
