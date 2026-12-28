"""Pruebas de CLI de los subcomandos de flujos y los comandos heredados."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_help_raiz_lista_comandos_de_flujos():
    resultado = subprocess.run(
        [sys.executable, "-m", "vision_pipeline", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert resultado.returncode == 0
    assert "flujo-entrenamiento" in resultado.stdout
    assert "flujo-procesamiento" in resultado.stdout


def test_help_flujo_entrenamiento():
    resultado = subprocess.run(
        [sys.executable, "-m", "vision_pipeline", "flujo-entrenamiento", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert resultado.returncode == 0
    assert "--config" in resultado.stdout


def test_help_flujo_procesamiento():
    resultado = subprocess.run(
        [sys.executable, "-m", "vision_pipeline", "flujo-procesamiento", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert resultado.returncode == 0
    assert "--paquete" in resultado.stdout
    assert "--video" in resultado.stdout
    assert "--stream" in resultado.stdout


def test_flujo_procesamiento_sin_paquete_falla_argumento():
    resultado = subprocess.run(
        [sys.executable, "-m", "vision_pipeline", "flujo-procesamiento",
         "--video", "inexistente.mp4"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert resultado.returncode != 0


def test_flujo_procesamiento_paquete_inexistente_codigo_2(tmp_path):
    resultado = subprocess.run(
        [sys.executable, "-m", "vision_pipeline", "flujo-procesamiento",
         "--paquete", str(tmp_path / "no-existe"),
         "--video", str(tmp_path / "video.mp4")],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert resultado.returncode == 2


def test_flujo_entrenamiento_config_invalida_codigo_2(tmp_path):
    config = tmp_path / "invalida.json"
    config.write_text(json.dumps({"version": "1.0", "muestreo": {"estrategia": "desconocida"}}), encoding="utf-8")
    resultado = subprocess.run(
        [sys.executable, "-m", "vision_pipeline", "flujo-entrenamiento",
         "--config", str(config)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert resultado.returncode == 2


def test_cli_entrenamiento_publica_resumen_json(monkeypatch, capsys, tmp_path):
    import vision_pipeline.flujos.flujo_entrenamiento as flujo_entrenamiento
    from vision_pipeline.cli import main

    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    llamadas = []

    def ejecutar(ruta_config):
        llamadas.append(ruta_config)
        paquete = tmp_path / "paquete"
        paquete.mkdir()
        (paquete / "metadata.json").write_text('{"version_modelo":"prueba"}', encoding="utf-8")
        informe = tmp_path / "informe.md"
        informe.write_text("# Informe sintético", encoding="utf-8")
        config_efectiva = tmp_path / "configuracion_efectiva.json"
        config_efectiva.write_text('{"id":"cfg-prueba"}', encoding="utf-8")
        return {
            "resultado": "exitosa",
            "paquete": str(paquete),
            "informe_md": str(informe),
            "configuracion_efectiva": str(config_efectiva),
        }

    monkeypatch.setattr(
        flujo_entrenamiento, "ejecutar_flujo_entrenamiento", ejecutar
    )
    assert main(["flujo-entrenamiento", "--config", str(config)]) == 0
    assert llamadas == [str(config)]
    resumen = json.loads(capsys.readouterr().out)
    assert resumen["resultado"] == "exitosa"
    assert (Path(resumen["paquete"]) / "metadata.json").is_file()
    assert Path(resumen["informe_md"]).is_file()
    assert json.loads(Path(resumen["configuracion_efectiva"]).read_text(encoding="utf-8"))[
        "id"
    ] == "cfg-prueba"


def test_cli_stream_escribe_un_objeto_json_por_ventana(monkeypatch, capsys, tmp_path):
    import vision_pipeline.flujos.flujo_procesamiento as flujo_procesamiento
    from vision_pipeline.cli import main

    ventanas = [
        {
            "indice_ventana": 0,
            "inicio_s": 0.0,
            "fin_s": 1.0,
            "completa": True,
            "resultado": {"estado": "reconocido", "glosa": "A"},
        },
        {
            "indice_ventana": 1,
            "inicio_s": 1.0,
            "fin_s": 2.0,
            "completa": False,
            "resultado": {"estado": "indeterminado", "motivo": "ventana_incompleta"},
        },
    ]
    llamadas = []

    def procesar(_paquete, _fuente, **opciones):
        llamadas.append(opciones)
        return ventanas

    monkeypatch.setattr(flujo_procesamiento, "procesar_stream", procesar)
    assert main(
        [
            "flujo-procesamiento",
            "--paquete",
            str(tmp_path / "paquete"),
            "--stream",
            "archivo.mp4",
            "--max-ventanas",
            "2",
        ]
    ) == 0
    lineas = capsys.readouterr().out.splitlines()
    assert [json.loads(line) for line in lineas] == ventanas
    assert llamadas[0]["max_ventanas"] == 2


def test_comandos_vigentes_siguen_disponibles_sin_run_ni_benchmark():
    resultado = subprocess.run(
        [sys.executable, "-m", "vision_pipeline", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert resultado.returncode == 0
    for comando in [
        "mediapipe-tester",
        "validate-config",
        "build-dataset",
        "inspect-dataset",
        "flujo-entrenamiento",
        "flujo-procesamiento",
        "etapa",
    ]:
        assert comando in resultado.stdout
    for retirado in ["run", "benchmark"]:
        assert f" {retirado} " not in resultado.stdout
        assert f",{retirado}," not in resultado.stdout


@pytest.mark.parametrize(
    "comando",
    [
        "auditar",
        "particionar",
        "entrenar",
        "exportar",
        "evaluar",
        "inferir",
        "probar-video",
        "multiplicadores",
    ],
)
def test_comandos_heredados_del_clasificador_conservan_su_interfaz(comando):
    resultado = subprocess.run(
        [sys.executable, "-m", "vision_pipeline.clasificacion.cli", comando, "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert resultado.returncode == 0, resultado.stderr
    assert comando in resultado.stdout
