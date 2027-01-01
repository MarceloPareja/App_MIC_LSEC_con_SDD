"""Pruebas de contrato CLI para mediapipe-tester y validate-config (US3)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from vision_pipeline import cli
from vision_pipeline.mediapipe_tester.resultados import ResultadoPruebaMediapipe

RAIZ_VP = Path(__file__).resolve().parents[1]
CONFIG_DATASET = RAIZ_VP / "config" / "dataset.json"
ESQUELETO_HOLISTIC = RAIZ_VP / "config" / "skeleton" / "holistic_lsec.json"


def test_cli_mediapipe_tester_video_devuelve_json_y_codigo_0(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"00")
    resultado_fake = ResultadoPruebaMediapipe(
        modo="video",
        configuracion=str(CONFIG_DATASET),
        esqueleto=str(ESQUELETO_HOLISTIC),
        entrada=str(video),
        video_salida=str(tmp_path / "out" / "mediapipe_tester" / "demo_procesado.mp4"),
        filtros_aplicados=["gaussian", "saturation", "grayscale", "focus"],
        fotogramas_procesados=12,
        fotogramas_con_deteccion=11,
        fotogramas_sin_deteccion=1,
        duracion_s=0.42,
        fps_medio=28.5,
        latencia_p95_ms=35.0,
        interrumpido=False,
    )
    capturada: list[object] = []

    def _falso_ejecutar(solicitud):
        capturada.append(solicitud)
        return resultado_fake

    monkeypatch.setattr(
        "vision_pipeline.mediapipe_tester.ejecutar_mediapipe_tester",
        _falso_ejecutar,
    )

    codigo = cli.main(
        [
            "mediapipe-tester",
            "--video",
            str(video),
            "--config",
            str(CONFIG_DATASET),
            "--esqueleto",
            str(ESQUELETO_HOLISTIC),
        ]
    )
    assert codigo == 0
    assert len(capturada) == 1
    salida = capsys.readouterr().out
    # El resumen legible puede contener llaves en las rutas.
    payload, fin_json = json.JSONDecoder().raw_decode(salida)
    assert salida[fin_json:].strip().startswith("Mediapipe tester [video]")
    assert payload["modo"] == "video"
    assert payload["fotogramas_procesados"] == 12
    assert "Mediapipe tester [video]" in salida


def test_cli_mediapipe_tester_camara_default_indice_0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recibidas = []

    def _falso_ejecutar(solicitud):
        recibidas.append(solicitud)
        return ResultadoPruebaMediapipe(
            modo="camara",
            configuracion=str(CONFIG_DATASET),
            esqueleto=str(ESQUELETO_HOLISTIC),
            entrada="camara:0",
            fotogramas_procesados=5,
            fotogramas_con_deteccion=5,
            fotogramas_sin_deteccion=0,
            duracion_s=0.2,
            fps_medio=25.0,
            latencia_p95_ms=40.0,
        )

    monkeypatch.setattr(
        "vision_pipeline.mediapipe_tester.ejecutar_mediapipe_tester",
        _falso_ejecutar,
    )

    codigo = cli.main(
        [
            "mediapipe-tester",
            "--camara",
            "--config",
            str(CONFIG_DATASET),
            "--esqueleto",
            str(ESQUELETO_HOLISTIC),
        ]
    )
    assert codigo == 0
    assert recibidas[0].modo == "camara"
    assert recibidas[0].indice_camara == 0


def test_cli_mediapipe_tester_errores_devuelven_codigo_2_en_menos_de_3_segundos(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    inicio = time.perf_counter()
    codigo_inexistente = cli.main(
        [
            "mediapipe-tester",
            "--video",
            str(tmp_path / "no_existe.mp4"),
            "--config",
            str(CONFIG_DATASET),
            "--esqueleto",
            str(ESQUELETO_HOLISTIC),
        ]
    )
    duracion_1 = time.perf_counter() - inicio
    assert codigo_inexistente == 2
    assert duracion_1 < 3.0

    video = tmp_path / "muestra.mp4"
    video.write_bytes(b"datos")
    inicio = time.perf_counter()
    codigo_sobrescritura = cli.main(
        [
            "mediapipe-tester",
            "--video",
            str(video),
            "--salida",
            str(video),
            "--config",
            str(CONFIG_DATASET),
            "--esqueleto",
            str(ESQUELETO_HOLISTIC),
        ]
    )
    duracion_2 = time.perf_counter() - inicio
    assert codigo_sobrescritura == 2
    assert duracion_2 < 3.0

    inicio = time.perf_counter()
    codigo_camara_salida = cli.main(
        [
            "mediapipe-tester",
            "--camara",
            "0",
            "--salida",
            str(tmp_path / "out.mp4"),
            "--config",
            str(CONFIG_DATASET),
        ]
    )
    duracion_3 = time.perf_counter() - inicio
    assert codigo_camara_salida == 2
    assert duracion_3 < 3.0


def test_cli_mediapipe_tester_interrupcion_manual_devuelve_130(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video = tmp_path / "muestra.mp4"
    video.write_bytes(b"datos")

    def _interrumpir(_solicitud):
        raise KeyboardInterrupt()

    monkeypatch.setattr(
        "vision_pipeline.mediapipe_tester.ejecutar_mediapipe_tester",
        _interrumpir,
    )
    codigo = cli.main(["mediapipe-tester", "--video", str(video)])
    assert codigo == 130


def test_cli_validate_config_usa_dataset_json_por_defecto(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(RAIZ_VP)
    parser = cli.build_parser()
    args = parser.parse_args(["validate-config"])
    assert args.config == "config/dataset.json"

    codigo = cli.main(["validate-config"])
    assert codigo == 0
    assert "Configuración de dataset válida" in capsys.readouterr().out


def test_cli_no_expone_subcomandos_aislados_run_ni_benchmark() -> None:
    parser = cli.build_parser()
    with pytest.raises(SystemExit) as exc_run:
        parser.parse_args(["run"])
    assert exc_run.value.code == 2

    with pytest.raises(SystemExit) as exc_bench:
        parser.parse_args(["benchmark"])
    assert exc_bench.value.code == 2
