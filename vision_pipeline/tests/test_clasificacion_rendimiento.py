"""Pruebas del benchmark de latencia, reloj monotónico y tasa SC-004."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from clasificacion_helpers import (
    InterpreteFalso,
    crear_paquete_sintetico,
    crear_secuencia,
    fabrica_con_registro,
)
from vision_pipeline.clasificacion.inferencia import ClasificadorLocal
from vision_pipeline.clasificacion.rendimiento import (
    UMBRAL_SC004_MS,
    describir_equipo,
    medir_clasificacion,
    medir_latencias,
    percentil,
    resumir_latencias,
)


def test_percentiles_y_resumen_de_latencias():
    valores = [100.0, 200.0, 300.0, 400.0]
    assert percentil(valores, 50.0) == pytest.approx(250.0)
    assert percentil(valores, 95.0) == pytest.approx(385.0)
    resumen = resumir_latencias(valores)
    assert resumen["n"] == 4
    assert resumen["p50_ms"] == pytest.approx(250.0)
    assert resumen["p95_ms"] == pytest.approx(385.0)
    assert resumen["min_ms"] == pytest.approx(100.0)
    assert resumen["max_ms"] == pytest.approx(400.0)
    assert resumen["media_ms"] == pytest.approx(250.0)
    assert resumen["umbral_ms"] == UMBRAL_SC004_MS
    assert resumen["proporcion_menor_1s"] == pytest.approx(1.0)
    assert resumen["proporcion_menor_umbral"] == pytest.approx(1.0)
    assert resumen["cumple_sc004"] is True


def test_tasa_de_respuesta_menor_a_un_segundo_exige_95_por_ciento():
    # 19 de 20 respuestas en < 1 s = 95%: cumple exactamente.
    valores = [900.0] * 19 + [1000.0]
    resumen = resumir_latencias(valores)
    assert resumen["proporcion_menor_1s"] == pytest.approx(0.95)
    assert resumen["cumple_sc004"] is True
    assert resumen["max_ms"] == pytest.approx(1000.0)

    # El límite es estrictamente menor a 1000 ms.
    valores = [999.0] * 18 + [1000.0, 1500.0]
    resumen = resumir_latencias(valores)
    assert resumen["proporcion_menor_1s"] == pytest.approx(0.9)
    assert resumen["cumple_sc004"] is False

    # Umbral de tiempo configurable.
    resumen_umbral = resumir_latencias([10.0, 20.0], umbral_ms=15.0)
    assert resumen_umbral["proporcion_menor_umbral"] == pytest.approx(0.5)
    assert resumen_umbral["umbral_ms"] == 15.0


def test_resumen_rechaza_latencias_invalidas():
    with pytest.raises(ValueError, match="No hay latencias"):
        resumir_latencias([])
    with pytest.raises(ValueError, match="finitas"):
        resumir_latencias([1.0, float("nan")])
    with pytest.raises(ValueError, match="negativas"):
        resumir_latencias([1.0, -2.0])
    with pytest.raises(ValueError, match="umbral_ms"):
        resumir_latencias([1.0], umbral_ms=0.0)
    with pytest.raises(ValueError, match="No hay latencias"):
        percentil([], 50)


def test_medir_latencias_calienta_y_usa_reloj_inyectado():
    llamadas = {"n": 0}

    def funcion():
        llamadas["n"] += 1
        return llamadas["n"]

    reloj = {"t": 0}

    def reloj_falso():
        reloj["t"] += 1_000_000  # 1 ms por lectura
        return reloj["t"]

    latencias = medir_latencias(
        funcion,
        calentamiento=2,
        repeticiones=3,
        reloj_ns=reloj_falso,
    )
    # 2 llamadas de calentamiento + 3 medidas.
    assert llamadas["n"] == 5
    assert latencias == pytest.approx([1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        medir_latencias(funcion, repeticiones=0)
    with pytest.raises(ValueError):
        medir_latencias(funcion, calentamiento=-1)


def test_medicion_completa_preparacion_e_inferencia_con_paquete_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    paquete = crear_paquete_sintetico(tmp_path / "paquete", vocabulario=["A", "B"])
    interprete = InterpreteFalso(
        salida=np.array([[0.9, 0.1]], dtype=np.float32), vocabulario=["A", "B"]
    )
    fabrica, registro = fabrica_con_registro(interprete)
    clasificador = ClasificadorLocal(paquete, fabrica_interprete=fabrica)
    secuencia = crear_secuencia(12, nombre="bench-001")

    # Reloj monotónico simulado para que el resultado sea determinista y rápido.
    reloj = {"t": 0}

    def reloj_falso():
        reloj["t"] += 2_000_000  # 2 ms por lectura
        return reloj["t"]

    medicion = medir_clasificacion(
        clasificador,
        secuencia,
        calentamiento=1,
        repeticiones=4,
        reloj_ns=reloj_falso,
    )
    assert medicion["esquema"] == "clasificacion.rendimiento/1.0"
    assert medicion["modo"] == "puntos"
    assert medicion["version_modelo"] == "glosas-1"
    condiciones = medicion["condiciones"]
    assert condiciones["calentamiento"] == 1
    assert condiciones["repeticiones"] == 4
    assert "perf_counter_ns" in condiciones["reloj"]
    assert "monotónico" in condiciones["reloj"]
    assert "último keyframe" in condiciones["inicio_medicion_extremo_a_extremo"]
    assert "emisión del Resultado" in condiciones["fin_medicion_extremo_a_extremo"]
    assert condiciones["equipo"] == describir_equipo()
    assert condiciones["equipo"]["python"]
    assert condiciones["configuracion"]["pasos_temporales"] == 10
    assert condiciones["configuracion"]["valores_por_punto"] == 5

    for etapa in ("pipeline_completo", "preparacion", "inferencia"):
        resumen = medicion[etapa]
        assert resumen["n"] == 4
        # Cada medición tiene dos lecturas del reloj: 2 ms simulados.
        assert resumen["p50_ms"] == pytest.approx(2.0)
        assert resumen["p95_ms"] == pytest.approx(2.0)
        assert resumen["proporcion_menor_1s"] == pytest.approx(1.0)
        assert resumen["cumple_sc004"] is True
        assert len(medicion["latencias_ms"][etapa]) == 4
    assert medicion["objetivo_sc004"]["cumple"] is True
    assert medicion["objetivo_sc004"]["proporcion_requerida"] == pytest.approx(0.95)
    assert "validación en el entorno de referencia" in medicion["limitacion"]

    # Calentamiento: 2 invocaciones por vuelta (inferencia directa y clasificación)
    # y 2 más por cada repetición medida.
    assert interprete.llamadas_invoke == 2 * (1 + 4)


def test_benchmark_pipeline_emite_medicion_del_clasificador(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    import importlib.util
    import json
    import sys
    from types import SimpleNamespace

    from clasificacion_helpers import escribir_keypoints, escribir_metadata
    from vision_pipeline.clasificacion import inferencia as modulo_inferencia

    ruta_benchmark = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "benchmark_pipeline.py"
    )
    spec = importlib.util.spec_from_file_location("benchmark_pipeline_test", ruta_benchmark)
    assert spec and spec.loader
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)

    paquete = crear_paquete_sintetico(tmp_path / "paquete", vocabulario=["A", "B"])
    salida = tmp_path / "benchmarks_out"

    raiz = tmp_path / "dataset_out"
    kp = escribir_keypoints(
        raiz / "muestra" / "keypoints.json",
        crear_secuencia(12, nombre="bench-secuencia"),
        sample_id="bench-secuencia",
        subset="lexical_level",
        class_label="A",
        variant="uniform",
    )
    escribir_metadata(
        raiz / "muestra" / "metadata.json",
        sample_id="bench-secuencia",
        subset="lexical_level",
        class_label="A",
        variant="uniform",
    )

    class RuntimeFalso:
        min_fps = 15.0

        def model_copy(self, update=None):
            return SimpleNamespace(**{"min_fps": self.min_fps, **(update or {})})

    class ConfigFalsa:
        runtime = RuntimeFalso()

        def model_copy(self, update=None):
            return SimpleNamespace(**{"runtime": self.runtime, **(update or {})})

    config_falsa = ConfigFalsa()
    monkeypatch.setattr(benchmark, "load_config", lambda _ruta: config_falsa)

    def clip_falso(ruta: Path, **_kwargs):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_bytes(b"clip-sintetico")
        return ruta

    monkeypatch.setattr(benchmark, "generate_synthetic_clip", clip_falso)

    class PipelineFalso:
        def __init__(self, *_args, **_kwargs):
            pass

        def run(self):
            return SimpleNamespace(
                summary={
                    "frames": 30,
                    "mean_fps": 30.0,
                    "p95_frame_ms": 33.0,
                    "min_fps": 15.0,
                    "meets_min_fps": True,
                }
            )

    monkeypatch.setattr(benchmark, "VideoPipeline", PipelineFalso)

    interprete = InterpreteFalso(
        salida=np.array([[0.9, 0.1]], dtype=np.float32), vocabulario=["A", "B"]
    )
    fabrica, _ = fabrica_con_registro(interprete)
    original = modulo_inferencia.ClasificadorLocal

    def cargador(ruta_paquete, config=None):
        return original(ruta_paquete, fabrica_interprete=fabrica, config=config)

    monkeypatch.setattr(modulo_inferencia, "ClasificadorLocal", cargador)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_pipeline.py",
            "--config",
            str(tmp_path / "app.json"),
            "--frames",
            "30",
            "--output-dir",
            str(salida),
            "--paquete",
            str(paquete),
            "--secuencia",
            str(kp),
            "--repeticiones",
            "2",
            "--calentamiento",
            "1",
        ],
    )
    codigo = benchmark.main()
    capsys.readouterr()
    assert codigo == 0
    ruta_medicion = salida / "benchmark_clasificacion.json"
    assert ruta_medicion.is_file()
    medicion = json.loads(ruta_medicion.read_text(encoding="utf-8"))
    assert medicion["esquema"] == "clasificacion.rendimiento/1.0"
    assert medicion["version_modelo"] == "glosas-1"
    assert medicion["pipeline_completo"]["n"] == 2
    assert medicion["objetivo_sc004"]["cumple"] is True


def test_medicion_real_local_registra_p50_p95_y_proporcion_en_menos_de_un_segundo(
    tmp_path: Path,
):
    paquete = crear_paquete_sintetico(tmp_path / "paquete", vocabulario=["A", "B"])
    interprete = InterpreteFalso(
        salida=np.array([[0.85, 0.15]], dtype=np.float32), vocabulario=["A", "B"]
    )
    fabrica, _ = fabrica_con_registro(interprete)
    clasificador = ClasificadorLocal(paquete, fabrica_interprete=fabrica)
    medicion = medir_clasificacion(
        clasificador,
        crear_secuencia(12, nombre="real"),
        calentamiento=1,
        repeticiones=3,
    )
    completo = medicion["pipeline_completo"]
    assert completo["n"] == 3
    assert completo["p50_ms"] >= 0.0
    assert completo["p95_ms"] >= completo["p50_ms"]
    assert 0.0 <= completo["proporcion_menor_1s"] <= 1.0
    # Con el paquete local sintético la emisión debe ser subsegundo.
    assert completo["cumple_sc004"] is True
    assert medicion["preparacion"]["n"] == 3
    assert medicion["inferencia"]["n"] == 3
    assert medicion["condiciones"]["equipo"]["sistema"]
