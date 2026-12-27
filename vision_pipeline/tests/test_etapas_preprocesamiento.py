"""Pruebas de la etapa de preprocesamiento (US1)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from vision_pipeline.etapas.bloqueo import BloqueoSalida, ErrorSalidaEnUso
from vision_pipeline.etapas.comun import ErrorEtapa, ErrorRendimiento, comprobar_regresion_p95, resumir_rendimiento
from vision_pipeline.etapas.configuracion import cargar_config_etapas, validar_configuracion_etapas
from vision_pipeline.etapas.preprocesamiento import ejecutar_preprocesamiento

RAIZ = Path(__file__).resolve().parents[1]


class _Resumen:
    def __init__(self, samples: int) -> None:
        self.samples = samples
        self.variants_ok = samples
        self.variants_partial = 0
        self.variants_failed = 0
        self.metrics = SimpleNamespace(
            frames_processed=samples * 5, keyframes_selected=samples * 15
        )


class _BuilderFalso:
    modo = "ok"
    estrategias_recibidas: list[list[str]] = []
    salidas_recibidas: list[Path] = []

    def __init__(self, config, analyzer=None) -> None:
        self.config = config
        self.analyzer = analyzer

    def build(self, *, output_root, strategies, **_kwargs):
        _BuilderFalso.estrategias_recibidas.append(list(strategies))
        _BuilderFalso.salidas_recibidas.append(Path(output_root))
        if _BuilderFalso.modo == "corrupto":
            raise ValueError("video corrupto")
        if _BuilderFalso.modo == "vacio":
            return SimpleNamespace(
                entries=[], counts={}, summary=_Resumen(0), index_path=None, summary_path=None
            )
        if _BuilderFalso.modo == "sin_keypoints":
            entries = [
                SimpleNamespace(
                    sample_id="s1", status="failed", error="insufficient_frames"
                )
            ]
        else:
            entries = [
                SimpleNamespace(sample_id=f"s{i}", status="ok", error=None)
                for i in range(1, 3)
            ]
        for entry in entries:
            if entry.status == "ok":
                self.analyzer.analyze(entry, limit_frames=None)
        out = Path(output_root)
        out.mkdir(parents=True, exist_ok=True)
        (out / "index.csv").write_text("sample_id,status\n", encoding="utf-8")
        (out / "summary.json").write_text(
            json.dumps({"samples": len(entries)}), encoding="utf-8"
        )
        return SimpleNamespace(
            entries=entries,
            counts={"samples": len(entries)},
            summary=_Resumen(len(entries)),
            index_path=out / "index.csv",
            summary_path=out / "summary.json",
        )


class _AnalizadorFalso:
    def analyze(self, sample, *, limit_frames=None):
        time.sleep(0.001)
        return SimpleNamespace(sample=sample)


@pytest.fixture
def escenario(tmp_path: Path):
    pytest.importorskip("cv2")
    base = tmp_path / "trabajo"
    base.mkdir()
    dataset = base / "dataset"
    dataset.mkdir()
    (dataset / "video.mp4").write_bytes(b"video sintetico")
    datos = json.loads(
        (RAIZ / "config" / "etapas.json").read_text(encoding="utf-8")
    )
    datos["rutas"] = {
        "base": ".",
        "preprocesamiento": {"entrada": "dataset", "salida": "dataset_out"},
        "aumentacion": {"entrada": "dataset_out", "salida": "dataset_augmented"},
        "entrenamiento": {"entrada": "dataset_augmented", "salida": "out/entrenamiento"},
        "inferencia": {"entrada": "out/entrenamiento", "salida": "out/inferencia"},
    }
    datos["preprocesamiento"]["dataset_config"] = "dataset.json"
    datos["preprocesamiento"]["estrategia"] = "uniform"
    (base / "dataset.json").write_text(
        (RAIZ / "config" / "dataset.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    config = validar_configuracion_etapas(datos)
    _BuilderFalso.modo = "ok"
    _BuilderFalso.estrategias_recibidas = []
    _BuilderFalso.salidas_recibidas = []

    from vision_pipeline.dataset import builder as modulo_builder

    original = modulo_builder.DatasetBuilder
    modulo_builder.DatasetBuilder = _BuilderFalso
    try:
        yield base, config
    finally:
        modulo_builder.DatasetBuilder = original


def _salida_previa(base: Path) -> Path:
    salida = base / "dataset_out"
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "pasada_anterior.txt").write_text("intacta", encoding="utf-8")
    (salida / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "run_id": "anterior",
                "stage": "preprocesamiento",
                "status": "completado",
                "started_at": "2026-12-27T10:00:00Z",
                "finished_at": "2026-12-27T10:01:00Z",
                "inputs": [],
                "outputs": [],
                "configuration": {},
                "dependencies": {},
                "error": None,
                "rendimiento": {
                    "unidad": "muestra",
                    "latencia_ms_media": 1.0,
                    "latencia_ms_p95": 1.0,
                    "tasa_unidad_s": 1000.0,
                    "condiciones": {
                        "equipo": "equipo",
                        "sistema_operativo": "Windows",
                        "descripcion_carga": "carga",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return salida


def test_reemplazo_transaccional_estrategia_unica_manifest_y_rendimiento(escenario) -> None:
    base, config = escenario
    salida = _salida_previa(base)

    manifest = ejecutar_preprocesamiento(
        config, base_dir=base, analyzer=_AnalizadorFalso()
    )

    assert _BuilderFalso.estrategias_recibidas == [["uniform"]]
    temporal = _BuilderFalso.salidas_recibidas[0]
    assert temporal.parent == salida.parent
    assert temporal.name.startswith(".dataset_out.tmp-")
    assert not temporal.exists()
    assert not (salida / "pasada_anterior.txt").exists()
    assert (salida / "index.csv").is_file()
    assert (salida / "summary.json").is_file()
    assert (salida / "manifest.json").is_file()

    leido = json.loads((salida / "manifest.json").read_text(encoding="utf-8"))
    assert leido["status"] == "completado"
    assert leido["stage"] == "preprocesamiento"
    assert leido["configuration"]["preprocesamiento"]["estrategia"] == "uniform"
    assert leido["configuration"]["preprocesamiento"]["resultado"]["samples"] == 2
    assert leido["error"] is None and leido["finished_at"]
    assert {item["kind"] for item in leido["outputs"]} >= {"dataset", "archivo"}
    assert {item["path"] for item in leido["outputs"]} >= {
        "dataset_out",
        "dataset_out/index.csv",
        "dataset_out/summary.json",
    }
    assert {item["path"] for item in leido["inputs"]} >= {"dataset", "dataset.json"}
    rendimiento = leido["rendimiento"]
    assert rendimiento["unidad"] == "muestra"
    assert rendimiento["latencia_ms_media"] > 0
    assert rendimiento["latencia_ms_p95"] >= rendimiento["latencia_ms_media"]
    assert rendimiento["tasa_unidad_s"] > 0
    assert {"equipo", "sistema_operativo", "descripcion_carga"} <= set(
        rendimiento["condiciones"]
    )
    assert manifest["run_id"] == leido["run_id"]
    assert not (base / "dataset_out.fallido.json").exists()
    assert not (base / "dataset_out.lock").exists()


@pytest.mark.parametrize(
    ("modo", "codigo"),
    [
        ("vacio", "dataset_vacio"),
        ("corrupto", "dataset_corrupto"),
        ("sin_keypoints", "muestra_fallida"),
    ],
)
def test_fallos_preservan_salida_previa_y_manifiesto_fallido(
    escenario, modo: str, codigo: str
) -> None:
    base, config = escenario
    salida = _salida_previa(base)
    previo = (salida / "manifest.json").read_text(encoding="utf-8")
    _BuilderFalso.modo = modo

    with pytest.raises(ErrorEtapa) as excinfo:
        ejecutar_preprocesamiento(config, base_dir=base, analyzer=_AnalizadorFalso())

    assert excinfo.value.codigo == codigo
    assert (salida / "pasada_anterior.txt").read_text(encoding="utf-8") == "intacta"
    assert (salida / "manifest.json").read_text(encoding="utf-8") == previo
    fallido_path = base / "dataset_out.fallido.json"
    assert fallido_path.is_file()
    fallido = json.loads(fallido_path.read_text(encoding="utf-8"))
    assert fallido["status"] == "fallido"
    assert fallido["error"]["code"] == codigo
    assert fallido["finished_at"]
    assert fallido["outputs"] == []
    assert not list(base.glob(".dataset_out.tmp-*"))
    assert not (base / "dataset_out.lock").exists()


def test_dependencia_opcional_ausente(escenario, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    base, config = escenario
    _salida_previa(base)
    monkeypatch.setitem(sys.modules, "vision_pipeline.dataset.builder", None)
    with pytest.raises(ErrorEtapa) as excinfo:
        ejecutar_preprocesamiento(config, base_dir=base, analyzer=_AnalizadorFalso())
    assert excinfo.value.codigo == "dependencia_ausente"
    assert (base / "dataset_out.fallido.json").is_file()


def test_interrupcion_marca_incompleto_y_preserva_salida(
    escenario, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, config = escenario
    salida = _salida_previa(base)
    previo = (salida / "manifest.json").read_text(encoding="utf-8")

    def interrumpir(self, **kwargs):
        raise KeyboardInterrupt("corte simulado")

    monkeypatch.setattr(_BuilderFalso, "build", interrumpir)
    with pytest.raises(KeyboardInterrupt):
        ejecutar_preprocesamiento(config, base_dir=base, analyzer=_AnalizadorFalso())
    incompleto = json.loads(
        (base / "dataset_out.incompleto.json").read_text(encoding="utf-8")
    )
    assert incompleto["status"] == "incompleto"
    assert incompleto["error"]["code"] == "interrupcion"
    assert (salida / "pasada_anterior.txt").read_text(encoding="utf-8") == "intacta"
    assert (salida / "manifest.json").read_text(encoding="utf-8") == previo
    assert not list(base.glob(".dataset_out.tmp-*"))
    assert not (base / "dataset_out.lock").exists()


def test_concurrencia_sobre_dataset_out_rechaza_sin_tocar_salida(escenario) -> None:
    base, config = escenario
    salida = _salida_previa(base)
    previo = (salida / "manifest.json").read_text(encoding="utf-8")
    bloqueo = BloqueoSalida(salida, etapa="preprocesamiento", run_id="otra")
    bloqueo.adquirir()
    try:
        with pytest.raises(ErrorSalidaEnUso) as excinfo:
            ejecutar_preprocesamiento(config, base_dir=base, analyzer=_AnalizadorFalso())
        assert excinfo.value.codigo == "salida_en_uso"
        assert (salida / "pasada_anterior.txt").is_file()
        assert (salida / "manifest.json").read_text(encoding="utf-8") == previo
        assert not (base / "dataset_out.fallido.json").exists()
        assert not _BuilderFalso.estrategias_recibidas
    finally:
        bloqueo.liberar()


def test_rendimiento_p95_umbral_20_por_ciento_e_informativos() -> None:
    resumen = resumir_rendimiento(
        [10.0, 12.0, 14.0, 16.0, 20.0], unidad="muestra"
    )
    assert resumen["latencia_ms_media"] == pytest.approx(14.4)
    assert resumen["latencia_ms_p95"] == pytest.approx(19.2)
    assert resumen["tasa_unidad_s"] == pytest.approx(1000.0 / 14.4, rel=1e-5)
    assert {"equipo", "sistema_operativo", "descripcion_carga"} <= set(
        resumen["condiciones"]
    )
    assert comprobar_regresion_p95(12.0, 10.0) == pytest.approx(1.2)
    with pytest.raises(ErrorRendimiento):
        comprobar_regresion_p95(12.01, 10.0)
    # La media y la tasa no tienen umbral propio: solo decide p95.
    with pytest.raises(ErrorRendimiento):
        comprobar_regresion_p95(20.0, 10.0)
