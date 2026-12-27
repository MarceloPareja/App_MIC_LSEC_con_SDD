"""Pruebas de manifests 1.0, bloqueo exclusivo y reemplazo transaccional."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vision_pipeline.etapas.bloqueo import BloqueoSalida, ErrorSalidaEnUso
from vision_pipeline.etapas.comun import ErrorEtapa
from vision_pipeline.etapas.manifests import (
    ErrorManifest,
    ErrorSalidaNoAutorizada,
    crear_entrada_salida,
    crear_manifest,
    escribir_manifest_atomico,
    leer_manifest,
    marcar_completado,
    marcar_fallido,
    reemplazar_salida,
    validar_manifest,
)

RAIZ = Path(__file__).resolve().parents[2]
ESQUEMA = RAIZ / "specs" / "008-pipeline-cuatro-etapas" / "contracts" / "manifest.schema.json"


def _rendimiento() -> dict:
    return {
        "unidad": "muestra",
        "latencia_ms_media": 12.5,
        "latencia_ms_p95": 20.0,
        "tasa_unidad_s": 80.0,
        "condiciones": {
            "equipo": "portatil",
            "sistema_operativo": "Windows 11",
            "descripcion_carga": "fixture sintético",
        },
    }


def _manifest_completado(base: Path) -> dict:
    salida = base / "dataset_out"
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "summary.json").write_text('{"ok": true}', encoding="utf-8")
    manifest = crear_manifest(
        "preprocesamiento",
        {"estrategia": "uniform"},
        entradas=[],
        dependencias={"python": "3.11.9"},
    )
    salida_entry = crear_entrada_salida(salida, "dataset", base_dir=base)
    return marcar_completado(manifest, salidas=[salida_entry], rendimiento=_rendimiento())


def test_manifest_valido_cumple_esquema_json(tmp_path: Path) -> None:
    manifest = _manifest_completado(tmp_path)
    validar_manifest(manifest)
    jsonschema = pytest.importorskip("jsonschema")
    esquema = json.loads(ESQUEMA.read_text(encoding="utf-8"))
    jsonschema.validate(manifest, esquema)


@pytest.mark.parametrize("campo", ["path", "kind", "sha256"])
def test_entradas_salidas_exigen_path_kind_sha256(tmp_path: Path, campo: str) -> None:
    manifest = _manifest_completado(tmp_path)
    del manifest["outputs"][0][campo]
    with pytest.raises(ErrorManifest):
        validar_manifest(manifest)


def test_invariantes_por_estado_e_incompleto(tmp_path: Path) -> None:
    base = _manifest_completado(tmp_path)

    en_progreso = crear_manifest("preprocesamiento", {}, dependencias={})
    validar_manifest(en_progreso)
    en_progreso["finished_at"] = "2026-12-27T10:00:00Z"
    with pytest.raises(ErrorManifest, match="en_progreso"):
        validar_manifest(en_progreso)

    completado = dict(base)
    completado["error"] = {"code": "x", "message": "y"}
    with pytest.raises(ErrorManifest, match="completado"):
        validar_manifest(completado)

    for estado in ("fallido", "incompleto"):
        fallido = crear_manifest("preprocesamiento", {}, dependencias={})
        marcar_fallido(fallido, codigo="fallo", mensaje="detalle", estado=estado)
        validar_manifest(fallido)
        sin_error = dict(fallido)
        sin_error["error"] = None
        with pytest.raises(ErrorManifest):
            validar_manifest(sin_error)
        sin_fecha = dict(fallido)
        sin_fecha["finished_at"] = None
        with pytest.raises(ErrorManifest):
            validar_manifest(sin_fecha)


def test_completado_preprocesamiento_e_inferencia_requieren_rendimiento(
    tmp_path: Path,
) -> None:
    for etapa in ("preprocesamiento", "inferencia"):
        manifest = crear_manifest(etapa, {}, dependencias={})
        manifest["status"] = "completado"
        manifest["finished_at"] = "2026-12-27T10:00:00Z"
        manifest["error"] = None
        with pytest.raises(ErrorManifest, match="rendimiento"):
            validar_manifest(manifest)
    for etapa in ("aumentacion", "entrenamiento"):
        manifest = crear_manifest(etapa, {}, dependencias={})
        manifest["status"] = "completado"
        manifest["finished_at"] = "2026-12-27T10:00:00Z"
        manifest["error"] = None
        validar_manifest(manifest)


def test_rendimiento_mal_formado_es_rechazado(tmp_path: Path) -> None:
    manifest = _manifest_completado(tmp_path)
    manifest["rendimiento"]["tasa_unidad_s"] = 0
    with pytest.raises(ErrorManifest):
        validar_manifest(manifest)
    manifest["rendimiento"]["unidad"] = "hora"
    with pytest.raises(ErrorManifest):
        validar_manifest(manifest)


def test_escritura_atomica_conserva_manifiesto_previo_si_falla(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ruta = tmp_path / "manifest.json"
    original = _manifest_completado(tmp_path)
    escribir_manifest_atomico(ruta, original)
    contenido_previo = ruta.read_text(encoding="utf-8")

    nuevo = dict(original)
    nuevo["run_id"] = "nuevo-run"

    def fallar(*args, **kwargs):
        raise OSError("fallo simulado de sustitución")

    monkeypatch.setattr("vision_pipeline.etapas.manifests.os.replace", fallar)
    with pytest.raises(OSError):
        escribir_manifest_atomico(ruta, nuevo)
    assert ruta.read_text(encoding="utf-8") == contenido_previo
    assert not list(tmp_path.glob(".manifest.json.tmp-*"))
    assert leer_manifest(ruta)["run_id"] == original["run_id"]


def test_interrupcion_marca_incompleto_y_no_completado() -> None:
    manifest = crear_manifest("aumentacion", {}, dependencias={})
    marcar_fallido(
        manifest, codigo="interrupcion", mensaje="proceso interrumpido", estado="incompleto"
    )
    assert manifest["status"] == "incompleto"
    assert manifest["error"]["code"] == "interrupcion"
    assert manifest["finished_at"] is not None


def test_reemplazo_transaccional_y_rutas_no_autorizadas(tmp_path: Path) -> None:
    salida = tmp_path / "dataset_out"
    salida.mkdir()
    (salida / "anterior.txt").write_text("pasada anterior", encoding="utf-8")
    temporal = tmp_path / ".dataset_out.tmp-nueva"
    temporal.mkdir()
    (temporal / "nueva.txt").write_text("pasada nueva", encoding="utf-8")

    with pytest.raises(ErrorSalidaNoAutorizada):
        reemplazar_salida(temporal, salida, salidas_permitidas=[tmp_path / "otra"])
    assert (salida / "anterior.txt").is_file()

    reemplazar_salida(temporal, salida, salidas_permitidas=[salida])
    assert (salida / "nueva.txt").is_file()
    assert not (salida / "anterior.txt").exists()
    assert not temporal.exists()


def test_fallo_durante_reemplazo_restaura_salida_anterior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    salida = tmp_path / "dataset_out"
    salida.mkdir()
    (salida / "anterior.txt").write_text("pasada anterior", encoding="utf-8")
    temporal = tmp_path / ".dataset_out.tmp-nueva"
    temporal.mkdir()
    (temporal / "nueva.txt").write_text("pasada nueva", encoding="utf-8")

    original_rename = Path.rename

    def rename_con_fallo(self: Path, destino: Path):
        if self.resolve() == temporal.resolve():
            raise KeyboardInterrupt("interrupción simulada")
        return original_rename(self, destino)

    monkeypatch.setattr(Path, "rename", rename_con_fallo)
    with pytest.raises(KeyboardInterrupt):
        reemplazar_salida(temporal, salida, salidas_permitidas=[salida])
    assert (salida / "anterior.txt").read_text(encoding="utf-8") == "pasada anterior"
    assert not (salida / "nueva.txt").exists()
    assert temporal.is_dir()


def test_bloqueo_exclusivo_rechaza_segunda_ejecucion_sin_tocar_salida(
    tmp_path: Path,
) -> None:
    salida = tmp_path / "dataset_out"
    salida.mkdir()
    (salida / "previo.txt").write_text("intacto", encoding="utf-8")

    primero = BloqueoSalida(salida, etapa="preprocesamiento", run_id="run-1")
    primero.adquirir()
    try:
        lock = tmp_path / "dataset_out.lock"
        assert lock.is_file()
        with pytest.raises(ErrorSalidaEnUso) as excinfo:
            BloqueoSalida(salida, etapa="preprocesamiento", run_id="run-2").adquirir()
        assert excinfo.value.codigo == "salida_en_uso"
        assert "salida_en_uso" in str(excinfo.value)
        assert (salida / "previo.txt").read_text(encoding="utf-8") == "intacto"
    finally:
        primero.liberar()
    assert not (tmp_path / "dataset_out.lock").exists()

    # Un lock huérfano requiere liberación manual documentada.
    (tmp_path / "dataset_out.lock").write_text("{}", encoding="utf-8")
    with pytest.raises(ErrorEtapa):
        BloqueoSalida(salida).adquirir()
    (tmp_path / "dataset_out.lock").unlink()
    with BloqueoSalida(salida) as bloqueo:
        assert bloqueo.ruta.is_file()
    assert not (tmp_path / "dataset_out.lock").exists()
