"""Pruebas de validación de manifest y contratos de la etapa anterior."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vision_pipeline.etapas.comun import ErrorEtapa
from vision_pipeline.etapas.manifests import (
    ErrorContrato,
    ErrorManifest,
    crear_entrada_salida,
    crear_manifest,
    escribir_manifest_atomico,
    marcar_completado,
    marcar_fallido,
    validar_manifest,
    validar_manifest_etapa_anterior,
    verificar_artefactos,
)


def _preparar(base: Path) -> tuple[Path, dict]:
    salida = base / "dataset_out"
    salida.mkdir()
    (salida / "summary.json").write_text('{"samples": 1}', encoding="utf-8")
    manifest = crear_manifest("preprocesamiento", {"estrategia": "uniform"}, dependencias={})
    entrada = crear_entrada_salida(salida, "dataset", base_dir=base)
    rendimiento = {
        "unidad": "muestra",
        "latencia_ms_media": 10.0,
        "latencia_ms_p95": 12.0,
        "tasa_unidad_s": 100.0,
        "condiciones": {
            "equipo": "equipo",
            "sistema_operativo": "Linux",
            "descripcion_carga": "carga",
        },
    }
    marcar_completado(manifest, salidas=[entrada], rendimiento=rendimiento)
    escribir_manifest_atomico(salida / "manifest.json", manifest)
    return salida, manifest


def test_manifest_previo_completado_con_hashes_validos_es_consumible(tmp_path: Path) -> None:
    salida, manifest = _preparar(tmp_path)
    leido = validar_manifest_etapa_anterior(
        salida, "preprocesamiento", base_dir=tmp_path
    )
    assert leido["run_id"] == manifest["run_id"]
    assert verificar_artefactos(leido, base_dir=tmp_path, ruta_manifest=salida / "manifest.json") == []


def test_estado_incompleto_o_fallido_no_es_consumible(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    salida = base / "dataset_out"
    salida.mkdir()
    for estado in ("incompleto", "fallido"):
        manifest = crear_manifest("preprocesamiento", {}, dependencias={})
        marcar_fallido(manifest, codigo="x", mensaje="y", estado=estado)
        escribir_manifest_atomico(salida / "manifest.json", manifest)
        with pytest.raises(ErrorContrato) as excinfo:
            validar_manifest_etapa_anterior(salida, "preprocesamiento", base_dir=base)
        assert excinfo.value.codigo == "estado_no_completado"
    manifest = crear_manifest("preprocesamiento", {}, dependencias={})
    escribir_manifest_atomico(salida / "manifest.json", manifest)
    with pytest.raises(ErrorContrato):
        validar_manifest_etapa_anterior(salida, "preprocesamiento", base_dir=base)


def test_version_incompatible_y_campos_obligatorios_se_rechazan(tmp_path: Path) -> None:
    _, manifest = _preparar(tmp_path)
    incompatible = dict(manifest)
    incompatible["schema_version"] = "2.0"
    with pytest.raises(ErrorManifest, match="Versión"):
        validar_manifest(incompatible)

    sin_salidas = dict(manifest)
    del sin_salidas["outputs"]
    with pytest.raises(ErrorManifest):
        validar_manifest(sin_salidas)

    for campo in ("path", "kind", "sha256"):
        roto = json.loads(json.dumps(manifest))
        del roto["outputs"][0][campo]
        with pytest.raises(ErrorManifest):
            validar_manifest(roto)


def test_estructura_de_entradas_salidas_y_rutas(tmp_path: Path) -> None:
    base = tmp_path
    salida = base / "dataset_out"
    salida.mkdir()
    (salida / "a.txt").write_text("a", encoding="utf-8")
    manifest = crear_manifest("aumentacion", {}, dependencias={})
    entrada = crear_entrada_salida(salida, "directorio", base_dir=base)
    manifest["inputs"] = [entrada]
    manifest["status"] = "completado"
    manifest["finished_at"] = "2026-12-27T10:00:00Z"
    manifest["error"] = None

    for ruta_invalida in (
        "../fuera.txt",
        "C:/absoluta.txt",
        "sub\\archivo.txt",
        "/absoluta.txt",
        "a//b.txt",
        "carpeta/",
        "./archivo.txt",
    ):
        roto = json.loads(json.dumps(manifest))
        roto["inputs"][0]["path"] = ruta_invalida
        with pytest.raises(ErrorManifest):
            validar_manifest(roto)

    for sha in ("ABC", "0" * 63, "G" * 64, "A" * 64):
        roto = json.loads(json.dumps(manifest))
        roto["inputs"][0]["sha256"] = sha
        with pytest.raises(ErrorManifest):
            validar_manifest(roto)

    roto = json.loads(json.dumps(manifest))
    roto["inputs"][0]["extra"] = "no permitido"
    with pytest.raises(ErrorManifest):
        validar_manifest(roto)


def test_hash_modificado_o_ausente_es_rechazado(tmp_path: Path) -> None:
    salida, manifest = _preparar(tmp_path)
    (salida / "summary.json").write_text('{"samples": 999}', encoding="utf-8")
    with pytest.raises(ErrorContrato) as excinfo:
        validar_manifest_etapa_anterior(salida, "preprocesamiento", base_dir=tmp_path)
    assert excinfo.value.codigo == "hash_incompatible"

    (salida / "summary.json").unlink()
    errores = verificar_artefactos(manifest, base_dir=tmp_path, ruta_manifest=salida / "manifest.json")
    assert errores and any("conteo incompatible" in error for error in errores)

    ausente = json.loads(json.dumps(manifest))
    ausente["inputs"] = [
        {"path": "dataset_out/falta.json", "kind": "archivo", "sha256": "0" * 64}
    ]
    errores = verificar_artefactos(ausente, base_dir=tmp_path, ruta_manifest=salida / "manifest.json")
    assert errores and "no existe" in errores[0]


def test_etapa_esperada_y_manifest_ausente(tmp_path: Path) -> None:
    salida, _ = _preparar(tmp_path)
    with pytest.raises(ErrorContrato) as excinfo:
        validar_manifest_etapa_anterior(salida, "aumentacion", base_dir=tmp_path)
    assert excinfo.value.codigo == "contrato_etapa"
    with pytest.raises(ErrorEtapa):
        validar_manifest_etapa_anterior(tmp_path / "inexistente", "preprocesamiento")
