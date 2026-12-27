"""Pruebas de la etapa de entrenamiento y exportación (US3)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vision_pipeline.etapas.bloqueo import BloqueoSalida, ErrorSalidaEnUso
from vision_pipeline.etapas.comun import ErrorEtapa
from vision_pipeline.etapas.configuracion import validar_configuracion_etapas
from vision_pipeline.etapas.entrenamiento import ejecutar_entrenamiento
from vision_pipeline.etapas.manifests import (
    crear_manifest,
    escribir_manifest_atomico,
    marcar_completado,
)

RAIZ = Path(__file__).resolve().parents[1]


def _sha_texto(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def _datos_config(base: Path, *, perfil: str = "cpu", graficos: bool = True) -> dict[str, Any]:
    datos = json.loads((RAIZ / "config" / "etapas.json").read_text(encoding="utf-8"))
    datos["rutas"] = {
        "base": ".",
        "preprocesamiento": {"entrada": "dataset", "salida": "dataset_out"},
        "aumentacion": {"entrada": "dataset_out", "salida": "dataset_augmented"},
        "entrenamiento": {
            "entrada": "dataset_augmented",
            "salida": "out/entrenamiento",
        },
        "inferencia": {"entrada": "out/entrenamiento", "salida": "out/inferencia"},
    }
    datos["entrenamiento"] = {
        "perfil": perfil,
        "config_clasificacion": "clasificacion.json",
        "epocas": 2,
        "lote": 2,
        "tasa_aprendizaje": 0.005,
        "modo": "puntos",
        "version_modelo": "glosas-prueba",
        "semilla": 7,
        "graficos": graficos,
    }
    return datos


def _crear_dataset_augmented(
    base: Path,
    *,
    clases: tuple[str, ...] = ("A", "B"),
    validacion_clases: tuple[str, ...] | None = None,
) -> Path:
    from clasificacion_helpers import (
        crear_secuencia,
        escribir_keypoints,
        escribir_metadata,
    )

    salida = base / "dataset_augmented"
    salida.mkdir(parents=True, exist_ok=True)
    plan = {
        "entrenamiento": [
            ("orig", ("original", "espejado_horizontal")),
        ],
        "validacion": [("orig", ("original",))],
        "prueba": [("orig", ("original",))],
    }
    for split, entradas in plan.items():
        for etiqueta in clases:
            if split == "validacion" and validacion_clases is not None:
                if etiqueta not in validacion_clases:
                    continue
            class_slug = etiqueta.lower()
            for sufijo, variantes in entradas:
                sample_id = f"{class_slug}_{split}_{sufijo}"
                for variante in variantes:
                    dir_var = (
                        salida
                        / split
                        / "lexical_level"
                        / class_slug
                        / sample_id
                        / variante
                    )
                    secuencia = crear_secuencia(10, nombre=sample_id)
                    escribir_keypoints(
                        dir_var / "keypoints.json",
                        secuencia,
                        sample_id=sample_id,
                        subset="lexical_level",
                        class_label=etiqueta,
                        variant=variante,
                    )
                    escribir_metadata(
                        dir_var / "metadata.json",
                        sample_id=sample_id,
                        subset="lexical_level",
                        class_label=etiqueta,
                        variant=variante,
                        video_path=f"videos/{sample_id}.mp4",
                        video_sha256=_sha_texto(sample_id),
                    )
    (salida / "particiones.json").write_text(
        json.dumps(
            {
                "esquema": "clasificacion.particiones/1.1",
                "particiones": {c: {} for c in clases},
                "grupos": {},
            }
        ),
        encoding="utf-8",
    )
    manifest = crear_manifest(
        "aumentacion",
        {"aumentacion": {"tecnicas": ["espejado_horizontal"]}},
    )
    marcar_completado(manifest, salidas=[])
    escribir_manifest_atomico(salida / "manifest.json", manifest)
    return salida


def _entorno_cpu() -> dict[str, Any]:
    return {
        "plataforma": "win32",
        "distribuciones": {
            "tensorflow": "2.22.0",
            "keras": "3.11.0",
            "numpy": "2.1.3",
        },
        "gpu_disponible": False,
    }


@pytest.fixture
def escenario(tmp_path: Path):
    base = tmp_path / "trabajo"
    base.mkdir()
    shutil.copy2(RAIZ / "config" / "clasificacion.json", base / "clasificacion.json")
    _crear_dataset_augmented(base)
    config = validar_configuracion_etapas(_datos_config(base))
    from clasificacion_helpers import crear_paquete_sintetico, actualizar_metadata

    llamadas: dict[str, Any] = {"entrenador": [], "exportador": [], "evaluador": []}

    def entrenador_falso(datos, vocabulario, config_clasificacion, **kwargs):
        llamadas["entrenador"].append(
            {
                "datos": datos,
                "vocabulario": list(vocabulario),
                "config": config_clasificacion,
                "kwargs": kwargs,
            }
        )
        return SimpleNamespace(
            modelo=SimpleNamespace(nombre="modelo-falso"),
            historial={"loss": [0.6, 0.3], "accuracy": [0.5, 0.9]},
            umbrales={
                "umbral_confianza": 0.6,
                "cobertura_minima": 0.5,
                "cobertura_minima_grupos": {},
                "congelado": True,
            },
            multiplicadores=[],
        )

    def exportador_falso(modelo, vocabulario, salida, **kwargs):
        llamadas["exportador"].append({"kwargs": kwargs})
        destino = Path(salida)
        crear_paquete_sintetico(
            destino,
            vocabulario=list(vocabulario),
            version_modelo=kwargs.get("version_modelo", "glosas-1"),
            bytes_modelo=b"modelo-tflite-sintetico-entrenamiento",
        )
        actualizar_metadata(
            destino,
            reemplazar={
                "flujo_entrenamiento": kwargs.get("flujo_entrenamiento"),
            },
        )
        return json.loads((destino / "metadata.json").read_text(encoding="utf-8"))

    def evaluador_falso(ruta_paquete, casos, **kwargs):
        llamadas["evaluador"].append({"casos": len(casos), "kwargs": kwargs})
        return {
            "metricas": {
                "accuracy": 0.5,
                "macro_f1": 0.5,
                "indeterminados": 0,
                "por_clase": {
                    "A": {"precision": 0.5, "recall": 0.5, "f1": 0.5},
                    "B": {"precision": 0.5, "recall": 0.5, "f1": 0.5},
                },
                "matriz_confusion": {
                    "filas": ["A", "B", "indeterminado"],
                    "columnas": ["A", "B", "indeterminado"],
                    "matriz": [[1, 0, 0], [0, 1, 0], [0, 0, 0]],
                },
            },
            "resultados_trazables": [],
            "vocabulario": ["A", "B"],
            "bloqueos": [],
            "limitaciones": [],
            "particiones": {},
        }

    return base, config, llamadas, entrenador_falso, exportador_falso, evaluador_falso


def _leer_json(ruta: Path) -> dict[str, Any]:
    return json.loads(ruta.read_text(encoding="utf-8"))


def test_entrenamiento_completo_artefactos_informe_y_manifest(escenario) -> None:
    base, config, llamadas, entrenador, exportador, evaluador = escenario
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")

    manifest = ejecutar_entrenamiento(
        config,
        base_dir=base,
        entrenador=entrenador,
        exportador=exportador,
        evaluador=evaluador,
        entorno=_entorno_cpu(),
    )

    salida = base / "out" / "entrenamiento"
    leido = _leer_json(salida / "manifest.json")
    assert leido["status"] == "completado"
    assert leido["stage"] == "entrenamiento"
    assert leido["error"] is None and leido["finished_at"]
    assert "rendimiento" not in leido
    assert manifest["run_id"] == leido["run_id"]
    assert not (salida.parent / "entrenamiento.fallido.json").exists()
    assert not (salida.parent / "entrenamiento.lock").exists()

    config_ent = leido["configuration"]["entrenamiento"]
    assert config_ent["perfil"] == "cpu"
    assert config_ent["perfil_efectivo"] == "cpu"
    assert config_ent["epocas"] == 2
    assert config_ent["lote"] == 2
    assert config_ent["tasa_aprendizaje"] == pytest.approx(0.005)
    assert config_ent["clases_sin_validacion"] == []

    deps = leido["dependencies"]
    assert deps["tensorflow"] == "2.22.0"
    assert deps["keras"] == "3.11.0"
    assert deps["numpy"] == "2.1.3"
    assert deps["python"]

    # Parámetros efectivos llegaron al entrenador.
    assert len(llamadas["entrenador"]) == 1
    assert llamadas["entrenador"][0]["vocabulario"] == ["A", "B"]
    cfg_red = llamadas["entrenador"][0]["config"]["entrenamiento"]
    assert cfg_red["epocas"] == 2
    assert cfg_red["lote"] == 2
    assert cfg_red["tasa_aprendizaje"] == pytest.approx(0.005)
    datos = llamadas["entrenador"][0]["datos"]
    assert len(datos["entrenamiento"]["y"]) == 4  # 2 clases x (original + aumentada)
    assert len(datos["validacion"]["y"]) == 2
    assert llamadas["evaluador"][0]["casos"] == 2

    # Artefactos de modelo, paquete, informe y configuración efectiva.
    assert (salida / "modelo").is_dir()
    assert (salida / "paquete" / "modelo.tflite").is_file()
    metadata = _leer_json(salida / "paquete" / "metadata.json")
    assert metadata["vocabulario"] == ["A", "B"]
    bloque = metadata["flujo_entrenamiento"]
    assert bloque["perfil_entrenamiento"]["perfil"] == "cpu"
    assert bloque["perfil_entrenamiento"]["perfil_efectivo"] == "cpu"
    versiones = bloque["perfil_entrenamiento"]["dependencias"]
    assert versiones["tensorflow"] == "2.22.0"
    assert versiones["keras"] == "3.11.0"
    assert versiones["numpy"] == "2.1.3"
    assert bloque["entrenamiento"]["epocas"] == 2
    assert bloque["entrenamiento"]["tasa_aprendizaje"] == pytest.approx(0.005)

    informes = salida / "informes"
    assert informes.is_dir()
    informes_md = list(informes.glob("*/informe.md"))
    assert len(informes_md) == 1
    assert "Informe de ejecución" in informes_md[0].read_text(encoding="utf-8")
    graficos = list(informes.glob("*/graficos/*.png"))
    assert graficos, "se esperaban gráficos PNG del informe"
    assert (salida / "configuracion_efectiva.json").is_file()

    rutas_salida = {item["path"] for item in leido["outputs"]}
    assert "out/entrenamiento" in rutas_salida
    assert "out/entrenamiento/paquete" in rutas_salida
    assert "out/entrenamiento/modelo" in rutas_salida
    assert "out/entrenamiento/configuracion_efectiva.json" in rutas_salida
    assert {item["path"] for item in leido["inputs"]} >= {
        "dataset_augmented",
        "dataset_augmented/manifest.json",
        "clasificacion.json",
    }


def test_exportacion_fallida_no_publica_paquete_parcial_y_preserva_salida(
    escenario,
) -> None:
    base, config, _llamadas, entrenador, _exportador, evaluador = escenario
    salida = base / "out" / "entrenamiento"
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "pasada_anterior.txt").write_text("intacta", encoding="utf-8")
    previo_manifest = _leer_json(base / "dataset_augmented" / "manifest.json")

    def exportador_roto(modelo, vocabulario, ruta, **_kwargs):
        destino = Path(ruta)
        destino.mkdir(parents=True, exist_ok=True)
        (destino / "modelo.tflite").write_bytes(b"parcial")
        raise RuntimeError("abort nativo del conversor TFLite")

    with pytest.raises(ErrorEtapa) as excinfo:
        ejecutar_entrenamiento(
            config,
            base_dir=base,
            entrenador=entrenador,
            exportador=exportador_roto,
            evaluador=evaluador,
            entorno=_entorno_cpu(),
        )

    assert excinfo.value.codigo == "exportacion_fallida"
    assert (salida / "pasada_anterior.txt").read_text(encoding="utf-8") == "intacta"
    assert not (salida / "paquete").exists()
    fallido = _leer_json(salida.parent / "entrenamiento.fallido.json")
    assert fallido["status"] == "fallido"
    assert fallido["error"]["code"] == "exportacion_fallida"
    assert fallido["outputs"] == []
    assert not list(salida.parent.glob(".entrenamiento.tmp-*"))
    assert not (salida.parent / "entrenamiento.lock").exists()
    assert _leer_json(base / "dataset_augmented" / "manifest.json") == previo_manifest


def test_concurrencia_sobre_salida_entrenamiento_rechaza_sin_tocar_salida(
    escenario,
) -> None:
    base, config, llamadas, entrenador, exportador, evaluador = escenario
    salida = base / "out" / "entrenamiento"
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "pasada_anterior.txt").write_text("intacta", encoding="utf-8")
    bloqueo = BloqueoSalida(salida, etapa="entrenamiento", run_id="otra")
    bloqueo.adquirir()
    try:
        with pytest.raises(ErrorSalidaEnUso) as excinfo:
            ejecutar_entrenamiento(
                config,
                base_dir=base,
                entrenador=entrenador,
                exportador=exportador,
                evaluador=evaluador,
                entorno=_entorno_cpu(),
            )
        assert excinfo.value.codigo == "salida_en_uso"
        assert llamadas["entrenador"] == []
        assert (salida / "pasada_anterior.txt").is_file()
        assert not (salida.parent / "entrenamiento.fallido.json").exists()
        assert not list(salida.parent.glob(".entrenamiento.tmp-*"))
    finally:
        bloqueo.liberar()


def test_manifest_aumentacion_incompleto_se_rechaza(escenario) -> None:
    base, config, _llamadas, entrenador, exportador, evaluador = escenario
    ruta = base / "dataset_augmented" / "manifest.json"
    previo = _leer_json(ruta)
    previo["status"] = "incompleto"
    previo["error"] = {"code": "interrupcion", "message": "corte"}
    previo["finished_at"] = previo["finished_at"] or "2026-12-27T10:00:00Z"
    escribir_manifest_atomico(ruta, previo)

    with pytest.raises(ErrorEtapa) as excinfo:
        ejecutar_entrenamiento(
            config,
            base_dir=base,
            entrenador=entrenador,
            exportador=exportador,
            evaluador=evaluador,
            entorno=_entorno_cpu(),
        )
    assert excinfo.value.codigo == "estado_no_completado"
    assert (base / "out" / "entrenamiento.fallido.json").is_file()


def test_clases_insuficientes_falla_explicitamente(tmp_path: Path) -> None:
    base = tmp_path / "trabajo"
    base.mkdir()
    shutil.copy2(RAIZ / "config" / "clasificacion.json", base / "clasificacion.json")
    _crear_dataset_augmented(base, clases=("A",))
    config = validar_configuracion_etapas(_datos_config(base))
    with pytest.raises(ErrorEtapa) as excinfo:
        ejecutar_entrenamiento(config, base_dir=base, entorno=_entorno_cpu())
    assert excinfo.value.codigo == "clases_insuficientes"
    assert (base / "out" / "entrenamiento.fallido.json").is_file()


def test_split_sin_ejemplos_de_una_clase_se_registra(tmp_path: Path) -> None:
    base = tmp_path / "trabajo"
    base.mkdir()
    shutil.copy2(RAIZ / "config" / "clasificacion.json", base / "clasificacion.json")
    _crear_dataset_augmented(base, clases=("A", "B"), validacion_clases=("A",))
    config = validar_configuracion_etapas(_datos_config(base, graficos=False))
    from clasificacion_helpers import actualizar_metadata, crear_paquete_sintetico

    def entrenador_falso(datos, vocabulario, config_clasificacion, **kwargs):
        assert len(datos["entrenamiento"]["y"]) == 4
        assert len(datos["validacion"]["y"]) == 1
        return SimpleNamespace(
            modelo=SimpleNamespace(),
            historial={"loss": [0.5]},
            umbrales={"umbral_confianza": 0.6, "cobertura_minima": 0.5},
            multiplicadores=[],
        )

    def exportador_falso(modelo, vocabulario, salida, **kwargs):
        crear_paquete_sintetico(Path(salida), vocabulario=list(vocabulario))
        actualizar_metadata(
            Path(salida),
            reemplazar={"flujo_entrenamiento": kwargs.get("flujo_entrenamiento")},
        )
        return _leer_json(Path(salida) / "metadata.json")

    def evaluador_falso(ruta, casos, **kwargs):
        return {
            "metricas": {"accuracy": 0.5},
            "resultados_trazables": [],
            "vocabulario": ["A", "B"],
            "bloqueos": [],
        }

    manifest = ejecutar_entrenamiento(
        config,
        base_dir=base,
        entrenador=entrenador_falso,
        exportador=exportador_falso,
        evaluador=evaluador_falso,
        entorno=_entorno_cpu(),
    )
    assert manifest["status"] == "completado"
    assert manifest["configuration"]["entrenamiento"]["clases_sin_validacion"] == ["B"]


def test_memoria_insuficiente_reporta_error_accionable(escenario) -> None:
    base, config, _llamadas, _entrenador, exportador, evaluador = escenario

    def entrenador_sin_memoria(*_args, **_kwargs):
        raise MemoryError("no hay memoria")

    with pytest.raises(ErrorEtapa) as excinfo:
        ejecutar_entrenamiento(
            config,
            base_dir=base,
            entrenador=entrenador_sin_memoria,
            exportador=exportador,
            evaluador=evaluador,
            entorno=_entorno_cpu(),
        )
    assert excinfo.value.codigo == "memoria_insuficiente"
    assert "memoria" in str(excinfo.value).lower()


def test_falta_dependencia_entrenamiento(escenario) -> None:
    base, config, _llamadas, entrenador, exportador, evaluador = escenario
    entorno = _entorno_cpu()
    entorno["distribuciones"] = {"keras": "3.11.0", "numpy": "2.1.3"}
    with pytest.raises(ErrorEtapa) as excinfo:
        ejecutar_entrenamiento(
            config,
            base_dir=base,
            entrenador=entrenador,
            exportador=exportador,
            evaluador=evaluador,
            entorno=entorno,
        )
    assert excinfo.value.codigo == "dependencia_ausente"
    assert (base / "out" / "entrenamiento.fallido.json").is_file()


def test_perfil_gpu_en_windows_falla_sin_fallback(tmp_path: Path) -> None:
    base = tmp_path / "trabajo"
    base.mkdir()
    shutil.copy2(RAIZ / "config" / "clasificacion.json", base / "clasificacion.json")
    _crear_dataset_augmented(base)
    config = validar_configuracion_etapas(_datos_config(base, perfil="gpu"))
    entorno = {
        "plataforma": "win32",
        "distribuciones": {
            "tensorflow-cuda13": "2.22.1",
            "keras": "3.11.0",
            "numpy": "2.1.3",
        },
        "gpu_disponible": True,
    }
    with pytest.raises(ErrorEtapa) as excinfo:
        ejecutar_entrenamiento(config, base_dir=base, entorno=entorno)
    assert excinfo.value.codigo == "perfil_incompatible"
    fallido = _leer_json(base / "out" / "entrenamiento.fallido.json")
    assert fallido["status"] == "fallido"
    assert fallido["error"]["code"] == "perfil_incompatible"


def test_carga_y_preparacion_paralela_entrenamiento(tmp_path: Path) -> None:
    import numpy as np

    from vision_pipeline.etapas.entrenamiento import (
        _construir_conjuntos,
        _descubrir_variantes,
    )

    base = tmp_path / "trabajo"
    base.mkdir()
    shutil.copy2(RAIZ / "config" / "clasificacion.json", base / "clasificacion.json")
    entrada = _crear_dataset_augmented(base)
    datos_clasif = json.loads((base / "clasificacion.json").read_text(encoding="utf-8"))

    reg_seq = {
        s: _descubrir_variantes(entrada, s, datos_clasif=datos_clasif, workers=1)
        for s in ("entrenamiento", "validacion", "prueba")
    }
    reg_par = {
        s: _descubrir_variantes(entrada, s, datos_clasif=datos_clasif, workers=2)
        for s in ("entrenamiento", "validacion", "prueba")
    }
    assert len(reg_seq["entrenamiento"]) == len(reg_par["entrenamiento"])

    vocabulario = sorted({r["class_label"] for r in reg_seq["entrenamiento"]})
    conj_seq, casos_seq = _construir_conjuntos(
        reg_seq["entrenamiento"],
        reg_seq["validacion"],
        reg_seq["prueba"],
        vocabulario=vocabulario,
        datos_clasif=datos_clasif,
        modo="puntos",
        workers=1,
    )
    conj_par, casos_par = _construir_conjuntos(
        reg_par["entrenamiento"],
        reg_par["validacion"],
        reg_par["prueba"],
        vocabulario=vocabulario,
        datos_clasif=datos_clasif,
        modo="puntos",
        workers=2,
    )
    assert np.array_equal(conj_seq["entrenamiento"]["puntos"], conj_par["entrenamiento"]["puntos"])
    assert np.array_equal(conj_seq["entrenamiento"]["y"], conj_par["entrenamiento"]["y"])
    assert len(casos_seq) == len(casos_par)
