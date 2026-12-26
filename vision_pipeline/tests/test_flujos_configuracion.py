"""Pruebas de las configuraciones versionadas de entrenamiento y procesamiento."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from vision_pipeline.flujos.comun import ErrorConfiguracion, validar_ruta_salida
from vision_pipeline.flujos.configuracion import (
    cargar_config_flujo_entrenamiento,
    cargar_config_flujo_procesamiento,
    validar_configuracion_entrenamiento,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def _payload_valido() -> dict[str, Any]:
    return {
        "version": "1.0",
        "dataset": {
            "config": "config/dataset.json",
            "raiz": "dataset",
            "salida": "out/dataset",
            "subconjuntos": ["lexical_level", "fruits_subset"],
        },
        "muestreo": {"estrategia": "uniform"},
        "aumentacion": {
            "tecnicas": ["espejado_horizontal", "rotacion_ligera"],
            "parametros": {"rotacion_ligera": {"angulo_max_grados": 14.0}},
        },
        "entrenamiento": {
            "config_clasificacion": "config/clasificacion.json",
            "epocas": 20,
            "lote": 8,
            "tasa_aprendizaje": 0.001,
            "modo": "puntos",
            "version_modelo": "glosas-1",
        },
        "particiones": {
            "minimo_videos": 2,
            "semilla": 42,
            "regla": "proporciones",
            "proporciones": {
                "entrenamiento": 0.7,
                "validacion": 0.15,
                "prueba": 0.15,
            },
            "variante_base": "uniform",
        },
        "salida": {
            "directorio": "out/entrenamiento",
            "paquete": "out/entrenamiento/paquete",
        },
        "informes": {"directorio": "ejecuciones-modelo", "graficos": False},
    }


def _preparar_base(
    tmp_path: Path,
    payload: dict[str, Any] | None = None,
    *,
    dataset_mod: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    (tmp_path / "dataset").mkdir(parents=True, exist_ok=True)
    dataset = json.loads((CONFIG_DIR / "dataset.json").read_text(encoding="utf-8"))
    if dataset_mod:
        dataset.update(dataset_mod)
    (tmp_path / "config" / "dataset.json").write_text(
        json.dumps(dataset, ensure_ascii=False), encoding="utf-8"
    )
    clasificacion = (CONFIG_DIR / "clasificacion.json").read_text(encoding="utf-8")
    (tmp_path / "config" / "clasificacion.json").write_text(
        clasificacion, encoding="utf-8"
    )
    datos = payload if payload is not None else _payload_valido()
    ruta = tmp_path / "config" / "flujo_entrenamiento.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
    return ruta, tmp_path


def test_configuracion_valida_se_carga_y_resuelve(tmp_path: Path):
    ruta, base = _preparar_base(tmp_path)
    config = cargar_config_flujo_entrenamiento(ruta, validar_dependencias=False)
    assert config.version == "1.0"
    assert config.muestreo.estrategia == "uniform"
    assert config.particiones.minimo_videos == 2
    assert config.aumentacion.copias_por_muestra() == 3
    resuelta = validar_configuracion_entrenamiento(
        config, ruta_config=ruta, base_dir=base
    )
    assert resuelta.rutas["dataset_salida"] == (base / "out" / "dataset").resolve()
    assert resuelta.clasificacion_config["particiones"]["regla"] == "proporciones"
    assert resuelta.clasificacion_config["particiones"]["variantes_entrenamiento"] == [
        "uniform"
    ]
    assert resuelta.rutas["informes_directorio"].name == "ejecuciones-modelo"


def test_configuracion_versionada_del_repositorio_es_valida():
    config = cargar_config_flujo_entrenamiento(
        CONFIG_DIR / "flujo_entrenamiento.json", validar_dependencias=False
    )
    assert config.dataset.subconjuntos == ["lexical_level", "fruits_subset"]
    assert config.particiones.regla == "proporciones"
    assert config.entrenamiento.epocas == 20
    proc = cargar_config_flujo_procesamiento(CONFIG_DIR / "flujo_procesamiento.json")
    assert proc.version == "1.0"
    assert proc.stream.ventana_s == 1.0
    assert proc.salida.formato == "json"


@pytest.mark.parametrize(
    "ruta_campo, valor",
    [
        (("entrenamiento", "epocas"), 0),
        (("entrenamiento", "epocas"), -1),
        (("entrenamiento", "epocas"), True),
        (("entrenamiento", "epocas"), 2.5),
        (("entrenamiento", "epocas"), "20"),
        (("entrenamiento", "lote"), 0),
        (("entrenamiento", "lote"), False),
        (("entrenamiento", "tasa_aprendizaje"), 0),
        (("entrenamiento", "tasa_aprendizaje"), -0.01),
        (("entrenamiento", "tasa_aprendizaje"), "0.1"),
        (("particiones", "minimo_videos"), 1),
        (("particiones", "minimo_videos"), 0),
        (("particiones", "minimo_videos"), True),
        (("particiones", "regla"), "otra"),
        (("particiones", "semilla"), True),
        (("muestreo", "estrategia"), "desconocida"),
        (("aumentacion", "tecnicas"), ["rotacion_perspectiva"]),
        (("aumentacion", "tecnicas"), ["rotacion_articulaciones"]),
        (("aumentacion", "tecnicas"), ["inventada"]),
        (("aumentacion", "tecnicas"), ["escala", "escala"]),
        (("version",), "2.0"),
    ],
)
def test_campos_invalidos_producen_error_accionable(
    tmp_path: Path, ruta_campo: tuple[str, ...], valor: Any
):
    payload = _payload_valido()
    destino = payload
    for clave in ruta_campo[:-1]:
        destino = destino[clave]
    destino[ruta_campo[-1]] = valor
    ruta, base = _preparar_base(tmp_path, payload)
    with pytest.raises(ErrorConfiguracion):
        config = cargar_config_flujo_entrenamiento(ruta, validar_dependencias=False)
        validar_configuracion_entrenamiento(config, ruta_config=ruta, base_dir=base)


@pytest.mark.parametrize(
    "proporciones",
    [
        {"entrenamiento": 0.8, "validacion": 0.1, "prueba": 0.2},
        {"entrenamiento": 0.0, "validacion": 0.5, "prueba": 0.5},
        {"entrenamiento": 0.85, "validacion": 0.15, "prueba": 0.0},
        {"entrenamiento": -0.1, "validacion": 0.6, "prueba": 0.5},
        {"entrenamiento": 0.7, "validacion": 0.15},
    ],
)
def test_proporciones_invalidas_se_rechazan(tmp_path: Path, proporciones: dict[str, Any]):
    payload = _payload_valido()
    payload["particiones"]["proporciones"] = proporciones
    ruta, _ = _preparar_base(tmp_path, payload)
    with pytest.raises(ErrorConfiguracion):
        cargar_config_flujo_entrenamiento(ruta, validar_dependencias=False)


def test_proporciones_con_tolerancia_y_nan_se_validan(tmp_path: Path):
    payload = _payload_valido()
    payload["particiones"]["proporciones"] = {
        "entrenamiento": 0.7,
        "validacion": 0.15,
        "prueba": 0.1500005,
    }
    ruta, _ = _preparar_base(tmp_path, payload)
    config = cargar_config_flujo_entrenamiento(ruta, validar_dependencias=False)
    assert config.particiones.proporciones is not None

    payload = _payload_valido()
    payload["particiones"]["proporciones"]["prueba"] = float("nan")
    ruta, _ = _preparar_base(tmp_path / "nan", payload)
    with pytest.raises(ErrorConfiguracion):
        cargar_config_flujo_entrenamiento(ruta, validar_dependencias=False)


@pytest.mark.parametrize(
    "tecnicas, parametros",
    [
        (["rotacion_ligera"], {"rotacion_ligera": {"angulo_max_grados": 15}}),
        (["rotacion_ligera"], {"rotacion_ligera": {"angulo_max_grados": 0}}),
        (["traslacion"], {"traslacion": {"max_px_x": 16}}),
        (["traslacion"], {"traslacion": {"max_px_y": 0}}),
        (["escala"], {"escala": {"factor_min": 0.8, "factor_max": 1.15}}),
        (["escala"], {"escala": {"factor_min": 0.85, "factor_max": 1.2}}),
        (["espejado_horizontal"], {"espejado_horizontal": {"angulo": 1}}),
        (["rotacion_ligera"], {"rotacion_ligera": {"otro": 1}}),
    ],
)
def test_parametros_de_aumentacion_fuera_de_limite_se_rechazan(
    tmp_path: Path, tecnicas: list[str], parametros: dict[str, Any]
):
    payload = _payload_valido()
    payload["aumentacion"] = {"tecnicas": tecnicas, "parametros": parametros}
    ruta, _ = _preparar_base(tmp_path, payload)
    with pytest.raises(ErrorConfiguracion):
        cargar_config_flujo_entrenamiento(ruta, validar_dependencias=False)


def test_estrategia_debe_estar_en_dataset_json(tmp_path: Path):
    payload = _payload_valido()
    payload["muestreo"]["estrategia"] = "motion"
    ruta, base = _preparar_base(
        tmp_path,
        payload,
        dataset_mod={"sampling": {"target_frames": 15, "strategies": ["uniform"]}},
    )
    config = cargar_config_flujo_entrenamiento(ruta, validar_dependencias=False)
    with pytest.raises(ErrorConfiguracion, match="no está permitida"):
        validar_configuracion_entrenamiento(config, ruta_config=ruta, base_dir=base)


def test_cadena_de_filtros_obligatoria(tmp_path: Path):
    payload = _payload_valido()
    ruta, base = _preparar_base(tmp_path, payload)
    dataset_path = tmp_path / "config" / "dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset["filters"] = [f for f in dataset["filters"] if f["name"] != "focus"]
    dataset_path.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
    config = cargar_config_flujo_entrenamiento(ruta, validar_dependencias=False)
    with pytest.raises(ErrorConfiguracion, match="cadena de filtros"):
        validar_configuracion_entrenamiento(config, ruta_config=ruta, base_dir=base)


def test_rutas_de_salida_fuera_de_raices_autorizadas_se_rechazan(tmp_path: Path):
    base = tmp_path / "base"
    base.mkdir()
    if Path(tmp_path).drive:
        fuera = Path(tmp_path.drive + "\\ruta_no_autorizada_007\\salida")
    else:
        fuera = Path("/ruta_no_autorizada_007/salida")
    with pytest.raises(ErrorConfiguracion, match="raíces autorizadas"):
        validar_ruta_salida(fuera, base_dir=base, descripcion="salida")
    # Dentro de la base sí se permite.
    assert validar_ruta_salida(base / "out", base_dir=base) == (base / "out").resolve()


def test_salida_dentro_de_dataset_original_se_rechaza(tmp_path: Path):
    base = tmp_path / "base"
    dataset = base / "dataset"
    dataset.mkdir(parents=True)
    with pytest.raises(ErrorConfiguracion, match="raíz de videos originales"):
        validar_ruta_salida(
            dataset / "out", base_dir=base, raiz_dataset=dataset, descripcion="salida"
        )


def test_salida_del_repositorio_no_ignorada_se_rechaza():
    with pytest.raises(ErrorConfiguracion, match="ignorada por Git"):
        validar_ruta_salida(
            "vision_pipeline/src/salida_prohibida",
            base_dir=Path(__file__).resolve().parents[1],
            descripcion="salida",
        )


def test_graficos_exigidos_sin_dependencias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    payload = _payload_valido()
    payload["informes"]["graficos"] = True
    ruta, _ = _preparar_base(tmp_path, payload)
    monkeypatch.setattr(
        "vision_pipeline.flujos.configuracion.dependencias_graficos_disponibles",
        lambda: False,
    )
    with pytest.raises(ErrorConfiguracion, match="scikit-learn y matplotlib"):
        cargar_config_flujo_entrenamiento(ruta, validar_dependencias=True)
    # Sin exigir dependencias se puede cargar para diagnosticar.
    config = cargar_config_flujo_entrenamiento(ruta, validar_dependencias=False)
    assert config.informes.graficos is True


def test_configuracion_de_procesamiento_valida_e_invalida(tmp_path: Path):
    ruta = tmp_path / "proc.json"
    ruta.write_text(
        json.dumps({"version": "1.0", "stream": {"ventana_s": 0.5}}),
        encoding="utf-8",
    )
    config = cargar_config_flujo_procesamiento(ruta)
    assert config.stream.ventana_s == 0.5
    assert config.salida.directorio == "../out/procesamiento"

    ruta.write_text(
        json.dumps({"version": "1.0", "stream": {"ventana_s": 0}}),
        encoding="utf-8",
    )
    with pytest.raises(ErrorConfiguracion):
        cargar_config_flujo_procesamiento(ruta)
    with pytest.raises(ErrorConfiguracion, match="No existe"):
        cargar_config_flujo_procesamiento(tmp_path / "no-existe.json")
