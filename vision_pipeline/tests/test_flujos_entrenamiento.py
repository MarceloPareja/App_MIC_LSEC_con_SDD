"""Pruebas del bloque de flujo en el paquete y de la orquestación de entrenamiento."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from clasificacion_helpers import (
    CONFIG,
    InterpreteFalso,
    crear_paquete_sintetico,
    crear_secuencia,
)
from vision_pipeline.clasificacion.exportacion import exportar_paquete
from vision_pipeline.clasificacion.inferencia import (
    ClasificadorLocal,
    validar_paquete,
)

MULTIPLICADORES = [
    {"id": f"manos_brazos_{i}", "seccion": "manos_brazos", "valor": 0.0}
    for i in range(7)
] + [
    {"id": f"cara_torso_{i}", "seccion": "cara_torso", "valor": 0.0}
    for i in range(3)
]


def _bloque(estrategia: str = "uniform") -> dict[str, Any]:
    return {
        "esquema": "flujos.entrenamiento/1.0",
        "version_esquema": "flujos.entrenamiento/1.0",
        "version_configuracion": "1.0",
        "semilla": 42,
        "muestreo": {"estrategia": estrategia, "target_frames": 15},
        "filtros": [{"nombre": "gaussian", "parametros": {"sigma": 10.0}}],
        "preprocesamiento": {"hash_preprocesamiento": "abc", "sampling": {}},
        "normalizacion": {"version_normalizacion": "1"},
        "aumentacion": {
            "tecnicas": ["espejado_horizontal"],
            "parametros": {},
            "orden": ["espejado_horizontal"],
            "copias_por_muestra": 1,
            "solo_entrenamiento": True,
        },
        "entrenamiento": {
            "epocas": 20,
            "lote": 8,
            "tasa_aprendizaje": 0.001,
            "modo": "puntos",
            "version_modelo": "glosas-1",
        },
        "particiones": {"regla": "proporciones", "semilla": 42},
        "vocabulario": ["A", "B"],
        "paquete": {"version_modelo": "glosas-1", "modo": "puntos"},
        "hash_configuracion": "hashcfg",
    }


def _exportar(
    destino: Path,
    *,
    bloque: dict[str, Any] | None = None,
    estrategia: str | None = None,
) -> dict[str, Any]:
    return exportar_paquete(
        object(),
        ["A", "B"],
        destino,
        modo="puntos",
        config=CONFIG,
        umbrales={},
        version_modelo="glosas-1",
        multiplicadores=MULTIPLICADORES,
        convertir=lambda _modelo: b"modelo-tflite-sintetico",
        flujo_entrenamiento=bloque,
        estrategia_muestreo=estrategia,
    )


def test_exportacion_incluye_bloque_flujo_y_participa_en_hash(tmp_path: Path):
    bloque = _bloque()
    metadata = _exportar(tmp_path / "paquete", bloque=bloque)
    assert metadata["flujo_entrenamiento"] == bloque
    assert metadata["estrategia_muestreo"] == "uniform"
    assert metadata["version_esquema_flujo"] == "flujos.entrenamiento/1.0"
    ruta = tmp_path / "paquete" / "metadata.json"
    guardado = json.loads(ruta.read_text(encoding="utf-8"))
    assert guardado["flujo_entrenamiento"] == bloque
    assert guardado["hash_paquete"] == metadata["hash_paquete"]
    validado = validar_paquete(tmp_path / "paquete")
    assert validado.metadatos["flujo_entrenamiento"] == bloque

    # Cambiar cualquier campo del bloque invalida el hash anterior.
    otro_bloque = _bloque("motion")
    metadata2 = _exportar(tmp_path / "paquete2", bloque=otro_bloque)
    assert metadata2["hash_paquete"] != metadata["hash_paquete"]

    # Exportar sin pasar estrategia la deriva del bloque.
    metadata3 = _exportar(tmp_path / "paquete3", bloque=_bloque("motion"))
    assert metadata3["estrategia_muestreo"] == "motion"


def test_paquete_1_0_sin_bloque_sigue_siendo_valido_para_comandos_heredados(
    tmp_path: Path,
):
    paquete = crear_paquete_sintetico(tmp_path / "legacy", vocabulario=["A", "B"])
    metadata = json.loads((paquete / "metadata.json").read_text(encoding="utf-8"))
    assert "flujo_entrenamiento" not in metadata
    assert "estrategia_muestreo" not in metadata
    validado = validar_paquete(paquete)
    assert validado.paquete.vocabulario == ["A", "B"]

    clasificador = ClasificadorLocal(
        paquete,
        config=CONFIG,
        fabrica_interprete=lambda _ruta: InterpreteFalso(vocabulario=["A", "B"]),
    )
    resultado = clasificador.clasificar(crear_secuencia(12, nombre="legacy"))
    assert resultado.estado == "reconocido"
    assert resultado.glosa == "A"

    # Exportar sin bloque no añade campos nuevos.
    metadata_legacy = _exportar(tmp_path / "legacy2")
    assert "flujo_entrenamiento" not in metadata_legacy
    assert "estrategia_muestreo" not in metadata_legacy
    assert "version_esquema_flujo" not in metadata_legacy


# ---------------------------------------------------------------------------
# Orquestación del flujo con dobles de MediaPipe/TensorFlow
# ---------------------------------------------------------------------------

import shutil
from types import SimpleNamespace

from clasificacion_helpers import (
    CONFIG_PATH,
    escribir_keypoints,
    escribir_metadata,
)
from vision_pipeline.flujos.comun import ErrorConfiguracion, ErrorFlujo
from vision_pipeline.flujos.configuracion import (
    cargar_config_flujo_entrenamiento,
    validar_configuracion_entrenamiento,
)
from vision_pipeline.flujos.flujo_entrenamiento import ejecutar_flujo_entrenamiento

DATASET_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "config" / "dataset.json"
)


def _preparar_escenario(
    tmp_path: Path,
    *,
    clases: tuple[str, ...] = ("A", "B"),
    videos_por_clase: int = 2,
    tecnicas: tuple[str, ...] = ("espejado_horizontal",),
    graficos: bool = False,
    version_modelo: str = "glosas-test",
    nombre_base: str = "trabajo",
) -> dict[str, Any]:
    """Crea configuraciones, dataset sintético e inventario listo para el flujo."""

    base = tmp_path / nombre_base
    base.mkdir(parents=True)
    cfg_dir = base / "config"
    cfg_dir.mkdir()
    shutil.copy(CONFIG_PATH, cfg_dir / "clasificacion.json")
    shutil.copy(DATASET_CONFIG_PATH, cfg_dir / "dataset.json")
    videos = base / "videos"
    videos.mkdir()
    dataset_out = base / "out" / "dataset"
    dataset_out.mkdir(parents=True)

    muestras: list[dict[str, Any]] = []
    for clase in clases:
        for indice in range(videos_por_clase):
            sample_id = f"{clase}-{indice:02d}"
            rel_kp = f"lexical_level/{clase}/{sample_id}/uniform/keypoints.json"
            ruta_kp = dataset_out / rel_kp
            secuencia = crear_secuencia(12, nombre=sample_id)
            escribir_keypoints(
                ruta_kp,
                secuencia,
                sample_id=sample_id,
                subset="lexical_level",
                class_label=clase,
                variant="uniform",
            )
            escribir_metadata(
                ruta_kp.parent / "metadata.json",
                sample_id=sample_id,
                subset="lexical_level",
                class_label=clase,
                variant="uniform",
            )
            muestras.append(
                {
                    "sample_id": sample_id,
                    "subset": "lexical_level",
                    "variante": "uniform",
                    "class_label": clase,
                    "label_raw": clase,
                    "label_clean": clase,
                    "label_source": "manifest",
                    "grupo_id": f"grupo_{clase}_{indice:02d}",
                    "video_sha256": f"hash-{clase}-{indice}",
                    "origen_id": f"origen-{clase}-{indice}",
                    "estado": "elegible",
                    "motivos": [],
                    "keypoints_path": rel_kp,
                    "metadata_path": (
                        f"lexical_level/{clase}/{sample_id}/uniform/metadata.json"
                    ),
                    "raiz_salidas": str(dataset_out),
                }
            )
    inventario = {
        "esquema": "clasificacion.inventario/1.0",
        "muestras": muestras,
        "grupos": {},
        "clases": {},
        "exclusiones": [],
        "resumen": {"total_filas": len(muestras), "elegibles": len(muestras)},
    }
    config_payload: dict[str, Any] = {
        "version": "1.0",
        "dataset": {
            "config": str(cfg_dir / "dataset.json"),
            "raiz": str(videos),
            "salida": str(base / "out" / "entrenamiento" / "dataset"),
            "subconjuntos": ["lexical_level"],
        },
        "muestreo": {"estrategia": "uniform"},
        "aumentacion": {"tecnicas": list(tecnicas)},
        "entrenamiento": {
            "config_clasificacion": str(cfg_dir / "clasificacion.json"),
            "epocas": 2,
            "lote": 2,
            "tasa_aprendizaje": 0.001,
            "modo": "puntos",
            "version_modelo": version_modelo,
        },
        "particiones": {
            "minimo_videos": 2,
            "semilla": 42,
            "regla": "heredada",
            "variante_base": "uniform",
        },
        "salida": {
            "directorio": str(base / "out" / "entrenamiento"),
            "paquete": str(base / "out" / "entrenamiento" / "paquete"),
        },
        "informes": {"directorio": str(base / "ejecuciones"), "graficos": graficos},
    }
    ruta_config = cfg_dir / "flujo_entrenamiento.json"
    ruta_config.write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "base": base,
        "config": ruta_config,
        "config_payload": config_payload,
        "inventario": inventario,
        "muestras": muestras,
        "dataset_out": dataset_out,
    }


def _constructor_dataset(
    escenario: dict[str, Any],
    *,
    fallos_transitorios: int = 0,
    entradas_extra: list[Any] | None = None,
) -> tuple[Any, list[int]]:
    llamadas = [0]

    class ConstructorFalso:
        def __init__(self, _config: Any) -> None:
            self.builds = 0

        def build(self, **_kwargs: Any) -> Any:
            llamadas[0] += 1
            self.builds += 1
            if self.builds <= fallos_transitorios:
                raise RuntimeError("fallo transitorio de detección MediaPipe")
            entradas = [
                SimpleNamespace(
                    sample_id=m["sample_id"],
                    subset=m["subset"],
                    variant=m["variante"],
                    status="ok",
                    keypoints_path=m["keypoints_path"],
                    error=None,
                )
                for m in escenario["muestras"]
            ]
            entradas.extend(entradas_extra or [])
            return SimpleNamespace(entries=entradas)

    return ConstructorFalso, llamadas


def _dobles_entrenamiento(
    escenario: dict[str, Any],
    *,
    exactitud: float = 0.5,
    bloqueos: list[str] | None = None,
    auditor_inventario: dict[str, Any] | None = None,
) -> dict[str, Any]:
    registro: dict[str, Any] = {
        "auditor_llamadas": [],
        "entrenador_llamadas": [],
        "exportador_llamadas": [],
        "evaluador_llamadas": [],
    }
    inventario = auditor_inventario or escenario["inventario"]

    def auditor(*args: Any, **kwargs: Any) -> dict[str, Any]:
        registro["auditor_llamadas"].append((args, kwargs))
        return inventario

    def entrenador(datos: Any, vocabulario: Any, config: Any, **kwargs: Any) -> Any:
        registro["entrenador_llamadas"].append((datos, vocabulario, config, kwargs))
        return SimpleNamespace(
            historial={"loss": [0.9, 0.8], "accuracy": [0.4, 0.6]},
            modelo=object(),
            umbrales={"umbral_confianza": 0.6},
            multiplicadores=MULTIPLICADORES,
        )

    def exportador(
        modelo: Any, vocabulario: Any, ruta: Path, **kwargs: Any
    ) -> dict[str, Any]:
        registro["exportador_llamadas"].append((modelo, vocabulario, ruta, kwargs))
        ruta = Path(ruta)
        ruta.mkdir(parents=True, exist_ok=True)
        metadata = {
            "hash_paquete": "hashpaquete1234567890",
            "sha256_modelo": "sha256modelo",
            "flujo_entrenamiento": kwargs.get("flujo_entrenamiento"),
            "estrategia_muestreo": kwargs.get("estrategia_muestreo"),
            "vocabulario": list(vocabulario),
        }
        (ruta / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return metadata

    def evaluador(ruta_paquete: Any, casos: Any, **kwargs: Any) -> dict[str, Any]:
        registro["evaluador_llamadas"].append((ruta_paquete, casos, kwargs))
        return {
            "hash_paquete": "hashpaquete1234567890",
            "metricas": {
                "accuracy": exactitud,
                "macro": {"f1": 0.4, "precision": 0.4, "recall": 0.4},
                "indeterminados": 0,
                "objetivo_sc002": {"cumple_metrica": exactitud >= 0.80},
                "aceptable": not bloqueos,
            },
            "objetivo_sc002": {"cumple_metrica": exactitud >= 0.80},
            "aceptable": not bloqueos,
            "cumple_sc002": not bloqueos,
            "bloqueos": list(bloqueos or []),
            "vocabulario": ["A", "B"],
            "particiones": kwargs.get("particiones"),
            "limitaciones": [],
            "resultados_trazables": [],
        }

    registro.update(
        {
            "auditor": auditor,
            "entrenador": entrenador,
            "exportador": exportador,
            "evaluador": evaluador,
        }
    )
    return registro


def test_entrada_invalida_no_crea_salida_parcial(tmp_path: Path):
    escenario = _preparar_escenario(tmp_path)
    payload = dict(escenario["config_payload"])
    payload["entrenamiento"] = {**payload["entrenamiento"], "epocas": 0}
    ruta = escenario["config"].parent / "invalida.json"
    ruta.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ErrorConfiguracion):
        ejecutar_flujo_entrenamiento(ruta, base_dir=escenario["base"])
    assert not (escenario["base"] / "out" / "entrenamiento").exists()
    assert not (escenario["base"] / "ejecuciones").exists()

    # Raíz de dataset inexistente: error de contrato antes de escribir nada.
    config = cargar_config_flujo_entrenamiento(escenario["config"])
    config.dataset.raiz = str(tmp_path / "no_existe")
    with pytest.raises(ErrorConfiguracion):
        validar_configuracion_entrenamiento(
            config, ruta_config=escenario["config"], base_dir=escenario["base"]
        )


def test_orquestacion_completa_n_dos_y_metrica_baja_no_bloquea(tmp_path: Path):
    escenario = _preparar_escenario(tmp_path)
    dobles = _dobles_entrenamiento(escenario, exactitud=0.4, bloqueos=[])
    constructor, llamadas = _constructor_dataset(escenario)
    resumen = ejecutar_flujo_entrenamiento(
        escenario["config"],
        base_dir=escenario["base"],
        constructor_dataset=constructor,
        auditor=dobles["auditor"],
        entrenador=dobles["entrenador"],
        exportador=dobles["exportador"],
        evaluador=dobles["evaluador"],
    )
    assert llamadas == [1]
    # N=2 por clase => entrenamiento 1, validación 0, prueba 1 y ausencia declarada.
    assert resumen["resultado"] == "exitosa"
    assert resumen["motivo"] is None
    assert resumen["aceptable"] is True
    assert resumen["cumple_sc002"] is True
    assert resumen["exactitud"] == pytest.approx(0.4)
    assert resumen["validacion_ausente"]
    assert all(
        item["motivo"] == "dos_videos_sin_validacion_independiente"
        for item in resumen["validacion_ausente"]
    )
    assert resumen["copias_aumentadas"] >= 1

    # El entrenador recibió validación vacía declarada y configuración efectiva.
    _, vocabulario, config_efectiva, kwargs = dobles["entrenador_llamadas"][0]
    assert vocabulario == ["A", "B"]
    assert kwargs["permitir_validacion_vacia"] is True
    assert config_efectiva["particiones"]["minimo_videos"] == 2
    assert config_efectiva["particiones"]["variantes_entrenamiento"] == ["uniform"]

    # El exportador recibe el bloque de flujo y la estrategia de muestreo.
    _, _, _, kwargs_export = dobles["exportador_llamadas"][0]
    bloque = kwargs_export["flujo_entrenamiento"]
    assert bloque["esquema"] == "flujos.entrenamiento/1.0"
    assert bloque["muestreo"]["estrategia"] == "uniform"
    assert bloque["aumentacion"]["tecnicas"] == ["espejado_horizontal"]
    assert kwargs_export["estrategia_muestreo"] == "uniform"

    directorio = Path(resumen["directorio_ejecucion"])
    assert Path(resumen["informe_md"]).is_file()
    assert Path(resumen["configuracion_efectiva"]).is_file()
    assert Path(resumen["metricas_evaluacion"]).is_file()
    assert (directorio / "capturas" / "README.md").is_file()
    assert "no bloqueante" in Path(resumen["informe_md"]).read_text(encoding="utf-8")
    config_guardada = json.loads(
        Path(resumen["configuracion_efectiva"]).read_text(encoding="utf-8")
    )
    assert config_guardada["id"].startswith("cfg-")
    assert len(config_guardada["hash_configuracion"]) == 64
    assert config_guardada["particiones"]["validacion_ausente"]
    assert config_guardada["preprocesamiento"]["hash_preprocesamiento"]


def test_fallo_transitorio_de_mediapipe_se_reintenta_hasta_tres_veces(tmp_path: Path):
    escenario = _preparar_escenario(tmp_path)
    dobles = _dobles_entrenamiento(escenario)
    constructor, llamadas = _constructor_dataset(escenario, fallos_transitorios=2)
    resumen = ejecutar_flujo_entrenamiento(
        escenario["config"],
        base_dir=escenario["base"],
        constructor_dataset=constructor,
        auditor=dobles["auditor"],
        entrenador=dobles["entrenador"],
        exportador=dobles["exportador"],
        evaluador=dobles["evaluador"],
    )
    assert llamadas == [3]
    assert len(resumen["reintentos"]) == 2
    assert all(r["evento"] == "reintento_deteccion" for r in resumen["reintentos"])
    assert resumen["resultado"] == "exitosa"


def test_fallo_persistente_de_mediapipe_se_reporta_sin_paquete_parcial(tmp_path: Path):
    escenario = _preparar_escenario(tmp_path)
    dobles = _dobles_entrenamiento(escenario)
    constructor, llamadas = _constructor_dataset(escenario, fallos_transitorios=5)
    with pytest.raises(ErrorFlujo) as error:
        ejecutar_flujo_entrenamiento(
            escenario["config"],
            base_dir=escenario["base"],
            constructor_dataset=constructor,
            auditor=dobles["auditor"],
            entrenador=dobles["entrenador"],
            exportador=dobles["exportador"],
            evaluador=dobles["evaluador"],
        )
    assert llamadas == [3]
    assert "3 intentos" in str(error.value)
    assert not (escenario["base"] / "out" / "entrenamiento" / "paquete").exists()
    assert not (escenario["base"] / "ejecuciones").exists()
    assert dobles["entrenador_llamadas"] == []
    assert dobles["exportador_llamadas"] == []


def test_video_corto_no_detiene_el_lote_y_se_reporta(tmp_path: Path):
    escenario = _preparar_escenario(tmp_path)
    dobles = _dobles_entrenamiento(escenario)
    entrada_mala = SimpleNamespace(
        sample_id="corto-01",
        subset="lexical_level",
        variant="uniform",
        status="failed",
        keypoints_path=None,
        error="menos de 10 frames procesables",
    )
    constructor, _ = _constructor_dataset(escenario, entradas_extra=[entrada_mala])
    resumen = ejecutar_flujo_entrenamiento(
        escenario["config"],
        base_dir=escenario["base"],
        constructor_dataset=constructor,
        auditor=dobles["auditor"],
        entrenador=dobles["entrenador"],
        exportador=dobles["exportador"],
        evaluador=dobles["evaluador"],
    )
    assert resumen["resultado"] == "exitosa"
    motivos = [
        item["motivo"] for item in resumen["fallos_persistentes"] if isinstance(item, dict)
    ]
    assert any("menos de 10 frames" in motivo for motivo in motivos)
    texto = Path(resumen["informe_md"]).read_text(encoding="utf-8")
    assert "Fallo persistente" in texto


def test_dataset_vacio_deja_conteos_en_cero_sin_paquete(tmp_path: Path):
    escenario = _preparar_escenario(tmp_path)
    inventario_vacio = {
        "esquema": "clasificacion.inventario/1.0",
        "muestras": [],
        "grupos": {},
        "clases": {},
        "exclusiones": [],
        "resumen": {"total_filas": 0, "elegibles": 0},
    }
    dobles = _dobles_entrenamiento(escenario, auditor_inventario=inventario_vacio)
    constructor, _ = _constructor_dataset(escenario)
    resumen = ejecutar_flujo_entrenamiento(
        escenario["config"],
        base_dir=escenario["base"],
        constructor_dataset=constructor,
        auditor=dobles["auditor"],
        entrenador=dobles["entrenador"],
        exportador=dobles["exportador"],
        evaluador=dobles["evaluador"],
    )
    assert resumen["resultado"] == "bloqueada"
    assert resumen["motivo"] == "dataset_vacio"
    assert resumen["paquete"] is None
    assert resumen["copias_aumentadas"] == 0
    assert dobles["entrenador_llamadas"] == []
    texto = Path(resumen["informe_md"]).read_text(encoding="utf-8")
    assert "Videos procesados**: 0" in texto
    assert "muestras elegibles**: 0" in texto


def test_reproducibilidad_de_particiones_aumentacion_y_config_efectiva(tmp_path: Path):
    resultados = []
    for nombre in ("corrida_a", "corrida_b"):
        escenario = _preparar_escenario(
            tmp_path / nombre,
            nombre_base="trabajo",
            version_modelo="glosas-rep",
        )
        dobles = _dobles_entrenamiento(escenario)
        constructor, _ = _constructor_dataset(escenario)
        resumen = ejecutar_flujo_entrenamiento(
            escenario["config"],
            base_dir=escenario["base"],
            constructor_dataset=constructor,
            auditor=dobles["auditor"],
            entrenador=dobles["entrenador"],
            exportador=dobles["exportador"],
            evaluador=dobles["evaluador"],
        )
        config_efectiva = json.loads(
            Path(resumen["configuracion_efectiva"]).read_text(encoding="utf-8")
        )
        resultados.append((resumen, config_efectiva, dobles))

    primero, cfg_a, dobles_a = resultados[0]
    segundo, cfg_b, dobles_b = resultados[1]
    assert primero["copias_aumentadas"] == segundo["copias_aumentadas"]
    assert cfg_a["hash_configuracion"] == cfg_b["hash_configuracion"]
    assert cfg_a["id"] == cfg_b["id"]
    assert cfg_a["particiones"]["hash_asignaciones"] == cfg_b["particiones"][
        "hash_asignaciones"
    ]
    assert cfg_a["particiones"]["hash_asignaciones"] is not None
    # Misma semilla y datos => las entradas preparadas al entrenador son idénticas.
    datos_a = dobles_a["entrenador_llamadas"][0][0]["entrenamiento"]
    datos_b = dobles_b["entrenador_llamadas"][0][0]["entrenamiento"]
    assert datos_a["puntos"].shape == datos_b["puntos"].shape
    assert datos_a["y"].tolist() == datos_b["y"].tolist()
    assert (datos_a["puntos"] == datos_b["puntos"]).all()
