"""Pruebas de la etapa de aumentación, gráficos y particiones (US2)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from vision_pipeline.etapas.bloqueo import BloqueoSalida, ErrorSalidaEnUso
from vision_pipeline.etapas.comun import ErrorEtapa, resumir_rendimiento
from vision_pipeline.etapas.configuracion import (
    ErrorConfiguracionEtapa,
    validar_configuracion_etapas,
)
from vision_pipeline.etapas.aumentacion import ejecutar_aumentacion
from vision_pipeline.etapas.manifests import (
    crear_entrada_salida,
    crear_manifest,
    escribir_manifest_atomico,
    marcar_completado,
)

RAIZ = Path(__file__).resolve().parents[1]


def _datos_config(base: Path) -> dict[str, Any]:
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
    datos["aumentacion"]["tecnicas"] = ["espejado_horizontal"]
    datos["aumentacion"]["parametros"] = {}
    datos["aumentacion"]["graficos"] = True
    datos["aumentacion"]["particiones"] = {
        "minimo_videos": 2,
        "semilla": 42,
        "regla": "proporciones",
        "proporciones": {"entrenamiento": 0.5, "validacion": 0.25, "prueba": 0.25},
        "variante_base": "uniform",
    }
    return datos


def _sha_texto(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def _crear_dataset_out(
    base: Path,
    *,
    etiquetas: tuple[str, ...] = ("A", "B"),
    videos_por_clase: int = 3,
) -> Path:
    from clasificacion_helpers import (
        crear_secuencia,
        escribir_keypoints,
        escribir_metadata,
    )

    dataset_out = base / "dataset_out"
    filas: list[dict[str, str]] = []
    for etiqueta in etiquetas:
        class_slug = etiqueta.lower()
        for indice in range(1, videos_por_clase + 1):
            sample_id = f"{class_slug}_{indice:02d}"
            subset = "lexical_level"
            secuencia = crear_secuencia(10, nombre=sample_id)
            dir_variante = (
                dataset_out / subset / class_slug / sample_id / "uniform"
            )
            kp_rel = f"{subset}/{class_slug}/{sample_id}/uniform/keypoints.json"
            meta_rel = f"{subset}/{class_slug}/{sample_id}/uniform/metadata.json"
            escribir_keypoints(
                dataset_out / kp_rel,
                secuencia,
                sample_id=sample_id,
                subset=subset,
                class_label=etiqueta,
                variant="uniform",
            )
            escribir_metadata(
                dataset_out / meta_rel,
                sample_id=sample_id,
                subset=subset,
                class_label=etiqueta,
                variant="uniform",
                video_path=f"videos/{sample_id}.mp4",
                video_sha256=_sha_texto(sample_id),
                extra={"artifacts": {"processed_video": ""}},
            )
            filas.append(
                {
                    "sample_id": sample_id,
                    "subset": subset,
                    "class_label": etiqueta,
                    "variant": "uniform",
                    "status": "ok",
                    "frames_count": "10",
                    "keypoints_path": kp_rel,
                    "metadata_path": meta_rel,
                    "processed_video_path": "",
                    "error": "",
                }
            )

    with (dataset_out / "index.csv").open(
        "w", encoding="utf-8", newline=""
    ) as manejador:
        escritor = csv.DictWriter(manejador, fieldnames=list(filas[0].keys()))
        escritor.writeheader()
        escritor.writerows(filas)
    (dataset_out / "summary.json").write_text(
        json.dumps({"samples": len(filas)}), encoding="utf-8"
    )

    manifest = crear_manifest("preprocesamiento", {"preprocesamiento": {"estrategia": "uniform"}})
    manifest["inputs"] = []
    salidas = [
        crear_entrada_salida(dataset_out, "dataset", base_dir=base),
        crear_entrada_salida(dataset_out / "index.csv", "archivo", base_dir=base),
        crear_entrada_salida(dataset_out / "summary.json", "archivo", base_dir=base),
    ]
    marcar_completado(
        manifest,
        salidas=salidas,
        rendimiento=resumir_rendimiento([1.0], unidad="muestra"),
    )
    escribir_manifest_atomico(dataset_out / "manifest.json", manifest)
    return dataset_out


@pytest.fixture
def escenario(tmp_path: Path):
    pytest.importorskip("matplotlib")
    base = tmp_path / "trabajo"
    base.mkdir()
    _crear_dataset_out(base)
    config = validar_configuracion_etapas(_datos_config(base))
    return base, config


def _leer_json(ruta: Path) -> dict[str, Any]:
    return json.loads(ruta.read_text(encoding="utf-8"))


def test_aumentacion_solo_entrenamiento_original_unico_y_graficos(escenario) -> None:
    base, config = escenario

    manifest = ejecutar_aumentacion(config, base_dir=base)

    salida = base / "dataset_augmented"
    leido = _leer_json(salida / "manifest.json")
    assert leido["status"] == "completado"
    assert leido["stage"] == "aumentacion"
    assert leido["error"] is None
    assert leido["configuration"]["aumentacion"]["tecnicas"] == ["espejado_horizontal"]
    assert manifest["run_id"] == leido["run_id"]
    assert (salida / "particiones.json").is_file()
    assert not (base / "dataset_augmented.fallido.json").exists()
    assert not (base / "dataset_augmented.lock").exists()

    particiones = _leer_json(salida / "particiones.json")
    assert particiones.get("particiones")

    # Cada muestra aparece en una sola partición y con su original presente.
    splits_vistos: dict[str, set[str]] = {}
    variantes_por_split: dict[str, int] = {}
    graficos = 0
    for split in ("entrenamiento", "validacion", "prueba"):
        dir_split = salida / split
        assert dir_split.is_dir()
        splits_vistos[split] = set()
        variantes_split = 0
        for ruta_sample in sorted(dir_split.glob("*/*/*")):
            if not ruta_sample.is_dir():
                continue
            sample_id = ruta_sample.name
            assert sample_id not in splits_vistos[split]
            splits_vistos[split].add(sample_id)
            variantes = sorted(p.name for p in ruta_sample.iterdir() if p.is_dir())
            assert "original" in variantes
            assert variantes == sorted(set(variantes))
            if split == "entrenamiento":
                assert variantes == sorted(["espejado_horizontal", "original"])
            else:
                assert variantes == ["original"]
            for variante in variantes:
                dir_var = ruta_sample / variante
                assert (dir_var / "keypoints.json").is_file()
                assert (dir_var / "metadata.json").is_file()
                assert (dir_var / "grafico.png").is_file()
                graficos += 1
                variantes_split += 1
                if split == "entrenamiento" and variante != "original":
                    metadata = _leer_json(dir_var / "metadata.json")
                    assert metadata["split"] == "entrenamiento"
                    assert metadata["variant"] == "espejado_horizontal"
        variantes_por_split[split] = variantes_split
        assert variantes_split > 0

    # No hay fuga: ningún sample_id puede aparecer en dos splits.
    todos = [splits_vistos[s] for s in splits_vistos]
    assert not (todos[0] & todos[1])
    assert not (todos[0] & todos[2])
    assert not (todos[1] & todos[2])
    assert sum(len(nombres) for nombres in todos) == 6
    assert graficos == sum(variantes_por_split.values())
    # En entrenamiento hay original + aumentada por cada muestra.
    assert (
        variantes_por_split["entrenamiento"]
        == 2 * len(splits_vistos["entrenamiento"])
    )
    assert variantes_por_split["validacion"] == len(splits_vistos["validacion"])
    assert variantes_por_split["prueba"] == len(splits_vistos["prueba"])

    # El manifest registra las salidas e inputs verificables.
    rutas_salida = {item["path"] for item in leido["outputs"]}
    assert "dataset_augmented" in rutas_salida
    assert "dataset_augmented/particiones.json" in rutas_salida
    assert {item["path"] for item in leido["inputs"]} >= {
        "dataset_out",
        "dataset_out/manifest.json",
    }


def test_aumentacion_registra_graficos_desactivados(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    base = tmp_path / "trabajo"
    base.mkdir()
    _crear_dataset_out(base)
    datos = _datos_config(base)
    datos["aumentacion"]["graficos"] = False
    config = validar_configuracion_etapas(datos)

    ejecutar_aumentacion(config, base_dir=base)

    salida = base / "dataset_augmented"
    assert salida.is_dir()
    assert not list(salida.rglob("grafico.png"))


def test_aumentacion_falla_con_manifest_previo_incompleto(escenario) -> None:
    base, config = escenario
    salida = base / "dataset_augmented"
    salida.mkdir()
    (salida / "pasada_anterior.txt").write_text("intacta", encoding="utf-8")
    previo = _leer_json(base / "dataset_out" / "manifest.json")
    previo["status"] = "incompleto"
    previo["finished_at"] = previo["finished_at"]
    previo["error"] = {"code": "interrupcion", "message": "corte"}
    # El manifest incompleto no exige rendimiento, pero sí forma válida.
    previo.pop("rendimiento", None)
    escribir_manifest_atomico(base / "dataset_out" / "manifest.json", previo)

    with pytest.raises(ErrorEtapa) as excinfo:
        ejecutar_aumentacion(config, base_dir=base)

    assert excinfo.value.codigo == "estado_no_completado"
    assert (salida / "pasada_anterior.txt").read_text(encoding="utf-8") == "intacta"
    fallido = _leer_json(base / "dataset_augmented.fallido.json")
    assert fallido["status"] == "fallido"
    assert fallido["error"]["code"] == "estado_no_completado"
    assert fallido["outputs"] == []
    assert not (base / "dataset_augmented.lock").exists()
    assert not list(base.glob(".dataset_augmented.tmp-*"))


def test_aumentacion_interrupcion_marca_incompleto_y_preserva_salida(
    escenario, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, config = escenario
    salida = base / "dataset_augmented"
    salida.mkdir()
    (salida / "pasada_anterior.txt").write_text("intacta", encoding="utf-8")

    import vision_pipeline.etapas.aumentacion as modulo

    def interrumpir(*_args, **_kwargs):
        raise KeyboardInterrupt("corte simulado")

    monkeypatch.setattr(modulo, "particionar_muestras", interrumpir)
    with pytest.raises(KeyboardInterrupt):
        ejecutar_aumentacion(config, base_dir=base)

    incompleto = _leer_json(base / "dataset_augmented.incompleto.json")
    assert incompleto["status"] == "incompleto"
    assert incompleto["error"]["code"] == "interrupcion"
    assert (salida / "pasada_anterior.txt").read_text(encoding="utf-8") == "intacta"
    assert not list(base.glob(".dataset_augmented.tmp-*"))
    assert not (base / "dataset_augmented.lock").exists()


def test_concurrencia_sobre_dataset_augmented_rechaza_sin_tocar_salida(
    escenario,
) -> None:
    base, config = escenario
    salida = base / "dataset_augmented"
    salida.mkdir()
    (salida / "pasada_anterior.txt").write_text("intacta", encoding="utf-8")
    bloqueo = BloqueoSalida(salida, etapa="aumentacion", run_id="otra")
    bloqueo.adquirir()
    try:
        with pytest.raises(ErrorSalidaEnUso) as excinfo:
            ejecutar_aumentacion(config, base_dir=base)
        assert excinfo.value.codigo == "salida_en_uso"
        assert (salida / "pasada_anterior.txt").is_file()
        assert not (base / "dataset_augmented.fallido.json").exists()
        assert not list(base.glob(".dataset_augmented.tmp-*"))
    finally:
        bloqueo.liberar()


def test_transformacion_fuera_de_rango_se_rechaza_en_configuracion() -> None:
    datos = _datos_config(Path("."))
    datos["aumentacion"]["tecnicas"] = ["rotacion_ligera"]
    datos["aumentacion"]["parametros"] = {"rotacion_ligera": {"angulo_max_grados": 20.0}}
    with pytest.raises(ErrorConfiguracionEtapa):
        validar_configuracion_etapas(datos)

    datos = _datos_config(Path("."))
    datos["aumentacion"]["tecnicas"] = ["traslacion"]
    datos["aumentacion"]["parametros"] = {"traslacion": {"max_px_x": 50.0}}
    with pytest.raises(ErrorConfiguracionEtapa):
        validar_configuracion_etapas(datos)


def test_puntos_transformados_fuera_de_cuadro_se_marcan() -> None:
    from clasificacion_helpers import punto
    from vision_pipeline.clasificacion.datos import Cuadro, Secuencia
    from vision_pipeline.flujos.aumentacion import aplicar_subconjunto

    cuadro = Cuadro(
        indice=0,
        tiempo_ms=0.0,
        ancho=100,
        alto=100,
        grupos={
            "pose": [
                punto("left_shoulder", 0.98, 0.5),
                punto("right_shoulder", 0.5, 0.5),
            ],
            "face": [],
            "left_hand": [],
            "right_hand": [],
        },
    )
    secuencia = Secuencia(
        secuencia_id="seq",
        sample_id="seq",
        subset="lexical_level",
        class_label="A",
        variante="uniform",
        cuadros=[cuadro],
    )
    punto_fuera = None
    for sub_semilla in range(100):
        aumentada = aplicar_subconjunto(
            secuencia,
            ["traslacion"],
            {"traslacion": {"max_px_x": 15.0, "max_px_y": 0.000001}},
            sub_semilla=sub_semilla,
        )
        candidato = {
            p.nombre: p for p in aumentada.cuadros[0].grupos["pose"]
        }["left_shoulder"]
        if candidato.x > 1.0:
            punto_fuera = candidato
            break
    assert punto_fuera is not None
    assert punto_fuera.fuera_de_cuadro is True
    assert punto_fuera.x > 1.0


def test_grafico_sin_puntos_visibles_genera_png(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from clasificacion_helpers import punto
    from vision_pipeline.clasificacion.datos import Cuadro, Secuencia
    from vision_pipeline.etapas.graficos import generar_grafico_variante

    cuadro = Cuadro(
        indice=0,
        tiempo_ms=0.0,
        ancho=100,
        alto=100,
        grupos={
            "pose": [
                punto("left_shoulder", 0.5, 0.5, visibilidad=0.0),
                punto("right_shoulder", 1.2, 0.5, fuera=True),
            ],
            "face": [],
            "left_hand": [],
            "right_hand": [],
        },
    )
    secuencia = Secuencia(
        secuencia_id="vacia",
        sample_id="vacia",
        subset="lexical_level",
        class_label="A",
        variante="uniform",
        cuadros=[cuadro],
    )
    destino = tmp_path / "grafico.png"
    generar_grafico_variante(secuencia, destino, titulo="sin puntos")
    assert destino.is_file()
    assert destino.read_bytes().startswith(b"\x89PNG")


def test_aumentacion_paralela_con_graficos_y_workers(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")

    base_seq = tmp_path / "seq"
    base_par = tmp_path / "par"
    for raiz in (base_seq, base_par):
        raiz.mkdir()
        _crear_dataset_out(raiz, etiquetas=("A", "B"), videos_por_clase=3)

    datos_invalido = _datos_config(base_seq)
    datos_invalido["aumentacion"]["workers"] = 0
    with pytest.raises(ErrorConfiguracionEtapa):
        validar_configuracion_etapas(datos_invalido)

    datos_seq = _datos_config(base_seq)
    datos_seq["aumentacion"]["workers"] = 1
    manifest_seq = ejecutar_aumentacion(
        validar_configuracion_etapas(datos_seq), base_dir=base_seq
    )

    datos_par = _datos_config(base_par)
    datos_par["aumentacion"]["workers"] = 2
    manifest_par = ejecutar_aumentacion(
        validar_configuracion_etapas(datos_par), base_dir=base_par
    )

    assert manifest_seq["configuration"]["aumentacion"]["workers"] == 1
    assert manifest_par["configuration"]["aumentacion"]["workers"] == 2
    assert (
        manifest_seq["configuration"]["aumentacion"]["resultado"]
        == manifest_par["configuration"]["aumentacion"]["resultado"]
    )
    graficos_seq = sorted(
        p.relative_to(base_seq / "dataset_augmented").as_posix()
        for p in (base_seq / "dataset_augmented").rglob("grafico.png")
    )
    graficos_par = sorted(
        p.relative_to(base_par / "dataset_augmented").as_posix()
        for p in (base_par / "dataset_augmented").rglob("grafico.png")
    )
    assert graficos_seq == graficos_par
    assert len(graficos_par) == manifest_par["configuration"]["aumentacion"]["resultado"]["variantes"]
