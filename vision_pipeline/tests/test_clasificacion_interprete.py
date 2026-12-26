"""Pruebas de integración con el intérprete TFLite real y CLI de inferencia."""

from __future__ import annotations

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from test_clasificacion_auditoria import Escenario  # noqa: E402

from clasificacion_helpers import (  # noqa: E402
    crear_secuencia,
    escribir_keypoints,
    escribir_metadata,
)
from vision_pipeline.clasificacion.cli import main  # noqa: E402
from vision_pipeline.clasificacion.datos import cargar_configuracion  # noqa: E402
from vision_pipeline.clasificacion.exportacion import exportar_paquete  # noqa: E402
from vision_pipeline.clasificacion.inferencia import (  # noqa: E402
    ClasificadorLocal,
    InterpreteTFLite,
    validar_paquete,
)
from vision_pipeline.clasificacion.red import crear_modelo  # noqa: E402


def _exportar_modelo_real(
    directorio: Path,
    *,
    vocabulario: list[str],
    modo: str = "puntos",
) -> tuple[Path, object, dict]:
    config = cargar_configuracion()
    tf.keras.utils.set_random_seed(123)
    modelo = crear_modelo(len(vocabulario), config, modo=modo)
    umbrales = {
        "umbral_confianza": 1e-6,
        "cobertura_minima": 0.0,
        "cobertura_minima_grupos": {
            "pose": 0.0,
            "face": 0.0,
            "manos": 0.0,
            "hombros": 0.0,
        },
    }
    paquete = directorio / "paquete"
    metadata = exportar_paquete(
        modelo,
        vocabulario,
        paquete,
        modo=modo,
        config=config,
        umbrales=umbrales,
        version_modelo="glosas-prueba-1",
    )
    return paquete, modelo, metadata


def test_interprete_tflite_real_reconoce_y_coincide_con_vector_de_referencia(
    tmp_path: Path,
):
    vocabulario = ["A", "B", "C"]
    paquete, modelo, metadata = _exportar_modelo_real(
        tmp_path, vocabulario=vocabulario
    )
    validado = validar_paquete(paquete)
    assert validado.paquete.vocabulario == vocabulario
    assert validado.paquete.sha256_modelo == metadata["sha256_modelo"]
    assert validado.paquete.hash_paquete == metadata["hash_paquete"]

    clasificador = ClasificadorLocal(paquete)
    assert isinstance(clasificador.interprete, InterpreteTFLite)
    secuencia = crear_secuencia(12, nombre="real-001")
    resultado = clasificador.clasificar(secuencia)

    # Vector de referencia: mismas entradas preparadas en Keras y TFLite.
    from vision_pipeline.clasificacion.preparacion import preparar_secuencia

    preparada = preparar_secuencia(secuencia)
    x = preparada.tensor_lote()
    vector_keras = modelo.predict(x, verbose=0)[0]
    interprete = tf.lite.Interpreter(model_path=str(paquete / "modelo.tflite"))
    interprete.allocate_tensors()
    entrada = interprete.get_input_details()[0]
    salida = interprete.get_output_details()[0]
    interprete.set_tensor(entrada["index"], x)
    interprete.invoke()
    vector_tflite = interprete.get_tensor(salida["index"])[0]
    np.testing.assert_allclose(vector_keras, vector_tflite, atol=1e-5, rtol=1e-5)
    indice = int(np.argmax(vector_tflite))

    assert resultado.estado == "reconocido"
    assert resultado.glosa == vocabulario[indice]
    assert resultado.confianza == pytest.approx(float(vector_tflite[indice]), abs=1e-6)
    assert resultado.secuencia_id == "real-001"
    assert resultado.version_modelo == "glosas-prueba-1"
    assert resultado.cobertura == pytest.approx(1.0)
    assert set(resultado.cobertura_por_grupo) >= {"pose", "face", "manos", "hombros"}


def test_cli_inferir_y_consultar_multiplicadores(tmp_path: Path, capsys):
    vocabulario = ["A", "B"]
    paquete, _, _ = _exportar_modelo_real(tmp_path, vocabulario=vocabulario)
    raiz = tmp_path / "dataset_out"
    raiz.mkdir()
    secuencia = crear_secuencia(12, nombre="cli-001")
    kp = escribir_keypoints(
        raiz / "lexical_level" / "A" / "cli-001" / "uniform" / "keypoints.json",
        secuencia,
        sample_id="cli-001",
        subset="lexical_level",
        class_label="A",
        variant="uniform",
    )
    escribir_metadata(
        kp.parent / "metadata.json",
        sample_id="cli-001",
        subset="lexical_level",
        class_label="A",
        variant="uniform",
    )

    codigo = main(
        [
            "inferir",
            "--paquete",
            str(paquete),
            "--secuencia",
            str(kp),
            "--raiz",
            str(raiz),
        ]
    )
    assert codigo == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["estado"] == "reconocido"
    assert payload["glosa"] in vocabulario
    assert payload["secuencia_id"] == "cli-001"
    assert payload["version_modelo"] == "glosas-prueba-1"

    codigo = main(["multiplicadores", "--ruta", str(paquete)])
    assert codigo == 0
    info = json.loads(capsys.readouterr().out)
    assert info["version_modelo"] == "glosas-prueba-1"
    unidades = info["multiplicadores"]
    assert len(unidades) == 10
    assert [u["id"] for u in unidades] == [
        *(f"manos_brazos_{i}" for i in range(7)),
        *(f"cara_torso_{i}" for i in range(3)),
    ]
    assert all(u["seccion"] in ("manos_brazos", "cara_torso") for u in unidades)
    assert all(u["valor"] == 0.0 for u in unidades)

    # Paquete manipulado: el CLI informa el error recuperable y falla.
    (paquete / "modelo.tflite").write_bytes(b"corrupto")
    codigo = main(["inferir", "--paquete", str(paquete), "--secuencia", str(kp)])
    assert codigo != 0
    assert "Hash del modelo" in capsys.readouterr().err


def test_cli_entrada_invalida_devuelve_estado_invalido(tmp_path: Path, capsys):
    paquete, _, _ = _exportar_modelo_real(tmp_path, vocabulario=["A", "B"])
    raiz = tmp_path / "dataset_out"
    raiz.mkdir()
    secuencia = crear_secuencia(12, nombre="cli-corta")
    kp = escribir_keypoints(
        raiz / "corta" / "uniform" / "keypoints.json",
        secuencia,
        sample_id="cli-corta",
        subset="lexical_level",
        class_label="A",
        variant="uniform",
        )
    doc = json.loads(kp.read_text(encoding="utf-8"))
    doc["frames"] = doc["frames"][:3]
    kp.write_text(json.dumps(doc), encoding="utf-8")
    escribir_metadata(
        kp.parent / "metadata.json",
        sample_id="cli-corta",
        subset="lexical_level",
        class_label="A",
        variant="uniform",
    )
    codigo = main(
        [
            "inferir",
            "--paquete",
            str(paquete),
            "--secuencia",
            str(kp),
            "--raiz",
            str(raiz),
        ]
    )
    assert codigo == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["estado"] == "invalido"
    assert payload["glosa"] is None
    assert "insuficiente" in payload["motivo"]


def test_flujo_cli_sintetico_audita_particiona_entrena_exporta_evalua_e_infiere(
    tmp_path: Path, capsys
):
    esc = Escenario(tmp_path / "escenario")
    for i in range(1, 4):
        esc.crear_caso(
            f"lex1-{i}",
            subset="lexical_level",
            class_label="1",
            label_raw="Uno",
            label_clean="1",
            label_source="filename_stem",
            carpeta="1",
        )
        esc.crear_caso(
            f"lex2-{i}",
            subset="lexical_level",
            class_label="2",
            label_raw="Dos",
            label_clean="2",
            label_source="filename_stem",
            carpeta="2",
        )
        esc.crear_caso(
            f"fruta-{i}",
            subset="fruits_subset",
            class_label="Badea",
            carpeta="Badea",
        )
    esc.escribir_archivos()
    datos = tmp_path / "glosas"
    datos.mkdir()

    codigo = main(
        [
            "auditar",
            "--dataset",
            str(esc.out),
            "--salida",
            str(datos),
            "--raiz-originales",
            str(esc.dataset),
            "--raiz-manifiestos",
            str(esc.manifiesto),
        ]
    )
    assert codigo == 0
    resumen_auditoria = json.loads(capsys.readouterr().out)
    assert resumen_auditoria["elegibles"] == 9

    codigo = main(
        [
            "particionar",
            "--inventario",
            str(datos),
            "--semilla",
            "42",
            "--salida",
            str(datos),
        ]
    )
    assert codigo == 0
    capsys.readouterr()
    particiones = json.loads((datos / "particiones.json").read_text(encoding="utf-8"))
    assert sorted(particiones["particiones"]) == ["1", "2", "badea"]

    codigo = main(
        [
            "entrenar",
            "--datos",
            str(datos),
            "--config",
            str(Path(__file__).resolve().parents[1] / "config" / "clasificacion.json"),
            "--epocas",
            "1",
            "--version",
            "e2e-1",
            "--salida",
            str(datos / "modelo"),
        ]
    )
    assert codigo == 0
    resumen_entrenamiento = json.loads(capsys.readouterr().out)
    assert resumen_entrenamiento["vocabulario"] == ["1", "2", "badea"]
    assert resumen_entrenamiento["umbrales"]["congelado"] is True

    codigo = main(
        [
            "exportar",
            "--modelo",
            str(datos / "modelo"),
            "--salida",
            str(datos / "paquete"),
        ]
    )
    assert codigo == 0
    resumen_exportacion = json.loads(capsys.readouterr().out)
    assert resumen_exportacion["version_modelo"] == "e2e-1"
    assert (datos / "paquete" / "modelo.tflite").is_file()

    revision = {"realizada": True, "muestra_por_clase": 1, "desacuerdos": []}
    (datos / "revision_humana.json").write_text(
        json.dumps(revision, ensure_ascii=False), encoding="utf-8"
    )
    codigo = main(
        [
            "evaluar",
            "--paquete",
            str(datos / "paquete"),
            "--particion",
            "prueba",
            "--datos",
            str(datos),
            "--revision",
            str(datos / "revision_humana.json"),
            "--salida",
            str(datos / "informe_evaluacion.json"),
        ]
    )
    assert codigo == 0
    resumen_evaluacion = json.loads(capsys.readouterr().out)
    assert resumen_evaluacion["bloqueos"] == []
    informe = json.loads(
        (datos / "informe_evaluacion.json").read_text(encoding="utf-8")
    )
    assert len(informe["resultados_trazables"]) == 3
    assert informe["hash_paquete"] == resumen_exportacion["hash_paquete"]

    # Cada resultado trazable permite identificar el video de origen auditado.
    inventario = json.loads((datos / "inventario.json").read_text(encoding="utf-8"))
    por_sample_id = {
        (m.get("subset"), m.get("sample_id")): m
        for m in inventario["muestras"]
        if m.get("estado") == "elegible"
    }
    for trazable in informe["resultados_trazables"]:
        muestra = por_sample_id[(trazable["subset"], trazable["sample_id"])]
        assert trazable["video_path"] == muestra["video_path"]
        assert trazable["video_sha256"] == muestra["video_sha256"]
        assert trazable["variante"] == muestra["variante"]
        assert trazable["video_sha256"]

    # El CLI también bloquea el informe si el manifiesto de particiones no está
    # congelado, aunque la evaluación se ejecute correctamente.
    manifiesto = json.loads(
        (datos / "particiones.json").read_text(encoding="utf-8")
    )
    manifiesto["congelado"] = False
    (datos / "particiones.json").write_text(
        json.dumps(manifiesto, ensure_ascii=False), encoding="utf-8"
    )
    salida_bloqueada = datos / "informe_no_congelado.json"
    codigo = main(
        [
            "evaluar",
            "--paquete",
            str(datos / "paquete"),
            "--particion",
            "prueba",
            "--datos",
            str(datos),
            "--revision",
            str(datos / "revision_humana.json"),
            "--salida",
            str(salida_bloqueada),
        ]
    )
    assert codigo == 0
    resumen_bloqueado = json.loads(capsys.readouterr().out)
    assert "particiones_no_congeladas" in resumen_bloqueado["bloqueos"]
    informe_bloqueado = json.loads(salida_bloqueada.read_text(encoding="utf-8"))
    assert informe_bloqueado["aceptable"] is False
    assert informe_bloqueado["cumple_sc002"] is False

    kp = esc.out / "lexical_level" / "1" / "lex1-1" / "uniform" / "keypoints.json"
    codigo = main(
        [
            "inferir",
            "--paquete",
            str(datos / "paquete"),
            "--secuencia",
            str(kp),
            "--raiz",
            str(esc.out),
        ]
    )
    assert codigo == 0
    resultado = json.loads(capsys.readouterr().out)
    assert resultado["estado"] in ("reconocido", "indeterminado")
    assert resultado["version_modelo"] == "e2e-1"
    assert resultado["glosa"] in (None, "1", "2", "badea")

    codigo = main(["multiplicadores", "--ruta", str(datos / "paquete")])
    assert codigo == 0
    multiplicadores = json.loads(capsys.readouterr().out)
    assert len(multiplicadores["multiplicadores"]) == 10
