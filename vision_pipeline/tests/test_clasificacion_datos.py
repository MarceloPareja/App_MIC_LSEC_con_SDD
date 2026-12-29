"""Pruebas de contratos de datos, adaptadores y correspondencia de formatos."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from clasificacion_helpers import (
    CONFIG,
    ORDEN,
    crear_secuencia,
    escribir_keypoints,
    escribir_metadata,
    serializar_cuadro_keypoints,
)
from vision_pipeline.clasificacion.datos import (
    Cuadro,
    ErrorEsquema,
    ErrorRutaNoAutorizada,
    Punto,
    Secuencia,
    cargar_configuracion,
    orden_puntos_estandar,
    orden_puntos_plano,
)
from vision_pipeline.clasificacion.importacion import (
    adaptar_frame_record,
    cargar_keypoints,
    cargar_metadatos,
    cargar_secuencia_desde_indice,
    resolver_ruta_en_raices,
    resolver_ruta_segura,
    secuencia_desde_frame_records,
)
from vision_pipeline.clasificacion.preparacion import preparar_secuencia


def _fila_indice(
    sample_id: str,
    keypoints_rel: str,
    metadata_rel: str,
    *,
    class_label: str = "A",
    variant: str = "uniform",
) -> dict[str, str]:
    return {
        "sample_id": sample_id,
        "subset": "lexical_level",
        "class_label": class_label,
        "variant": variant,
        "keypoints_path": keypoints_rel,
        "metadata_path": metadata_rel,
    }


def _crear_muestra(
    raiz: Path,
    sample_id: str,
    *,
    version_metadata: str = "1.0",
    extra_metadata: dict | None = None,
) -> tuple[dict[str, str], Path, Path]:
    secuencia = crear_secuencia(12, nombre=sample_id)
    keypoints = escribir_keypoints(
        raiz / "a" / sample_id / "uniform" / "keypoints.json",
        secuencia,
        sample_id=sample_id,
        subset="lexical_level",
        class_label="A",
        variant="uniform",
    )
    metadata = escribir_metadata(
        raiz / "a" / sample_id / "uniform" / "metadata.json",
        sample_id=sample_id,
        subset="lexical_level",
        class_label="A",
        variant="uniform",
        version=version_metadata,
        extra=extra_metadata,
    )
    return (
        _fila_indice(
            sample_id,
            str(keypoints.relative_to(raiz)),
            str(metadata.relative_to(raiz)),
        ),
        keypoints,
        metadata,
    )


def test_configuracion_orden_y_correspondencia_holistic():
    config = cargar_configuracion()
    assert config["version"] == "1.0"
    assert config["pasos_temporales"] == 10
    assert config["valores_por_punto"] == 5
    assert config["semilla"] == 42

    orden = orden_puntos_estandar(config)
    assert len(orden["manos_brazos"]) == 48
    assert len(orden["cara_torso"]) == 37
    assert len(orden_puntos_plano(config)) == 85
    assert orden == CONFIG["orden_puntos"] == ORDEN
    assert len(set(orden["manos_brazos"])) == 48
    assert len(set(orden["cara_torso"])) == 37

    # Los 26 puntos FaceMesh (6 cejas + 20 boca) coinciden con face + mouth del esqueleto Holistic.
    esqueleto = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "config"
            / "skeleton"
            / "holistic_lsec.json"
        ).read_text(encoding="utf-8")
    )
    nombres_face = list(esqueleto["points"]["face"]) + list(
        esqueleto["points"]["mouth"]
    )
    assert nombres_face == orden["cara_torso"][:26]
    assert orden["cara_torso"][26:] == [
        "nose",
        "left_eye_inner",
        "left_eye",
        "left_eye_outer",
        "right_eye_inner",
        "right_eye",
        "right_eye_outer",
        "left_shoulder",
        "right_shoulder",
        "left_hip",
        "right_hip",
    ]
    assert orden["manos_brazos"][-6:] == [
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
    ]


def test_keypoints_10_valido_y_metadatos_10_11_equivalentes(tmp_path: Path):
    raiz = tmp_path / "dataset_out"
    raiz.mkdir()
    fila_10, kp_10, _ = _crear_muestra(raiz, "s10", version_metadata="1.0")
    fila_11, kp_11, _ = _crear_muestra(
        raiz,
        "s11",
        version_metadata="1.1",
        extra_metadata={"framing": {"mode": "center"}},
    )
    secuencia_10 = cargar_secuencia_desde_indice(fila_10, raiz)
    secuencia_11 = cargar_secuencia_desde_indice(fila_11, raiz)
    assert secuencia_10.metadata_version == "1.0"
    assert secuencia_11.metadata_version == "1.1"
    assert secuencia_10.cuadros[0].ancho == 100
    assert secuencia_10.cuadros[0].alto == 100

    preparada_10 = preparar_secuencia(secuencia_10)
    preparada_11 = preparar_secuencia(secuencia_11)
    np.testing.assert_allclose(preparada_10.tensor, preparada_11.tensor, atol=0)
    np.testing.assert_allclose(preparada_10.mascara, preparada_11.mascara, atol=0)
    assert preparada_10.tensor.shape == (10, 425)
    assert preparada_10.tensor.dtype == np.float32

    # La carga directa admite validar identidad y variante.
    secuencia = cargar_keypoints(
        kp_10,
        raiz,
        sample_id="s10",
        subset="lexical_level",
        variante="uniform",
    )
    assert secuencia.keypoints_version == "1.0"
    assert len(secuencia.cuadros) == 12
    assert secuencia.cuadros[0].grupos["pose"][0].nombre == "nose"


def test_metadatos_10_sin_framing_y_11_con_framing(tmp_path: Path):
    raiz = tmp_path / "dataset_out"
    ruta_10 = escribir_metadata(
        raiz / "m10.json",
        sample_id="m10",
        subset="lexical_level",
        class_label="A",
        variant="uniform",
        version="1.0",
        output_size=(640, 640),
    )
    ruta_11 = escribir_metadata(
        raiz / "m11.json",
        sample_id="m11",
        subset="lexical_level",
        class_label="A",
        variant="uniform",
        version="1.1",
        output_size=(640, 640),
        extra={"framing": {"mode": "letterbox"}},
    )
    meta_10 = cargar_metadatos(ruta_10, raiz)
    meta_11 = cargar_metadatos(ruta_11, raiz)
    assert meta_10["version"] == "1.0"
    assert meta_11["version"] == "1.1"
    assert "framing" not in meta_10["raw"]
    assert meta_11["raw"]["framing"]["mode"] == "letterbox"
    assert (meta_10["ancho"], meta_10["alto"]) == (640, 640)

    with pytest.raises(ErrorEsquema, match="Versión de metadatos desconocida"):
        cargar_metadatos(
            escribir_metadata(
                raiz / "m20.json",
                sample_id="m20",
                subset="lexical_level",
                class_label="A",
                variant="uniform",
                version="2.0",
            ),
            raiz,
        )


def test_rechaza_versiones_desconocidas_y_grupos_incompletos(tmp_path: Path):
    raiz = tmp_path / "dataset_out"
    raiz.mkdir()
    fila, kp, _ = _crear_muestra(raiz, "s1")

    documento = json.loads(kp.read_text(encoding="utf-8"))
    documento["schema_version"] = "2.0"
    kp.write_text(json.dumps(documento), encoding="utf-8")
    with pytest.raises(ErrorEsquema, match="Versión de keypoints desconocida"):
        cargar_secuencia_desde_indice(fila, raiz)

    # Una entrada de pose sola no satisface Holistic.
    documento = json.loads(
        escribir_keypoints(
            raiz / "pose.json",
            crear_secuencia(12, nombre="pose"),
        ).read_text(encoding="utf-8")
    )
    for frame in documento["frames"]:
        frame["groups"] = {"pose": frame["groups"]["pose"]}
    (raiz / "pose.json").write_text(json.dumps(documento), encoding="utf-8")
    with pytest.raises(ErrorEsquema, match="grupos ausentes"):
        cargar_keypoints("pose.json", raiz)

    # Metadatos con dimensiones inválidas.
    with pytest.raises(ErrorEsquema, match="output_size"):
        escribir_metadata(
            raiz / "malo.json",
            sample_id="x",
            subset="lexical_level",
            class_label="A",
            variant="uniform",
            output_size=(0, 640),
        )
        cargar_metadatos(raiz / "malo.json", raiz)


def test_rechaza_identidades_inconsistentes(tmp_path: Path):
    raiz = tmp_path / "dataset_out"
    raiz.mkdir()
    fila, kp, meta = _crear_muestra(raiz, "s1")

    with pytest.raises(ErrorEsquema, match="sample_id inconsistente"):
        cargar_secuencia_desde_indice({**fila, "sample_id": "otro"}, raiz)

    meta_doc = json.loads(meta.read_text(encoding="utf-8"))
    meta_doc["sample_id"] = "distinto"
    meta.write_text(json.dumps(meta_doc), encoding="utf-8")
    with pytest.raises(ErrorEsquema, match="sample_id inconsistente"):
        cargar_secuencia_desde_indice(fila, raiz)

    kp_doc = json.loads(kp.read_text(encoding="utf-8"))
    kp_doc["sample_id"] = ""
    kp.write_text(json.dumps(kp_doc), encoding="utf-8")
    with pytest.raises(ErrorEsquema, match="requiere sample_id"):
        cargar_keypoints(kp, raiz)


def test_resolver_rutas_rechaza_escapes_y_acepta_raices_autorizadas(tmp_path: Path):
    raiz = (tmp_path / "dataset_out").resolve()
    raiz.mkdir()
    dentro = raiz / "sub" / "archivo.json"
    dentro.parent.mkdir()
    dentro.write_text("{}", encoding="utf-8")
    fuera = tmp_path / "fuera.json"
    fuera.write_text("{}", encoding="utf-8")

    assert resolver_ruta_segura("sub/archivo.json", raiz) == dentro
    with pytest.raises(ErrorRutaNoAutorizada):
        resolver_ruta_segura("../fuera.json", raiz)
    with pytest.raises(ErrorRutaNoAutorizada):
        resolver_ruta_segura(fuera, raiz)

    # Un archivo de keypoints con una imagen que escapa también se rechaza.
    secuencia = crear_secuencia(12, nombre="escape")
    secuencia.cuadros[0].imagen = "../../fuera.jpg"
    kp = escribir_keypoints(raiz / "escape" / "keypoints.json", secuencia)
    with pytest.raises(ErrorRutaNoAutorizada, match="imagen de keypoints"):
        cargar_keypoints(kp, raiz)

    # Originales: solo dentro de las raíces autorizadas, resolviendo antes.
    dataset = tmp_path / "dataset"
    (dataset / "videos").mkdir(parents=True)
    original = dataset / "videos" / "v1.mp4"
    original.write_bytes(b"video")
    assert (
        resolver_ruta_en_raices("../dataset/videos/v1.mp4", raiz, [dataset])
        == original
    )
    with pytest.raises(ErrorRutaNoAutorizada):
        resolver_ruta_en_raices("../dataset/videos/v1.mp4", raiz, [tmp_path / "otro"])


def test_adaptador_frame_record_equivalente_a_keypoints(tmp_path: Path):
    raiz = tmp_path / "dataset_out"
    raiz.mkdir()
    fila, _, _ = _crear_muestra(raiz, "s1")
    secuencia_kp = cargar_secuencia_desde_indice(fila, raiz)

    registros = []
    for cuadro in secuencia_kp.cuadros:
        serializado = serializar_cuadro_keypoints(cuadro)
        registros.append(
            {
                "schema_version": "1.0",
                "session_id": "sesion-local",
                "frame_id": f"frm_{cuadro.indice:06d}",
                "frame_index": cuadro.indice,
                "timestamp_ms": cuadro.tiempo_ms,
                "source": {"type": "file", "width": 1920, "height": 1080},
                "transform": {"output": [cuadro.ancho, cuadro.alto]},
                "image": {"path": None},
                "landmarks": serializado["groups"],
                "skeleton": {"points_drawn": [], "connections_drawn": []},
            }
        )
    adaptado = adaptar_frame_record(registros[0])
    assert isinstance(adaptado, Cuadro)
    assert adaptado.ancho == 100 and adaptado.alto == 100
    assert adaptado.renderizada is False
    assert {p.nombre for p in adaptado.grupos["pose"]} >= {
        "left_shoulder",
        "right_shoulder",
    }

    secuencia_fr = secuencia_desde_frame_records(
        registros,
        secuencia_id="s1",
        subset="lexical_level",
        class_label="A",
        variante="uniform",
    )
    preparada_kp = preparar_secuencia(secuencia_kp)
    preparada_fr = preparar_secuencia(secuencia_fr)
    np.testing.assert_allclose(preparada_kp.tensor, preparada_fr.tensor, atol=0)
    np.testing.assert_allclose(preparada_kp.mascara, preparada_fr.mascara, atol=0)

    # Un registro con puntos dibujados se identifica como renderizado.
    registros[2]["skeleton"]["points_drawn"] = ["left_hand_0"]
    renderizada = adaptar_frame_record(registros[2])
    assert renderizada.renderizada is True

    # Un FrameRecord con solo pose no satisface Holistic.
    incompleto = dict(registros[0])
    incompleto["landmarks"] = {"pose": registros[0]["landmarks"]["pose"]}
    with pytest.raises(ErrorEsquema, match="grupos ausentes"):
        adaptar_frame_record(incompleto)

    # Versión de FrameRecord desconocida.
    with pytest.raises(ErrorEsquema, match="FrameRecord desconocida"):
        adaptar_frame_record({**registros[0], "schema_version": "2.0"})

    # Secuencia vacía.
    with pytest.raises(ErrorEsquema, match="vacía"):
        secuencia_desde_frame_records([], secuencia_id="vacia")

    # FrameRecord con imagen: solo se admite dentro de la raíz de salidas autorizada.
    registro_imagen = {
        **registros[0],
        "image": {"path": "frames/ok.png"},
    }
    adaptado_imagen = adaptar_frame_record(registro_imagen, raiz_salidas=raiz)
    assert adaptado_imagen.imagen == str((raiz / "frames" / "ok.png").resolve())
    with pytest.raises(ErrorRutaNoAutorizada):
        adaptar_frame_record(registro_imagen)
    with pytest.raises(ErrorRutaNoAutorizada):
        adaptar_frame_record(
            {**registros[0], "image": {"path": "../fuera.png"}},
            raiz_salidas=raiz,
        )
    secuencia_imagen = secuencia_desde_frame_records(
        [registro_imagen] * 12,
        secuencia_id="con-imagen",
        raiz_salidas=raiz,
    )
    assert secuencia_imagen.raiz_salidas == str(raiz.resolve())
    assert secuencia_imagen.cuadros[0].imagen == str(
        (raiz / "frames" / "ok.png").resolve()
    )


def test_modelos_validan_grupos_y_resultado():
    punto = Punto(nombre="x", x=0.5, y=0.5)
    assert punto.es_valido()
    assert not Punto(nombre="x", ausente=True).es_valido()
    assert not Punto(nombre="x", fuera_de_cuadro=True).es_valido()
    assert not Punto(nombre="x", x=1.2).es_valido()
    secuencia = Secuencia(secuencia_id="s")
    assert secuencia.cuadros == []
    assert secuencia.renderizada is False
