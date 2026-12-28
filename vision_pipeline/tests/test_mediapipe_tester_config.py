"""Pruebas de configuración compartida, seguridad de rutas y entorno (US3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vision_pipeline.mediapipe_tester import (
    EjecutorMediapipeTester,
    SolicitudPruebaMediapipe,
    cargar_configuracion_extraccion,
    resolver_ruta_salida,
    validar_solicitud_prueba,
    verificar_dependencias_preprocesamiento,
)

RAIZ_VP = Path(__file__).resolve().parents[1]
CONFIG_DATASET = RAIZ_VP / "config" / "dataset.json"
ESQUELETO_HOLISTIC = RAIZ_VP / "config" / "skeleton" / "holistic_lsec.json"
ESQUELETO_POSE = RAIZ_VP / "config" / "skeleton" / "pose_default.json"


def test_carga_selectiva_ignora_sampling_dataset_face_debug_y_propaga_cambios(
    tmp_path: Path,
) -> None:
    datos = json.loads(CONFIG_DATASET.read_text(encoding="utf-8"))
    # Apunta a rutas de dataset inexistentes y agrega claves extra de aumentación.
    datos["dataset"]["root"] = "/ruta/inexistente/dataset"
    datos["dataset"]["output_root"] = "/ruta/inexistente/dataset_out"
    datos["sampling"]["target_frames"] = 999  # inválido para DatasetConfig, ignorado aquí
    datos["aumentacion"] = {"tecnicas": ["espejado_horizontal"]}
    datos["landmarks"]["analysis_size"] = [320, 320]
    datos["landmarks"]["min_hand_landmarks_confidence"] = 0.55

    ruta_cfg = tmp_path / "dataset_custom.json"
    ruta_cfg.write_text(json.dumps(datos), encoding="utf-8")

    cfg, _payload = cargar_configuracion_extraccion(ruta_cfg)
    assert cfg.landmarks.model == "holistic"
    assert cfg.landmarks.analysis_size == (320, 320)
    assert cfg.landmarks.min_hand_landmarks_confidence == pytest.approx(0.55)
    assert cfg.nombres_filtros_activos == ["gaussian", "saturation", "grayscale", "focus"]


def test_rechaza_configuracion_inexistente_malformada_o_deshabilitada(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No existe el archivo de configuración"):
        cargar_configuracion_extraccion(tmp_path / "no_existe.json")

    malformado = tmp_path / "roto.json"
    malformado.write_text("{invalido", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON válido"):
        cargar_configuracion_extraccion(malformado)

    datos = json.loads(CONFIG_DATASET.read_text(encoding="utf-8"))
    datos["landmarks"]["enabled"] = False
    deshabilitado = tmp_path / "deshabilitado.json"
    deshabilitado.write_text(json.dumps(datos), encoding="utf-8")
    with pytest.raises(ValueError, match="deshabilitada"):
        cargar_configuracion_extraccion(deshabilitado)

    datos["landmarks"]["enabled"] = True
    datos["landmarks"]["model"] = "pose"
    modelo_pose = tmp_path / "pose.json"
    modelo_pose.write_text(json.dumps(datos), encoding="utf-8")
    with pytest.raises(ValueError, match="holistic"):
        cargar_configuracion_extraccion(modelo_pose)


def test_rechaza_sobrescritura_de_entrada_y_rutas_dentro_de_dataset(tmp_path: Path) -> None:
    video = tmp_path / "entrada.mp4"
    video.write_bytes(b"contenido-no-vacio")

    with pytest.raises(ValueError, match="sobrescribir"):
        resolver_ruta_salida(video, video, base_dir=tmp_path)

    for carpeta in ("dataset", "dataset_out", "dataset_augmented"):
        destino_prohibido = tmp_path / carpeta / "salida.mp4"
        with pytest.raises(ValueError, match="dataset"):
            resolver_ruta_salida(video, destino_prohibido, base_dir=tmp_path)


def test_rechaza_video_inexistente_vacio_y_salida_en_modo_camara(tmp_path: Path) -> None:
    solicitud_inexistente = SolicitudPruebaMediapipe(
        modo="video",
        ruta_video=tmp_path / "faltante.mp4",
        ruta_config=CONFIG_DATASET,
        ruta_esqueleto=ESQUELETO_HOLISTIC,
    )
    with pytest.raises(FileNotFoundError, match="No existe el video"):
        validar_solicitud_prueba(solicitud_inexistente, base_dir=tmp_path)

    vacio = tmp_path / "vacio.mp4"
    vacio.write_bytes(b"")
    solicitud_vacio = SolicitudPruebaMediapipe(
        modo="video",
        ruta_video=vacio,
        ruta_config=CONFIG_DATASET,
        ruta_esqueleto=ESQUELETO_HOLISTIC,
    )
    with pytest.raises(ValueError, match="vacío"):
        validar_solicitud_prueba(solicitud_vacio, base_dir=tmp_path)

    with pytest.raises(ValueError, match="--salida"):
        SolicitudPruebaMediapipe(
            modo="camara",
            indice_camara=0,
            ruta_salida=tmp_path / "out.mp4",
        )


def test_rechaza_esqueleto_incompatible_con_holistic(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"datos")
    solicitud = SolicitudPruebaMediapipe(
        modo="video",
        ruta_video=video,
        ruta_config=CONFIG_DATASET,
        ruta_esqueleto=ESQUELETO_POSE,
    )
    ejecutor = EjecutorMediapipeTester(verificar_entorno=lambda: None)
    with pytest.raises(ValueError, match="holistic"):
        ejecutor.ejecutar(solicitud, base_dir=tmp_path)


def test_error_accionable_cuando_faltan_dependencias_preprocesamiento(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda nombre: None if nombre in {"cv2", "mediapipe"} else object(),
    )
    with pytest.raises(RuntimeError) as exc_info:
        verificar_dependencias_preprocesamiento()

    mensaje = str(exc_info.value)
    assert ".venv-preprocesamiento" in mensaje
    assert "preprocesamiento" in mensaje
