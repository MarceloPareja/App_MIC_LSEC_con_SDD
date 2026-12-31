"""Pruebas unitarias, de extensibilidad y de integración de ``augmentation_tester``."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from conftest import create_dataset_out_fixture
from modelo_lstm import aumentacion
from modelo_lstm.augmentation_tester import (
    TOTAL_PUNTOS_LSEC,
    ConfiguracionPruebaAumentacion,
    calcular_confianza_frame,
    cargar_muestra_entrada,
    ejecutar_prueba_aumentacion,
    main as main_modulo,
    seleccionar_mejor_frame,
)
from modelo_lstm.config import ConfiguracionAumentacion
from modelo_lstm.dataset import FrameRecord, Keypoint3D


def _crear_grupos_completos(confianza: float, *, fuera_de_cuadro: bool = False) -> dict[str, list[dict]]:
    pose_nombres = [
        "nose",
        "left_eye_inner",
        "left_eye",
        "left_eye_outer",
        "right_eye_inner",
        "right_eye",
        "right_eye_outer",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
    ]
    face_nombres = [
        "face_46", "face_105", "face_55", "face_276", "face_334", "face_285",
        "face_61", "face_291", "face_78", "face_80", "face_81", "face_82",
        "face_13", "face_312", "face_311", "face_310", "face_308", "face_324",
        "face_318", "face_402", "face_317", "face_14", "face_87", "face_178",
        "face_88", "face_95",
    ]
    pose = [
        {
            "id": i,
            "name": nombre,
            "x": 0.4 if "left" in nombre else (0.6 if "right" in nombre else 0.5),
            "y": 0.3 + 0.02 * i,
            "z": 0.0,
            "visibility": confianza,
            "presence": confianza,
            "out_of_frame": fuera_de_cuadro,
        }
        for i, nombre in enumerate(pose_nombres)
    ]
    face = [
        {
            "id": i,
            "name": nombre,
            "x": 0.45 + 0.004 * i,
            "y": 0.25 + 0.003 * i,
            "z": 0.0,
            "visibility": confianza,
            "presence": confianza,
            "out_of_frame": fuera_de_cuadro,
        }
        for i, nombre in enumerate(face_nombres)
    ]
    left_hand = [
        {
            "id": i,
            "name": "wrist" if i == 0 else f"left_hand_{i}",
            "x": 0.25 + 0.005 * i,
            "y": 0.55 + 0.005 * i,
            "z": 0.0,
            "visibility": confianza,
            "presence": confianza,
            "out_of_frame": fuera_de_cuadro,
        }
        for i in range(21)
    ]
    right_hand = [
        {
            "id": i,
            "name": "wrist" if i == 0 else f"right_hand_{i}",
            "x": 0.70 + 0.005 * i,
            "y": 0.55 + 0.005 * i,
            "z": 0.0,
            "visibility": confianza,
            "presence": confianza,
            "out_of_frame": fuera_de_cuadro,
        }
        for i in range(21)
    ]
    return {
        "pose": pose,
        "face": face,
        "left_hand": left_hand,
        "right_hand": right_hand,
    }


def _crear_muestra_directa(
    base_dir: Path,
    confianzas: list[float] | None = None,
    *,
    fuera_en_ultimo: bool = False,
) -> tuple[Path, Path]:
    confianzas = confianzas or [0.4, 0.92, 0.65]
    frames_dir = base_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames_payload = []
    for idx, conf in enumerate(confianzas):
        img_path = frames_dir / f"frm_{idx:06d}.jpg"
        img = np.full((96, 96, 3), 60 + idx * 30, dtype=np.uint8)
        cv2.circle(img, (48, 48), 12, (230, 230, 230), -1)
        cv2.imwrite(str(img_path), img)
        grupos = _crear_grupos_completos(
            conf,
            fuera_de_cuadro=(fuera_en_ultimo and idx == len(confianzas) - 1),
        )
        if idx == 1 and not fuera_en_ultimo:
            # Marcar un punto de la mano derecha como fuera de cuadro para probar renderizado
            grupos["right_hand"][-1]["out_of_frame"] = True
        frames_payload.append(
            {
                "frame_index": idx,
                "timestamp_ms": float(idx * 33),
                "image": img_path.name,
                "groups": grupos,
            }
        )
    kp_path = base_dir / "keypoints.json"
    kp_path.write_text(
        json.dumps({"sample_id": "vid_prueba_01", "frames": frames_payload}, indent=2),
        encoding="utf-8",
    )
    return frames_dir, kp_path


def test_configuracion_exige_modos_mutuamente_excluyentes(tmp_path: Path) -> None:
    frames_dir, kp_path = _crear_muestra_directa(tmp_path / "m1")

    cfg_directo = ConfiguracionPruebaAumentacion(frames_dir=frames_dir, keypoints_path=kp_path)
    assert cfg_directo.frames_dir == frames_dir

    cfg_catalogo = ConfiguracionPruebaAumentacion(dataset_root=tmp_path, sample_id="s1")
    assert cfg_catalogo.sample_id == "s1"

    with pytest.raises(ValidationError, match="mutuamente excluyentes"):
        ConfiguracionPruebaAumentacion(
            frames_dir=frames_dir,
            keypoints_path=kp_path,
            dataset_root=tmp_path,
            sample_id="s1",
        )

    with pytest.raises(ValidationError, match="proporcionar"):
        ConfiguracionPruebaAumentacion()

    with pytest.raises(ValidationError, match="frames_dir"):
        ConfiguracionPruebaAumentacion(frames_dir=frames_dir)


def test_cargar_muestra_entrada_modos_y_errores_recuperables(tmp_path: Path) -> None:
    frames_dir, kp_path = _crear_muestra_directa(tmp_path / "directo")
    sample_id, frames, modo, orig_f, orig_k = cargar_muestra_entrada(
        ConfiguracionPruebaAumentacion(frames_dir=frames_dir, keypoints_path=kp_path)
    )
    assert sample_id == "vid_prueba_01"
    assert modo == "directo"
    assert len(frames) == 3
    assert Path(orig_f) == frames_dir
    assert Path(orig_k) == kp_path

    # Modo catálogo
    root = create_dataset_out_fixture(tmp_path / "dataset_out", include_failed=False)
    from modelo_lstm.config import DatasetConfig
    from modelo_lstm.dataset import discover_samples

    muestras = discover_samples(DatasetConfig(dataset_root=root, variant="all")).samples
    objetivo = muestras[0]
    sid_cat, frames_cat, modo_cat, _, _ = cargar_muestra_entrada(
        ConfiguracionPruebaAumentacion(dataset_root=root, sample_id=objetivo.sample_id)
    )
    assert sid_cat == objetivo.sample_id
    assert modo_cat == "catalogo"
    assert len(frames_cat) == len(objetivo.frames)

    # Errores recuperables
    with pytest.raises(FileNotFoundError, match="carpeta de frames"):
        cargar_muestra_entrada(
            ConfiguracionPruebaAumentacion(
                frames_dir=tmp_path / "inexistente",
                keypoints_path=kp_path,
            )
        )

    kp_malo = tmp_path / "roto.json"
    kp_malo.write_text("{json invalido", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        cargar_muestra_entrada(
            ConfiguracionPruebaAumentacion(frames_dir=frames_dir, keypoints_path=kp_malo)
        )

    with pytest.raises(FileNotFoundError, match="sample_id"):
        cargar_muestra_entrada(
            ConfiguracionPruebaAumentacion(dataset_root=root, sample_id="no_existe_999")
        )


def test_calcular_confianza_y_seleccionar_mejor_frame_con_desempate(tmp_path: Path) -> None:
    assert TOTAL_PUNTOS_LSEC == 83
    grupos_llenos = {
        g: [Keypoint3D.model_validate(p) for p in pts]
        for g, pts in _crear_grupos_completos(0.8).items()
    }
    eval_lleno = calcular_confianza_frame(grupos_llenos, frame_index=2)
    assert eval_lleno.total_puntos_esperados == 83
    assert eval_lleno.puntos_validos_en_cuadro == 83
    assert eval_lleno.puntaje_confianza == pytest.approx(0.8, abs=1e-6)

    # Punto fuera de cuadro aporta 0
    grupos_parcial = {
        g: [p.model_copy() for p in pts] for g, pts in grupos_llenos.items()
    }
    grupos_parcial["pose"][0] = grupos_parcial["pose"][0].model_copy(update={"out_of_frame": True})
    eval_parcial = calcular_confianza_frame(grupos_parcial, frame_index=0)
    assert eval_parcial.puntos_validos_en_cuadro == 82
    assert eval_parcial.puntos_fuera_de_cuadro == 1
    assert eval_parcial.puntaje_confianza == pytest.approx((82 * 0.8) / 83.0, abs=1e-6)

    # Desempate determinista por menor frame_index
    dummy_img = tmp_path / "f.jpg"
    dummy_img.write_bytes(b"")
    frames_empate = [
        FrameRecord(frame_index=5, image_path=dummy_img, groups=grupos_llenos),
        FrameRecord(frame_index=1, image_path=dummy_img, groups=grupos_llenos),
        FrameRecord(frame_index=3, image_path=dummy_img, groups=grupos_parcial),
    ]
    elegido, eval_elegido, todas, advs = seleccionar_mejor_frame(frames_empate)
    assert elegido.frame_index == 1
    assert eval_elegido.frame_index == 1
    assert len(todas) == 3
    assert advs == []

    # Caso confianza 0 en todos los frames genera advertencia sin fallar
    grupos_cero = {
        g: [Keypoint3D.model_validate(p) for p in pts]
        for g, pts in _crear_grupos_completos(0.0, fuera_de_cuadro=True).items()
    }
    frames_cero = [
        FrameRecord(frame_index=2, image_path=dummy_img, groups=grupos_cero),
        FrameRecord(frame_index=0, image_path=dummy_img, groups=grupos_cero),
    ]
    elegido_cero, eval_cero, _, advs_cero = seleccionar_mejor_frame(frames_cero)
    assert elegido_cero.frame_index == 0
    assert eval_cero.puntaje_confianza == 0.0
    assert len(advs_cero) == 1


def test_ejecutar_prueba_reproducible_y_exclusion_plot_solo_imagen(tmp_path: Path) -> None:
    frames_dir, kp_path = _crear_muestra_directa(tmp_path / "video_01", [0.35, 0.95, 0.60])
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"

    cfg_a = ConfiguracionPruebaAumentacion(
        frames_dir=frames_dir,
        keypoints_path=kp_path,
        output_dir=out_a,
        seed=123,
        image_size=(224, 224),
    )
    cfg_b = cfg_a.model_copy(update={"output_dir": out_b})

    t0 = time.perf_counter()
    res_a = ejecutar_prueba_aumentacion(cfg_a)
    duracion = time.perf_counter() - t0
    res_b = ejecutar_prueba_aumentacion(cfg_b)

    assert duracion < 10.0
    assert res_a.frame_seleccionado.frame_index == 1
    assert res_b.frame_seleccionado.frame_index == 1

    # Imagen original en escala de grises 224x224
    img_orig = cv2.imread(str(out_a / res_a.ruta_frame_original), cv2.IMREAD_UNCHANGED)
    assert img_orig is not None
    assert img_orig.shape == (224, 224)
    assert (out_a / res_a.ruta_plot_original).is_file()

    por_tecnica = {v.tecnica: v for v in res_a.variantes}
    assert set(por_tecnica.keys()) == {
        "rotacion_ligera",
        "traslacion",
        "escala",
        "ruido_gaussiano",
        "cambio_contraste",
    }

    for nombre in ("rotacion_ligera", "traslacion", "escala", "ruido_gaussiano"):
        var = por_tecnica[nombre]
        assert var.alcance == "imagen_y_keypoints"
        assert var.modifico_imagen is True
        assert var.modifico_keypoints is True
        assert var.ruta_frame == f"{nombre}_frame.png"
        assert var.ruta_plot_keypoints == f"{nombre}_comparacion.png"
        assert (out_a / var.ruta_frame).is_file()
        assert (out_a / var.ruta_plot_keypoints).is_file()
        # Reproducibilidad exacta entre ejecuciones con misma semilla
        assert (out_a / var.ruta_frame).read_bytes() == (out_b / var.ruta_frame).read_bytes()

    # Técnica solo de imagen: NO genera plot de keypoints
    var_contraste = por_tecnica["cambio_contraste"]
    assert var_contraste.alcance == "solo_imagen"
    assert var_contraste.modifico_imagen is True
    assert var_contraste.modifico_keypoints is False
    assert var_contraste.ruta_frame == "cambio_contraste_frame.png"
    assert var_contraste.ruta_plot_keypoints is None
    assert (out_a / "cambio_contraste_frame.png").is_file()
    assert not (out_a / "cambio_contraste_comparacion.png").exists()
    assert not (out_a / "cambio_contraste_keypoints.png").exists()


def test_extensibilidad_tecnica_solo_keypoints_sin_modificar_tester(
    tmp_path: Path, monkeypatch
) -> None:
    copia_registro = dict(aumentacion.REGISTRO_TECNICAS)
    monkeypatch.setattr(aumentacion, "REGISTRO_TECNICAS", copia_registro)

    def _solo_kp_grupos(imagenes, grupos_frames, config, rng_np, centro_px):
        nuevos = []
        for frame_g in grupos_frames:
            nuevos.append(
                {
                    g: [
                        p.model_copy(
                            update={
                                "x": float(np.clip(p.x + 0.03, 0.0, 1.0)),
                                "y": float(np.clip(p.y - 0.02, 0.0, 1.0)),
                            }
                        )
                        for p in pts
                    ]
                    for g, pts in frame_g.items()
                }
            )
        return imagenes, nuevos

    def _solo_kp_tensor(imagenes, keypoints_crudos, config, rng_np, centro_px):
        salida = keypoints_crudos.copy()
        salida[:, :, 0] = np.clip(salida[:, :, 0] + 0.03, 0.0, 1.0)
        return imagenes, salida

    aumentacion.registrar_tecnica(
        aumentacion.DefinicionTecnica(
            nombre="desplazamiento_kp_demo",
            alcance="solo_keypoints",
            aplicar_grupos=_solo_kp_grupos,
            aplicar_tensor=_solo_kp_tensor,
        )
    )

    frames_dir, kp_path = _crear_muestra_directa(tmp_path / "video_ext")
    out_dir = tmp_path / "out_ext"
    cfg = ConfiguracionPruebaAumentacion(
        frames_dir=frames_dir,
        keypoints_path=kp_path,
        output_dir=out_dir,
        image_size=(64, 64),
        aumentacion=ConfiguracionAumentacion(
            tecnicas=["cambio_contraste", "desplazamiento_kp_demo"],
            max_transformaciones=1,
        ),
    )
    resumen = ejecutar_prueba_aumentacion(cfg)
    por_tec = {v.tecnica: v for v in resumen.variantes}

    var_kp = por_tec["desplazamiento_kp_demo"]
    assert var_kp.alcance == "solo_keypoints"
    assert var_kp.modifico_imagen is False
    assert var_kp.modifico_keypoints is True
    assert var_kp.ruta_frame is None
    assert var_kp.ruta_plot_keypoints == "desplazamiento_kp_demo_keypoints.png"
    assert (out_dir / "desplazamiento_kp_demo_keypoints.png").is_file()
    assert not (out_dir / "desplazamiento_kp_demo_frame.png").exists()


def test_output_dir_no_vacio_limpia_artefactos_previos_y_advierte(tmp_path: Path) -> None:
    frames_dir, kp_path = _crear_muestra_directa(tmp_path / "video_clean")
    out_dir = tmp_path / "out_clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    obsoleto = out_dir / "tecnica_vieja_frame.png"
    obsoleto.write_bytes(b"viejo")

    resumen = ejecutar_prueba_aumentacion(
        ConfiguracionPruebaAumentacion(
            frames_dir=frames_dir,
            keypoints_path=kp_path,
            output_dir=out_dir,
            image_size=(64, 64),
            aumentacion=ConfiguracionAumentacion(tecnicas=["cambio_contraste"], max_transformaciones=1),
        )
    )
    assert not obsoleto.exists()
    assert any("artefactos previos" in msg.lower() for msg in resumen.advertencias)


def test_modulo_ejecutable_main_directo_y_error(tmp_path: Path, capsys) -> None:
    frames_dir, kp_path = _crear_muestra_directa(tmp_path / "video_cli")
    out_dir = tmp_path / "out_cli"
    code = main_modulo(
        [
            "--frames-dir",
            str(frames_dir),
            "--keypoints",
            str(kp_path),
            "--output-dir",
            str(out_dir),
            "--image-size",
            "64",
            "--seed",
            "7",
        ]
    )
    assert code == 0
    salida = json.loads(capsys.readouterr().out)
    assert salida["sample_id"] == "vid_prueba_01"
    assert (out_dir / "resumen_aumentacion.json").is_file()

    code_err = main_modulo(["--frames-dir", str(frames_dir)])
    assert code_err == 2
    assert "Error" in capsys.readouterr().err
