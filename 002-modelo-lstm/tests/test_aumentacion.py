"""Pruebas del pool de aumentación dirigida on-the-fly."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from conftest import create_dataset_out_fixture
from modelo_lstm.aumentacion import (
    aplicar_pool_aleatorio,
    derivar_sub_semilla,
    planificar_epoca,
)
from modelo_lstm.config import ConfiguracionAumentacion, DatasetConfig
from modelo_lstm.dataset import Keypoint3D, discover_samples


def _secuencia_base(n_frames: int = 10, size: int = 64):
    imagenes = np.zeros((n_frames, size, size), dtype=np.uint8)
    # Punto brillante en (x=0.5, y=0.5) para comprobar sincronía geométrica
    imagenes[:, size // 2 - 2 : size // 2 + 3, size // 2 - 2 : size // 2 + 3] = 200
    grupos = []
    for _ in range(n_frames):
        grupos.append(
            {
                "pose": [
                    Keypoint3D(id=11, name="left_shoulder", x=0.4, y=0.5, visibility=0.95),
                    Keypoint3D(id=12, name="right_shoulder", x=0.6, y=0.5, visibility=0.95),
                ],
                "left_hand": [
                    Keypoint3D(id=0, name="wrist", x=0.5, y=0.5, visibility=0.9),
                ],
                "right_hand": [
                    Keypoint3D(id=0, name="wrist", x=0.98, y=0.98, visibility=0.9),
                ],
            }
        )
    return imagenes, grupos


def test_planificar_epoca_genera_deficit_exacto_por_clase(tmp_path: Path) -> None:
    root = create_dataset_out_fixture(
        tmp_path / "dataset_out",
        class_counts={
            ("lexical_level", "clase_a"): 2,
            ("lexical_level", "clase_b"): 4,
            ("fruits_subset", "clase_c"): 5,
        },
        include_failed=False,
    )
    config = DatasetConfig(dataset_root=root, image_size=(64, 64), max_frames=10)
    muestras = discover_samples(config).samples
    aug_cfg = ConfiguracionAumentacion(objetivo_por_clase=4)

    plan = planificar_epoca(muestras, aug_cfg, seed=42, pliegue=0, epoca=0)
    por_clase = Counter(item.class_label for item in plan)
    sinteticas_por_clase = Counter(item.class_label for item in plan if item.es_sintetica)

    assert por_clase["clase_a"] == 4
    assert sinteticas_por_clase["clase_a"] == 2
    assert por_clase["clase_b"] == 4
    assert sinteticas_por_clase["clase_b"] == 0
    assert por_clase["clase_c"] == 5
    assert sinteticas_por_clase["clase_c"] == 0


def test_pool_aleatorio_determinista_y_sin_espejado() -> None:
    imagenes, grupos = _secuencia_base()
    aug_cfg = ConfiguracionAumentacion(max_transformaciones=2)
    sub_semilla = derivar_sub_semilla(42, pliegue=1, epoca=2, sample_id="vid_001", indice_replica=1)

    img_a, grp_a, tec_a = aplicar_pool_aleatorio(imagenes, grupos, aug_cfg, sub_semilla)
    img_b, grp_b, tec_b = aplicar_pool_aleatorio(imagenes, grupos, aug_cfg, sub_semilla)

    assert tec_a == tec_b
    assert 1 <= len(tec_a) <= 2
    assert len(tec_a) == len(set(tec_a))
    assert "espejado_horizontal" not in tec_a
    assert np.allclose(img_a, img_b)
    assert grp_a[0]["left_hand"][0].x == pytest.approx(grp_b[0]["left_hand"][0].x)


def test_traslacion_sincronizada_constante_en_toda_la_secuencia() -> None:
    imagenes, grupos = _secuencia_base(n_frames=6, size=64)
    aug_cfg = ConfiguracionAumentacion(
        tecnicas=["traslacion"],
        max_transformaciones=1,
        max_px_x=10.0,
        max_px_y=10.0,
    )
    img_t, grp_t, tec = aplicar_pool_aleatorio(imagenes, grupos, aug_cfg, sub_semilla=12345)
    assert tec == ("traslacion",)

    # Mismo desplazamiento de keypoint en todos los frames de la secuencia
    xs = [g["left_hand"][0].x for g in grp_t]
    ys = [g["left_hand"][0].y for g in grp_t]
    assert np.allclose(xs, xs[0])
    assert np.allclose(ys, ys[0])

    # El centroide del punto brillante en la imagen debe coincidir con el keypoint trasladado
    ys_px, xs_px = np.where(img_t[0] > 0.5)
    assert len(xs_px) > 0
    cx_img = float(np.mean(xs_px)) / 63.0
    cy_img = float(np.mean(ys_px)) / 63.0
    assert abs(cx_img - xs[0]) < 0.05
    assert abs(cy_img - ys[0]) < 0.05


def test_aumentacion_sincronizada_en_resolucion_224() -> None:
    imagenes, grupos = _secuencia_base(n_frames=6, size=224)
    aug_cfg = ConfiguracionAumentacion(max_transformaciones=2)
    img_aug, grp_aug, tec = aplicar_pool_aleatorio(imagenes, grupos, aug_cfg, sub_semilla=2026)
    assert img_aug.shape == (6, 224, 224)
    assert img_aug.dtype == np.float32
    assert 0.0 <= float(img_aug.min()) and float(img_aug.max()) <= 1.0
    assert len(grp_aug) == 6
    assert "espejado_horizontal" not in tec


def test_ruido_gaussiano_y_contraste_respetan_rangos() -> None:
    imagenes, grupos = _secuencia_base(n_frames=6, size=64)
    aug_ruido = ConfiguracionAumentacion(
        tecnicas=["ruido_gaussiano"],
        max_transformaciones=1,
        ruido_imagen_sigma_max=0.05,
        ruido_keypoints_sigma_max=0.01,
    )
    img_r, grp_r, tec_r = aplicar_pool_aleatorio(imagenes, grupos, aug_ruido, sub_semilla=99)
    assert tec_r == ("ruido_gaussiano",)
    assert img_r.min() >= 0.0 and img_r.max() <= 1.0
    assert abs(grp_r[0]["left_hand"][0].x - 0.5) < 0.05

    aug_contraste = ConfiguracionAumentacion(
        tecnicas=["cambio_contraste"],
        max_transformaciones=1,
        contraste_min=0.8,
        contraste_max=1.2,
    )
    img_c, grp_c, tec_c = aplicar_pool_aleatorio(imagenes, grupos, aug_contraste, sub_semilla=99)
    assert tec_c == ("cambio_contraste",)
    assert img_c.min() >= 0.0 and img_c.max() <= 1.0
    # El contraste no altera las coordenadas de los keypoints
    assert grp_c[0]["left_hand"][0].x == pytest.approx(0.5)
    # Constante en todos los frames
    assert np.allclose(img_c[0], img_c[-1])


def test_out_of_frame_marcado_si_keypoint_sale_del_cuadro() -> None:
    imagenes, grupos = _secuencia_base(n_frames=4, size=64)
    aug_cfg = ConfiguracionAumentacion(
        tecnicas=["escala"],
        max_transformaciones=1,
        escala_min=1.0,
        escala_max=1.15,
    )
    # Con escala > 1.05, el punto en (0.98, 0.98) sale de [0, 1]
    salio = False
    for semilla in range(1, 25):
        _, grp_t, _ = aplicar_pool_aleatorio(imagenes, grupos, aug_cfg, sub_semilla=semilla)
        if grp_t[0]["right_hand"][0].out_of_frame:
            salio = True
            break
    assert salio


def test_epocas_consecutivas_generan_transformaciones_distintas() -> None:
    imagenes, grupos = _secuencia_base(n_frames=6, size=64)
    aug_cfg = ConfiguracionAumentacion(max_transformaciones=2)
    semilla_ep0 = derivar_sub_semilla(42, pliegue=0, epoca=0, sample_id="vid_001", indice_replica=1)
    semilla_ep1 = derivar_sub_semilla(42, pliegue=0, epoca=1, sample_id="vid_001", indice_replica=1)

    assert semilla_ep0 != semilla_ep1
    img_0, grp_0, tec_0 = aplicar_pool_aleatorio(imagenes, grupos, aug_cfg, semilla_ep0)
    img_1, grp_1, tec_1 = aplicar_pool_aleatorio(imagenes, grupos, aug_cfg, semilla_ep1)

    assert not np.allclose(img_0, img_1) or tec_0 != tec_1 or (
        grp_0[0]["left_hand"][0].x != grp_1[0]["left_hand"][0].x
    )


def test_pool_aleatorio_tensor_numpy_equivale_a_pydantic() -> None:
    from modelo_lstm.preprocessing import (
        compactar_keypoints_frame,
        compactar_keypoints_secuencia,
        grupos_a_tensor_crudo,
    )

    imagenes, grupos = _secuencia_base(n_frames=6, size=64)
    tensor_base = grupos_a_tensor_crudo(grupos)
    assert tensor_base.shape == (6, 57, 5)

    for tecnica in ("rotacion_ligera", "traslacion", "escala", "cambio_contraste"):
        aug_cfg = ConfiguracionAumentacion(tecnicas=[tecnica], max_transformaciones=1)
        img_p, grp_p, tec_p = aplicar_pool_aleatorio(imagenes, grupos, aug_cfg, sub_semilla=777)
        img_t, kp_t, tec_t = aplicar_pool_aleatorio(imagenes, tensor_base, aug_cfg, sub_semilla=777)

        assert tec_p == tec_t
        assert np.allclose(img_p, img_t, atol=1e-5)
        assert isinstance(kp_t, np.ndarray)
        assert kp_t.shape == (6, 57, 5)

        ref = np.stack([compactar_keypoints_frame(g) for g in grp_p], axis=0)
        vec = compactar_keypoints_secuencia(kp_t)
        assert np.allclose(vec, ref, atol=1e-5)

    # Ruido gaussiano vectorizado preserva rangos y forma
    aug_ruido = ConfiguracionAumentacion(tecnicas=["ruido_gaussiano"], max_transformaciones=1)
    img_r, kp_r, tec_r = aplicar_pool_aleatorio(imagenes, tensor_base, aug_ruido, sub_semilla=99)
    assert tec_r == ("ruido_gaussiano",)
    assert isinstance(kp_r, np.ndarray) and kp_r.shape == (6, 57, 5)
    assert img_r.min() >= 0.0 and img_r.max() <= 1.0
    assert abs(float(kp_r[0, 15, 0]) - 0.5) < 0.05


def test_registro_tecnicas_expone_alcances_y_rechaza_desconocidas() -> None:
    from modelo_lstm.aumentacion import (
        REGISTRO_TECNICAS,
        DefinicionTecnica,
        aplicar_tecnica,
        listar_tecnicas_registradas,
        obtener_definicion_tecnica,
    )

    registradas = listar_tecnicas_registradas()
    assert set(registradas) == {
        "rotacion_ligera",
        "traslacion",
        "escala",
        "ruido_gaussiano",
        "cambio_contraste",
    }
    assert set(REGISTRO_TECNICAS.keys()) == set(registradas)

    for nombre in ("rotacion_ligera", "traslacion", "escala", "ruido_gaussiano"):
        defn = obtener_definicion_tecnica(nombre)
        assert isinstance(defn, DefinicionTecnica)
        assert defn.alcance == "imagen_y_keypoints"

    defn_contraste = obtener_definicion_tecnica("cambio_contraste")
    assert defn_contraste.alcance == "solo_imagen"

    with pytest.raises(ValueError, match="no registrada"):
        obtener_definicion_tecnica("tecnica_inexistente")

    imagenes, grupos = _secuencia_base(n_frames=2, size=64)
    aug_cfg = ConfiguracionAumentacion()
    with pytest.raises(ValueError, match="espejado_horizontal"):
        aplicar_tecnica("espejado_horizontal", imagenes, grupos, aug_cfg, sub_semilla=7)


def test_aplicar_tecnica_funciona_en_grupos_y_tensor() -> None:
    from modelo_lstm.aumentacion import aplicar_tecnica
    from modelo_lstm.preprocessing import grupos_a_tensor_crudo

    imagenes, grupos = _secuencia_base(n_frames=4, size=64)
    tensor_base = grupos_a_tensor_crudo(grupos)
    aug_cfg = ConfiguracionAumentacion()

    img_g, grp_g, defn_g = aplicar_tecnica("traslacion", imagenes, grupos, aug_cfg, sub_semilla=123)
    img_t, kp_t, defn_t = aplicar_tecnica("traslacion", imagenes, tensor_base, aug_cfg, sub_semilla=123)

    assert defn_g.nombre == "traslacion"
    assert defn_g.alcance == "imagen_y_keypoints"
    assert defn_t == defn_g
    assert np.allclose(img_g, img_t, atol=1e-5)
    assert isinstance(kp_t, np.ndarray) and kp_t.shape == (4, 57, 5)
    assert grp_g[0]["left_hand"][0].x == pytest.approx(float(kp_t[0, 15, 0]), abs=1e-5)


def test_registrar_tecnica_dinamica_habilita_configuracion_y_pool(monkeypatch) -> None:
    from modelo_lstm import aumentacion

    copia_registro = dict(aumentacion.REGISTRO_TECNICAS)
    monkeypatch.setattr(aumentacion, "REGISTRO_TECNICAS", copia_registro)

    def _solo_kp_grupos(imagenes, grupos_frames, config, rng_np, centro_px):
        nuevos = []
        for frame_g in grupos_frames:
            nuevos.append(
                {
                    g: [
                        p.model_copy(update={"x": float(np.clip(p.x + 0.02, 0.0, 1.0))})
                        for p in pts
                    ]
                    for g, pts in frame_g.items()
                }
            )
        return imagenes, nuevos

    def _solo_kp_tensor(imagenes, keypoints_crudos, config, rng_np, centro_px):
        salida = keypoints_crudos.copy()
        salida[:, :, 0] = np.clip(salida[:, :, 0] + 0.02, 0.0, 1.0)
        return imagenes, salida

    aumentacion.registrar_tecnica(
        aumentacion.DefinicionTecnica(
            nombre="jitter_prueba",
            alcance="solo_keypoints",
            aplicar_grupos=_solo_kp_grupos,
            aplicar_tensor=_solo_kp_tensor,
        )
    )

    cfg = ConfiguracionAumentacion(tecnicas=["jitter_prueba"], max_transformaciones=1)
    assert cfg.tecnicas == ["jitter_prueba"]

    imagenes, grupos = _secuencia_base(n_frames=2, size=64)
    img_out, grp_out, defn = aumentacion.aplicar_tecnica(
        "jitter_prueba", imagenes, grupos, cfg, sub_semilla=5
    )
    assert defn.alcance == "solo_keypoints"
    assert np.allclose(img_out, imagenes.astype(np.float32) / 255.0)
    assert grp_out[0]["left_hand"][0].x == pytest.approx(0.52)

    with pytest.raises(ValueError, match="excluida"):
        aumentacion.registrar_tecnica(
            aumentacion.DefinicionTecnica(
                nombre="espejado_horizontal",
                alcance="imagen_y_keypoints",
                aplicar_grupos=_solo_kp_grupos,
                aplicar_tensor=_solo_kp_tensor,
            )
        )
