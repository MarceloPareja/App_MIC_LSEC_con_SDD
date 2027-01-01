"""Pruebas de integración TDD: paralelización segura, forward_fill y transición a aumentación."""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_pipeline.dataset.analyzer import AnalysisResult, AnalyzedFrame
from vision_pipeline.dataset.config import DatasetConfig
from vision_pipeline.dataset.models import DetectionFlags, Keypoint3D, SampleRef, ScoreSet
from vision_pipeline.etapas.aumentacion import ejecutar_aumentacion
from vision_pipeline.etapas.comun import ErrorEtapa
from vision_pipeline.etapas.configuracion import (
    AumentacionConfig,
    ConfiguracionEtapas,
    ForwardFillConfig,
    ParticionesAumentacionConfig,
    PreprocesamientoConfig,
    RecursosPreprocesamientoConfig,
    RutaEtapaConfig,
    RutasConfig,
)
from vision_pipeline.etapas.manifests import validar_manifest
from vision_pipeline.etapas.preprocesamiento import ejecutar_preprocesamiento


def _crear_video_sintetico(ruta: Path, *, frames: int = 16, seed: int = 0) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(ruta),
        cv2.VideoWriter_fourcc(*"mp4v"),
        15.0,
        (160, 120),
    )
    rng = np.random.default_rng(seed)
    try:
        for idx in range(frames):
            img = np.zeros((120, 160, 3), dtype=np.uint8)
            color = (int(40 + idx * 10) % 255, int(rng.integers(60, 200)), 180)
            cv2.rectangle(img, (20 + idx * 3, 20), (80 + idx * 3, 90), color, -1)
            writer.write(img)
    finally:
        writer.release()


def _crear_dataset_frutas(raiz: Path, *, clases: tuple[str, ...] = ("MANGO", "COCO"), por_clase: int = 2) -> None:
    seed = 1
    for clase in clases:
        for idx in range(por_clase):
            _crear_video_sintetico(
                raiz / "LSecFruits_subset" / "raw" / clase / f"clip_{idx + 1}.mp4",
                frames=16,
                seed=seed,
            )
            seed += 1


class _AnalizadorSinteticoPicklable:
    """Analizador determinista y serializable para pruebas reales con ProcessPoolExecutor."""

    def __init__(self, config: DatasetConfig, *, fallar_en: tuple[str, ...] = ()) -> None:
        self.config = config
        self.fallar_en = set(fallar_en)

    def analyze(self, sample: SampleRef, *, limit_frames: int | None = None) -> AnalysisResult:
        if sample.sample_id in self.fallar_en:
            raise RuntimeError(f"fallo sintético controlado en {sample.sample_id}")

        # Desplazamiento único por muestra para detectar cualquier contaminación cruzada
        offset = (sum(ord(ch) for ch in sample.sample_id) % 10) * 0.01
        frames: list[AnalyzedFrame] = []
        conditioned: dict[int, np.ndarray] = {}
        total = 12
        for idx in range(total):
            pose_ok = Keypoint3D(
                id=0,
                name="nose",
                x=round(0.45 + offset + idx * 0.002, 4),
                y=0.35,
                z=-0.02,
                visibility=0.95,
                presence=0.92,
            )
            # En idx 4 y 5 la mano izquierda desaparece y un punto de pose baja de confianza
            if idx in (4, 5):
                pose_hombro = Keypoint3D(
                    id=11,
                    name="left_shoulder",
                    x=0.05,
                    y=0.05,
                    z=0.0,
                    visibility=0.15,
                    presence=0.10,
                )
                left_hand: list[Keypoint3D] = []
                det_lh = False
            else:
                pose_hombro = Keypoint3D(
                    id=11,
                    name="left_shoulder",
                    x=round(0.35 + offset + idx * 0.003, 4),
                    y=0.55,
                    z=-0.01,
                    visibility=0.94,
                    presence=0.90,
                )
                left_hand = [
                    Keypoint3D(
                        id=0,
                        name="left_hand_0",
                        x=round(0.25 + offset + idx * 0.004, 4),
                        y=0.65,
                        z=-0.03,
                        visibility=0.93,
                        presence=0.89,
                    )
                ]
                det_lh = True

            frames.append(
                AnalyzedFrame(
                    frame_index=idx,
                    timestamp_ms=float(idx * 66.667),
                    scores=ScoreSet(motion=0.5, quality=0.8, histogram=0.4),
                    histogram_vector=[0.25, 0.25, 0.25, 0.25],
                    groups={
                        "pose": [pose_ok, pose_hombro],
                        "face": [],
                        "left_hand": left_hand,
                        "right_hand": [],
                    },
                    detection=DetectionFlags(
                        pose=True, face=False, left_hand=det_lh, right_hand=False
                    ),
                )
            )
            conditioned[idx] = np.full((64, 64, 3), 120 + idx * 5, dtype=np.uint8)

        return AnalysisResult(
            sample=sample,
            frames=frames,
            frames_processed=total,
            elapsed_ms=12.5,
            width=160,
            height=120,
            fps=15.0,
            duration_ms=800.0,
            group_coverage=0.85,
            group_coverage_by_group={"pose": 1.0, "left_hand": 10 / 12},
            analysis_fps=15.0,
            conditioned_frames=conditioned,
        )


def _crear_analizador_sintetico(config: DatasetConfig) -> _AnalizadorSinteticoPicklable:
    return _AnalizadorSinteticoPicklable(config)


def _crear_analizador_con_fallo(config: DatasetConfig) -> _AnalizadorSinteticoPicklable:
    return _AnalizadorSinteticoPicklable(config, fallar_en=("fruit_mango_clip_1",))


class _AnalizadorCargaControlada(_AnalizadorSinteticoPicklable):
    """Simula carga estable de CPU/análisis por video para validar aceleración SC-001."""

    def __init__(self, config: DatasetConfig, *, espera_s: float = 0.25) -> None:
        super().__init__(config)
        self.espera_s = espera_s

    def analyze(self, sample: SampleRef, *, limit_frames: int | None = None) -> AnalysisResult:
        time.sleep(self.espera_s)
        return super().analyze(sample, limit_frames=limit_frames)


def _crear_analizador_carga_controlada(config: DatasetConfig) -> _AnalizadorCargaControlada:
    return _AnalizadorCargaControlada(config, espera_s=0.35)


def _escribir_dataset_json(ruta: Path) -> None:
    ruta.write_text(
        json.dumps(
            {
                "dataset": {
                    "root": "../dataset",
                    "output_root": "../dataset_out",
                    "manifest_glob": "lsec_lexical_level_1.0.0/lexical_level/manifests/lexical_level_manifest.csv",
                    "fruits_root": "LSecFruits_subset/raw",
                    "video_extensions": [".mp4"],
                    "resume": False,
                },
                "sampling": {
                    "target_frames": 10,
                    "strategies": ["uniform"],
                    "min_gap_frames": 1,
                    "analysis_target_fps": 15,
                    "analysis_max_frames": 20,
                    "histogram_bins": 16,
                },
                "crop": {
                    "mode": "center",
                    "aspect": "1:1",
                    "output_size": [64, 64],
                    "letterbox": True,
                },
                "landmarks": {"enabled": False, "model": "holistic"},
                "filters": [],
                "face": {"enabled": False},
                "debug": {"save_skeleton_video": False},
            }
        ),
        encoding="utf-8",
    )


def _config_etapas(
    base: Path,
    dataset_json: Path,
    *,
    entrada: Path,
    salida: Path,
    salida_aug: Path,
    workers: int | None,
    forward_fill: ForwardFillConfig | None = None,
) -> ConfiguracionEtapas:
    return ConfiguracionEtapas(
        rutas=RutasConfig(
            base=base,
            preprocesamiento=RutaEtapaConfig(entrada=entrada, salida=salida),
            aumentacion=RutaEtapaConfig(entrada=salida, salida=salida_aug),
            entrenamiento=RutaEtapaConfig(entrada=salida_aug, salida=base / "out_ent"),
            inferencia=RutaEtapaConfig(entrada=base / "out_ent", salida=base / "out_inf"),
        ),
        preprocesamiento=PreprocesamientoConfig(
            dataset_config=dataset_json,
            estrategia="uniform",
            subconjuntos=["fruits_subset"],
            workers=workers,
            recursos=RecursosPreprocesamientoConfig(
                max_uso_cpu=1.0,
                max_workers_auto=2,
                ram_por_worker_mb=128,
                ram_libre_reserva_mb=0,
            ),
            forward_fill=forward_fill or ForwardFillConfig(),
        ),
        aumentacion=AumentacionConfig(
            tecnicas=["espejado_horizontal"],
            semilla=42,
            graficos=False,
            workers=1,
            particiones=ParticionesAumentacionConfig(
                minimo_videos=2,
                semilla=42,
                regla="proporciones",
                proporciones={"entrenamiento": 0.5, "validacion": 0.0, "prueba": 0.5},
                variante_base="uniform",
            ),
        ),
    )


def _leer_keypoints_por_muestra(salida: Path) -> dict[str, dict]:
    filas = list(csv.DictReader((salida / "index.csv").open(encoding="utf-8-sig")))
    resultado: dict[str, dict] = {}
    for fila in filas:
        kp_path = salida / fila["keypoints_path"]
        resultado[fila["sample_id"]] = json.loads(kp_path.read_text(encoding="utf-8"))
    return resultado


# --- T007 (US1): Paralelización segura, equivalencia y política de fallos ---


def test_preprocesamiento_paralelo_equivalente_a_serie_y_registra_manifest(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset_limpio"
    _crear_dataset_frutas(dataset_dir, clases=("MANGO", "COCO"), por_clase=2)
    dataset_json = tmp_path / "dataset.json"
    _escribir_dataset_json(dataset_json)

    salida_serie = tmp_path / "dataset_out_serie"
    salida_paralelo = tmp_path / "dataset_out_paralelo"

    cfg_serie = _config_etapas(
        tmp_path,
        dataset_json,
        entrada=dataset_dir,
        salida=salida_serie,
        salida_aug=tmp_path / "aug_s",
        workers=1,
    )
    cfg_paralelo = _config_etapas(
        tmp_path,
        dataset_json,
        entrada=dataset_dir,
        salida=salida_paralelo,
        salida_aug=tmp_path / "aug_p",
        workers=2,
    )

    manifest_s = ejecutar_preprocesamiento(
        cfg_serie, base_dir=tmp_path, analyzer_factory=_crear_analizador_sintetico
    )
    manifest_p = ejecutar_preprocesamiento(
        cfg_paralelo, base_dir=tmp_path, analyzer_factory=_crear_analizador_sintetico
    )

    validar_manifest(manifest_s)
    validar_manifest(manifest_p)

    # Mismo orden determinista de index.csv y mismos keypoints
    filas_s = list(csv.DictReader((salida_serie / "index.csv").open(encoding="utf-8-sig")))
    filas_p = list(csv.DictReader((salida_paralelo / "index.csv").open(encoding="utf-8-sig")))
    assert [f["sample_id"] for f in filas_s] == [f["sample_id"] for f in filas_p]
    assert _leer_keypoints_por_muestra(salida_serie) == _leer_keypoints_por_muestra(salida_paralelo)

    # Trazabilidad de recursos y rendimiento en manifest
    conf_p = manifest_p["configuration"]["preprocesamiento"]
    assert conf_p["workers_solicitados"] == 2
    assert conf_p["workers_efectivos"] >= 1
    assert "recursos" in conf_p
    assert conf_p["forward_fill"]["habilitado"] is False
    assert manifest_p["rendimiento"]["tasa_unidad_s"] > 0


def test_preprocesamiento_paralelo_fallo_preserva_salida_previa(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset_limpio"
    _crear_dataset_frutas(dataset_dir, clases=("MANGO", "COCO"), por_clase=2)
    dataset_json = tmp_path / "dataset.json"
    _escribir_dataset_json(dataset_json)
    salida = tmp_path / "dataset_out"

    cfg_ok = _config_etapas(
        tmp_path,
        dataset_json,
        entrada=dataset_dir,
        salida=salida,
        salida_aug=tmp_path / "aug",
        workers=2,
    )
    manifest_ok = ejecutar_preprocesamiento(
        cfg_ok, base_dir=tmp_path, analyzer_factory=_crear_analizador_sintetico
    )
    run_id_previo = manifest_ok["run_id"]

    with pytest.raises(ErrorEtapa) as exc_info:
        ejecutar_preprocesamiento(
            cfg_ok, base_dir=tmp_path, analyzer_factory=_crear_analizador_con_fallo
        )
    assert exc_info.value.codigo == "muestra_fallida"
    assert "fruit_mango_clip_1" in str(exc_info.value)

    # La salida anterior válida permanece intacta
    manifest_actual = json.loads((salida / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_actual["run_id"] == run_id_previo
    assert manifest_actual["status"] == "completado"


# --- T015 (US3): Combinación paralelo + forward_fill + transición a aumentación ---


def test_paralelo_con_forward_fill_equivalente_a_serie_y_transiciona_a_aumentacion(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset_limpio"
    _crear_dataset_frutas(dataset_dir, clases=("MANGO", "COCO"), por_clase=2)
    dataset_json = tmp_path / "dataset.json"
    _escribir_dataset_json(dataset_json)

    ff = ForwardFillConfig(habilitado=True, umbral_confianza=0.5)
    salida_s = tmp_path / "dataset_out_ff_s"
    salida_p = tmp_path / "dataset_out_ff_p"
    salida_aug = tmp_path / "dataset_augmented"

    cfg_s = _config_etapas(
        tmp_path,
        dataset_json,
        entrada=dataset_dir,
        salida=salida_s,
        salida_aug=tmp_path / "aug_s",
        workers=1,
        forward_fill=ff,
    )
    cfg_p = _config_etapas(
        tmp_path,
        dataset_json,
        entrada=dataset_dir,
        salida=salida_p,
        salida_aug=salida_aug,
        workers=2,
        forward_fill=ff,
    )

    manifest_s = ejecutar_preprocesamiento(
        cfg_s, base_dir=tmp_path, analyzer_factory=_crear_analizador_sintetico
    )
    manifest_p = ejecutar_preprocesamiento(
        cfg_p, base_dir=tmp_path, analyzer_factory=_crear_analizador_sintetico
    )

    kps_s = _leer_keypoints_por_muestra(salida_s)
    kps_p = _leer_keypoints_por_muestra(salida_p)
    assert kps_s == kps_p

    # Verifica que cada muestra completó sus huecos con sus propios datos (sin contaminación)
    for sample_id, doc in kps_p.items():
        offset = (sum(ord(ch) for ch in sample_id) % 10) * 0.01
        for frame in doc["frames"]:
            assert frame["detection"]["left_hand"] is True
            assert len(frame["groups"]["left_hand"]) == 1
            wrist_x = frame["groups"]["left_hand"][0]["x"]
            # Debe pertenecer al rango propio de esa muestra
            assert 0.24 + offset <= wrist_x <= 0.31 + offset

    resumen_s = manifest_s["configuration"]["preprocesamiento"]["forward_fill"]["resumen"]
    resumen_p = manifest_p["configuration"]["preprocesamiento"]["forward_fill"]["resumen"]
    assert resumen_s == resumen_p
    assert resumen_p["frames_completados"] > 0
    assert resumen_p["puntos_completados"] > 0
    assert resumen_p["grupos_completados"] > 0

    # Transición sin problemas hacia Etapa 2 (aumentación)
    manifest_aug = ejecutar_aumentacion(cfg_p, base_dir=tmp_path)
    validar_manifest(manifest_aug)
    assert manifest_aug["status"] == "completado"
    assert (salida_aug / "particiones.json").is_file()


# --- T021 (SC-001): Validación controlada de aceleración >= 40% en >= 8 videos ---


def test_preprocesamiento_paralelo_reduce_tiempo_al_menos_40_por_ciento_en_8_videos(
    tmp_path: Path,
) -> None:
    if (os.cpu_count() or 1) < 4:
        pytest.skip("SC-001 requiere al menos 4 núcleos de CPU")

    dataset_dir = tmp_path / "dataset_limpio"
    _crear_dataset_frutas(dataset_dir, clases=("MANGO", "COCO"), por_clase=4)  # 8 videos
    dataset_json = tmp_path / "dataset.json"
    _escribir_dataset_json(dataset_json)

    salida_s = tmp_path / "dataset_out_bench_s"
    salida_p = tmp_path / "dataset_out_bench_p"

    cfg_s = _config_etapas(
        tmp_path,
        dataset_json,
        entrada=dataset_dir,
        salida=salida_s,
        salida_aug=tmp_path / "aug_bs",
        workers=1,
    )
    cfg_p = _config_etapas(
        tmp_path,
        dataset_json,
        entrada=dataset_dir,
        salida=salida_p,
        salida_aug=tmp_path / "aug_bp",
        workers=4,
    )
    cfg_p = cfg_p.model_copy(
        update={
            "preprocesamiento": cfg_p.preprocesamiento.model_copy(
                update={
                    "recursos": RecursosPreprocesamientoConfig(
                        max_uso_cpu=1.0,
                        max_workers_auto=4,
                        ram_por_worker_mb=128,
                        ram_libre_reserva_mb=0,
                    )
                }
            )
        }
    )

    manifest_s = ejecutar_preprocesamiento(
        cfg_s, base_dir=tmp_path, analyzer_factory=_crear_analizador_carga_controlada
    )
    manifest_p = ejecutar_preprocesamiento(
        cfg_p, base_dir=tmp_path, analyzer_factory=_crear_analizador_carga_controlada
    )

    duracion_s = manifest_s["configuration"]["preprocesamiento"]["duracion_total_ms"]
    duracion_p = manifest_p["configuration"]["preprocesamiento"]["duracion_total_ms"]
    reduccion = (duracion_s - duracion_p) / duracion_s

    assert manifest_p["configuration"]["preprocesamiento"]["workers_efectivos"] == 4
    assert reduccion >= 0.40, (
        f"Se esperaba reducción >= 40%, obtenido {reduccion * 100:.1f}% "
        f"(serie={duracion_s:.1f}ms, paralelo={duracion_p:.1f}ms)"
    )
    assert manifest_p["rendimiento"]["tasa_unidad_s"] > manifest_s["rendimiento"]["tasa_unidad_s"]

