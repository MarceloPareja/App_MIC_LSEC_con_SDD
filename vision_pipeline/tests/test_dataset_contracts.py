from __future__ import annotations

import json
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import pytest

from vision_pipeline.dataset.analyzer import AnalysisResult
from vision_pipeline.dataset.config import DatasetConfig
from vision_pipeline.dataset.export import (
    build_keypoints_document,
    build_metadata_document,
    write_index_csv,
)
from vision_pipeline.dataset.inspect import inspect_dataset
from vision_pipeline.dataset.models import (
    DatasetSummary,
    DetectionFlags,
    FrameKeypoints,
    FramingInfo,
    IndexEntry,
    Keypoint3D,
    SampleRef,
    ScoreSet,
    SourceRef,
    SubsetSummary,
    SummaryMetrics,
    TransformRecord,
    VariantOutput,
)

SCHEMA_DIR = (
    Path(__file__).resolve().parents[2] / "specs" / "004-filtro-mediapipe" / "contracts"
)
SCHEMA_DIR_005 = (
    Path(__file__).resolve().parents[2] / "specs" / "005-encuadre-video" / "contracts"
)


def _schema(name: str) -> dict:
    return json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))


def _validar_metadata_11(document: dict) -> None:
    schema = json.loads(
        (SCHEMA_DIR_005 / "metadata.schema.json").read_text(encoding="utf-8")
    )
    framing = json.loads(
        (SCHEMA_DIR_005 / "framing.schema.json").read_text(encoding="utf-8")
    )
    resolver = jsonschema.RefResolver.from_schema(
        schema,
        store={
            "framing.schema.json": framing,
            "https://lsec.local/contracts/dataset/framing.schema.json": framing,
        },
    )
    jsonschema.validate(document, schema, resolver=resolver)


def _sample() -> SampleRef:
    return SampleRef(
        sample_id="vb_000001",
        subset="lexical_level",
        class_label="A",
        class_slug="a",
        video_path=Path("dataset/video.mp4"),
        label_source="manifest",
        duration_ms=1000.0,
        split="train",
    )


def _frames(count: int = 12) -> list[FrameKeypoints]:
    frames = []
    for index in range(count):
        frames.append(
            FrameKeypoints(
                frame_index=index,
                timestamp_ms=index * 33.0,
                groups={
                    "pose": [Keypoint3D(id=0, name="nose", x=0.5, y=0.5, z=-0.1)],
                    "face": [],
                    "left_hand": [],
                    "right_hand": [],
                },
                scores=ScoreSet(motion=0.1, quality=0.2, histogram=0.3),
                detection=DetectionFlags(pose=True),
            )
        )
    return frames


def test_keypoints_document_validates_against_contract() -> None:
    document = build_keypoints_document(_sample(), "uniform", _frames())
    jsonschema.validate(document, _schema("keypoints.schema.json"))
    assert len(document["frames"]) == 12


def test_build_keypoints_document_filtra_83_puntos_lsec() -> None:
    frame = FrameKeypoints(
        frame_index=0,
        timestamp_ms=0.0,
        groups={
            "pose": [
                Keypoint3D(id=0, name="nose", x=0.5, y=0.3, z=0.0),
                Keypoint3D(id=11, name="left_shoulder", x=0.4, y=0.5, z=0.0),
                Keypoint3D(id=27, name="left_ankle", x=0.4, y=0.95, z=0.0),
            ],
            "face": [
                Keypoint3D(id=i, name=f"face_{i}", x=0.5, y=0.3, z=0.0)
                for i in range(478)
            ],
            "left_hand": [
                Keypoint3D(id=i, name=f"left_hand_{i}", x=0.3, y=0.6, z=0.0)
                for i in range(21)
            ],
            "right_hand": [
                Keypoint3D(id=i, name=f"right_hand_{i}", x=0.7, y=0.6, z=0.0)
                for i in range(21)
            ],
        },
        scores=ScoreSet(motion=0.1, quality=0.2, histogram=0.3),
        detection=DetectionFlags(pose=True, face=True, left_hand=True, right_hand=True),
    )
    document = build_keypoints_document(_sample(), "uniform", [frame])
    grupos = document["frames"][0]["groups"]
    assert [p["name"] for p in grupos["pose"]] == ["nose", "left_shoulder"]
    assert len(grupos["face"]) == 26
    assert "face_46" in {p["name"] for p in grupos["face"]}
    assert "face_0" not in {p["name"] for p in grupos["face"]}
    assert len(grupos["left_hand"]) == 21
    assert len(grupos["right_hand"]) == 21


def test_metadata_document_validates_against_contract() -> None:
    sample = _sample()
    frames = _frames()
    analysis = AnalysisResult(
        sample=sample,
        frames=[],
        frames_processed=12,
        elapsed_ms=10.0,
        width=640,
        height=480,
        fps=30.0,
        duration_ms=1000.0,
        group_coverage=1.0,
    )
    output = VariantOutput(
        variant="uniform", target_frames=15, frames=frames, status="ok"
    )
    config = DatasetConfig()
    metadata = build_metadata_document(
        sample,
        "uniform",
        output,
        analysis,
        config,
        Path("dataset_out"),
        SourceRef(manifest_path="dataset/manifest.csv"),
    )
    document = metadata.model_dump(mode="json")
    _validar_metadata_11(document)
    assert document["schema_version"] == "1.1"
    assert "framing" in document["preprocess"]
    assert document["origin"] == "full_video"
    assert document["label_source"] == "manifest"
    assert document["artifacts"]["processed_video"].endswith("processed.mp4")
    assert "metrics" in document
    assert document["metrics"]["coverage_threshold"] == 0.9


def test_metadata_does_not_claim_dominant_person_when_ambiguous() -> None:
    sample = _sample()
    analysis = AnalysisResult(
        sample=sample,
        frames=[],
        frames_processed=15,
        elapsed_ms=10.0,
        width=640,
        height=480,
        fps=30.0,
        duration_ms=1000.0,
        group_coverage=0.5,
        ambiguous_person=True,
        person_presence=0.8,
    )
    output = VariantOutput(
        variant="uniform", target_frames=15, frames=_frames(), status="partial"
    )
    metadata = build_metadata_document(
        sample,
        "uniform",
        output,
        analysis,
        DatasetConfig(),
        Path("dataset_out"),
        SourceRef(manifest_path="dataset/manifest.csv"),
    )
    assert metadata.dominant_person is None
    assert metadata.ambiguous_person is True


def test_summary_with_by_subset_validates_against_index_contract() -> None:
    summary = DatasetSummary(
        lexical_videos=10,
        fruits_videos=2,
        missing_videos=1,
        samples=12,
        variants_ok=40,
        variants_partial=6,
        variants_failed=2,
        metrics=SummaryMetrics(
            frames_processed=120,
            keyframes_selected=60,
            elapsed_ms=100.0,
            group_coverage=0.95,
        ),
        by_subset={
            "lexical_level": SubsetSummary(
                samples_processed=9, samples_failed=1
            ),
            "fruits_subset": SubsetSummary(
                samples_processed=2, samples_failed=0
            ),
        },
    )
    document = json.loads(
        (
            SCHEMA_DIR / "dataset-index.schema.json"
        ).read_text(encoding="utf-8")
    )
    payload = {
        "schema_version": "1.0",
        "created_at": "2026-12-07T00:00:00Z",
        "dataset_root": "dataset",
        "output_root": "dataset_out",
        "summary": summary.model_dump(mode="json"),
        "entries": [],
    }
    jsonschema.validate(payload, document)
    assert payload["summary"]["metrics"]["coverage_threshold"] == 0.9


def test_inspect_requires_summary_and_flags_orphan_processed(tmp_path: Path) -> None:
    (tmp_path / "index.csv").write_text(
        "sample_id,subset,class_label,variant,status,frames_count,keypoints_path,"
        "metadata_path,processed_video_path,error\n",
        encoding="utf-8",
    )
    orphan = tmp_path / "lexical_level" / "a" / "vb_000009" / "processed.mp4"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"stale")
    result = inspect_dataset(tmp_path, schema_dir=SCHEMA_DIR)
    assert not result.ok
    joined = "\n".join(result.errors)
    assert "Falta summary.json" in joined
    assert "processed.mp4 sin fila en index.csv" in joined


def test_inspect_flags_missing_processed_and_failed_package(tmp_path: Path) -> None:
    (tmp_path / "index.csv").write_text(
        "sample_id,subset,class_label,variant,status,frames_count,keypoints_path,"
        "metadata_path,processed_video_path,error\n"
        "vb_000001,lexical_level,A,uniform,partial,12,missing/keypoints.json,"
        "missing/metadata.json,missing/processed.mp4,\n"
        "vb_000002,lexical_level,A,uniform,failed,0,stray/keypoints.json,,,\n",
        encoding="utf-8",
    )
    result = inspect_dataset(tmp_path, schema_dir=SCHEMA_DIR)
    assert not result.ok
    joined = "\n".join(result.errors)
    assert "falta keypoints_path" in joined
    assert "falta processed_video_path" in joined
    assert "failed con paquete" in joined


def _summary_payload(coverage_threshold: float = 0.9) -> dict:
    summary = DatasetSummary(
        lexical_videos=1,
        fruits_videos=0,
        missing_videos=0,
        samples=1,
        variants_ok=0,
        variants_partial=0,
        variants_failed=4,
        metrics=SummaryMetrics(
            frames_processed=0,
            keyframes_selected=0,
            elapsed_ms=0.0,
            group_coverage=None,
            coverage_threshold=coverage_threshold,
        ),
        by_subset={
            "lexical_level": SubsetSummary(
                samples_processed=0,
                samples_failed=1,
                failure_reasons={"no_person_detected": 1},
            ),
            "fruits_subset": SubsetSummary(samples_processed=0, samples_failed=0),
        },
    )
    return {
        "schema_version": "1.0",
        "created_at": "2026-12-08T00:00:00Z",
        "dataset_root": "dataset",
        "output_root": "dataset_out",
        "summary": summary.model_dump(mode="json"),
        "entries": [],
    }


def test_inspect_flags_failed_sample_leftovers(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(
        json.dumps(_summary_payload()), encoding="utf-8"
    )
    (tmp_path / "index.csv").write_text(
        "sample_id,subset,class_label,variant,status,frames_count,keypoints_path,"
        "metadata_path,processed_video_path,error\n"
        "vb_000001,lexical_level,A,uniform,failed,0,,,no_person_detected\n",
        encoding="utf-8",
    )
    leftover = tmp_path / "lexical_level" / "a" / "vb_000001" / "uniform"
    (leftover / "frames").mkdir(parents=True)
    (leftover / "keypoints.json").write_text("{}", encoding="utf-8")

    result = inspect_dataset(tmp_path, schema_dir=SCHEMA_DIR)
    assert not result.ok
    assert any(
        "restos de paquete de una muestra failed" in error
        for error in result.errors
    )


def test_inspect_rejects_wrong_coverage_threshold(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(
        json.dumps(_summary_payload(coverage_threshold=0.8)), encoding="utf-8"
    )
    (tmp_path / "index.csv").write_text(
        "sample_id,subset,class_label,variant,status,frames_count,keypoints_path,"
        "metadata_path,processed_video_path,error\n",
        encoding="utf-8",
    )
    result = inspect_dataset(tmp_path, schema_dir=SCHEMA_DIR)
    assert not result.ok
    assert any("coverage_threshold" in error for error in result.errors)


def test_write_index_csv_keeps_previous_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = IndexEntry(
        sample_id="vb_000001",
        subset="lexical_level",
        class_label="A",
        variant="uniform",
        status="ok",
        frames_count=12,
    )
    path = write_index_csv([entry], tmp_path)
    before = path.read_text(encoding="utf-8")

    class _FailingWriter:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def writeheader(self) -> None:
            pass

        def writerow(self, row) -> None:
            raise RuntimeError("fallo de escritura")

    monkeypatch.setattr(
        "vision_pipeline.dataset.export.csv.DictWriter", _FailingWriter
    )
    with pytest.raises(RuntimeError, match="fallo de escritura"):
        write_index_csv([entry], tmp_path)
    assert path.read_text(encoding="utf-8") == before
    assert not (tmp_path / "index.csv.tmp").exists()


def test_framing_models_validan_reglas_del_modelo_de_datos() -> None:
    transform = TransformRecord(
        frame_index=0,
        timestamp_ms=0.0,
        crop_rect=[0, 0, 640, 360],
        output_size=[640, 640],
        scale=1.0,
        pad=[0, 140],
        source_landmarks_frame=None,
        mode="full_frame_fallback",
    )
    framing = FramingInfo(
        source_orientation="landscape",
        rotation_degrees=0,
        source_aspect=16 / 9,
        source_size=[640, 360],
        output_size=[640, 640],
        method="full_frame_fallback",
        fallback_frames=1,
        transforms=[transform],
    )
    assert framing.transforms[0].crop_rect == [0, 0, 640, 360]
    with pytest.raises(ValueError):
        TransformRecord(
            frame_index=-1,
            timestamp_ms=0.0,
            crop_rect=[0, 0, 640, 360],
            output_size=[640, 640],
            scale=1.0,
            pad=[0, 0],
            source_landmarks_frame=None,
            mode="adaptive_signer",
        )
    with pytest.raises(ValueError):
        FramingInfo(
            source_orientation="landscape",
            rotation_degrees=45,
            source_aspect=16 / 9,
            source_size=[640, 360],
            output_size=[640, 640],
            method="adaptive_signer",
            fallback_frames=0,
            transforms=[],
        )
    with pytest.raises(ValueError):
        FramingInfo(
            source_orientation="landscape",
            rotation_degrees=0,
            source_aspect=16 / 9,
            source_size=[640, 360],
            output_size=[640, 640],
            method="adaptive_signer",
            fallback_frames=0,
            transforms=[
                TransformRecord(
                    frame_index=2,
                    timestamp_ms=10.0,
                    crop_rect=[0, 0, 100, 100],
                    output_size=[640, 640],
                    scale=1.0,
                    pad=[0, 0],
                    source_landmarks_frame=0,
                    mode="adaptive_signer",
                ),
                TransformRecord(
                    frame_index=1,
                    timestamp_ms=5.0,
                    crop_rect=[0, 0, 100, 100],
                    output_size=[640, 640],
                    scale=1.0,
                    pad=[0, 0],
                    source_landmarks_frame=None,
                    mode="full_frame_fallback",
                ),
            ],
        )


def _escribir_paquete_minimo(root: Path, *, legacy: bool = False) -> None:
    sample = _sample()
    frames = _frames()
    analysis = AnalysisResult(
        sample=sample,
        frames=[],
        frames_processed=12,
        elapsed_ms=10.0,
        width=640,
        height=480,
        fps=30.0,
        duration_ms=1000.0,
        group_coverage=1.0,
        transforms=[
            {
                "frame_index": 0,
                "timestamp_ms": 0.0,
                "crop_rect": [0, 0, 640, 480],
                "output_size": [640, 640],
                "scale": 1.0,
                "pad": [0, 80],
                "source_landmarks_frame": None,
                "mode": "legacy_center",
            }
        ],
        framing_method="legacy_center",
        fallback_frames=0,
    )
    output = VariantOutput(
        variant="uniform", target_frames=15, frames=frames, status="ok"
    )
    metadata = build_metadata_document(
        sample,
        "uniform",
        output,
        analysis,
        DatasetConfig(),
        root,
        SourceRef(manifest_path="dataset/manifest.csv"),
    )
    document = metadata.model_dump(mode="json")
    if legacy:
        document["schema_version"] = "1.0"
        document["preprocess"].pop("framing", None)
    base = root / "lexical_level" / "a" / "vb_000001"
    variant_dir = base / "uniform"
    frames_dir = variant_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(base / "processed.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (32, 32),
    )
    for _ in range(12):
        writer.write(np.full((32, 32, 3), 80, dtype=np.uint8))
    writer.release()
    for index, frame in enumerate(frames):
        image = variant_dir / "frames" / f"frm_{index:06d}.jpg"
        cv2.imwrite(str(image), np.full((32, 32, 3), 80, dtype=np.uint8))
        frame.image = f"lexical_level/a/vb_000001/uniform/frames/frm_{index:06d}.jpg"
    keypoints = build_keypoints_document(sample, "uniform", frames)
    (variant_dir / "keypoints.json").write_text(
        json.dumps(keypoints), encoding="utf-8"
    )
    (variant_dir / "metadata.json").write_text(
        json.dumps(document), encoding="utf-8"
    )
    summary = DatasetSummary(
        lexical_videos=1,
        fruits_videos=0,
        missing_videos=0,
        samples=1,
        variants_ok=1,
        variants_partial=0,
        variants_failed=0,
        metrics=SummaryMetrics(
            frames_processed=12,
            keyframes_selected=12,
            elapsed_ms=10.0,
            group_coverage=1.0,
        ),
        by_subset={
            "lexical_level": SubsetSummary(
                samples_processed=1, samples_failed=0
            )
        },
    )
    (root / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "created_at": "2026-12-08T00:00:00Z",
                "dataset_root": "dataset",
                "output_root": "dataset_out",
                "summary": summary.model_dump(mode="json"),
                "entries": [],
            }
        ),
        encoding="utf-8",
    )
    (root / "index.csv").write_text(
        "sample_id,subset,class_label,variant,status,frames_count,keypoints_path,"
        "metadata_path,processed_video_path,error\n"
        "vb_000001,lexical_level,A,uniform,ok,12,"
        "lexical_level/a/vb_000001/uniform/keypoints.json,"
        "lexical_level/a/vb_000001/uniform/metadata.json,"
        "lexical_level/a/vb_000001/processed.mp4,\n",
        encoding="utf-8",
    )


def test_inspect_acepta_metadata_11_con_framing(tmp_path: Path) -> None:
    _escribir_paquete_minimo(tmp_path)
    result = inspect_dataset(tmp_path)
    assert result.ok, result.errors


def test_inspect_conserva_lectura_de_metadata_10(tmp_path: Path) -> None:
    _escribir_paquete_minimo(tmp_path, legacy=True)
    result = inspect_dataset(tmp_path)
    assert result.ok, result.errors


def test_inspect_rechaza_rectangulo_fuera_de_fuente(tmp_path: Path) -> None:
    _escribir_paquete_minimo(tmp_path)
    metadata_path = (
        tmp_path / "lexical_level" / "a" / "vb_000001" / "uniform" / "metadata.json"
    )
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload["preprocess"]["framing"]["transforms"][0]["crop_rect"] = [0, 0, 9999, 480]
    metadata_path.write_text(json.dumps(payload), encoding="utf-8")
    result = inspect_dataset(tmp_path)
    assert not result.ok
    assert any("crop_rect" in error for error in result.errors)


def test_inspect_rechaza_relleno_en_ambos_ejes(tmp_path: Path) -> None:
    _escribir_paquete_minimo(tmp_path)
    metadata_path = (
        tmp_path / "lexical_level" / "a" / "vb_000001" / "uniform" / "metadata.json"
    )
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload["preprocess"]["framing"]["transforms"][0]["pad"] = [20, 20]
    metadata_path.write_text(json.dumps(payload), encoding="utf-8")
    result = inspect_dataset(tmp_path)
    assert not result.ok
    assert any("relleno en ambos ejes" in error for error in result.errors)


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (320, 180),  # 16:9 horizontal
        (180, 320),  # 9:16 vertical
    ],
)
def test_contrato_encuadre_adaptativo_015_16x9_y_9x16(
    tmp_path: Path, width: int, height: int
) -> None:
    from vision_pipeline.dataset.analyzer import VideoAnalyzer
    from vision_pipeline.landmarks.schema import Landmark

    video = tmp_path / f"sample_{width}x{height}.mp4"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (width, height)
    )
    for _ in range(4):
        writer.write(np.full((height, width, 3), 120, dtype=np.uint8))
    writer.release()

    class _UpperBodyLandmarker:
        def detect(self, frame: np.ndarray, timestamp_ms: float) -> dict:
            return {
                "pose": [
                    Landmark(name="nose", x=0.50, y=0.35, z=0.0, visibility=0.95),
                    Landmark(name="left_shoulder", x=0.42, y=0.48, z=0.0, visibility=0.95),
                    Landmark(name="right_shoulder", x=0.58, y=0.48, z=0.0, visibility=0.95),
                    Landmark(name="right_wrist", x=0.64, y=0.52, z=0.0, visibility=0.90),
                ],
                "face": [],
                "left_hand": [],
                "right_hand": [
                    Landmark(name="right_hand_0", x=0.65, y=0.52, z=0.0, visibility=0.90)
                ],
            }

        def close(self) -> None:
            pass

    config = DatasetConfig.model_validate(
        {
            "crop": {"output_size": [640, 640]},
            "sampling": {"analysis_target_fps": 15},
            "landmarks": {"model": "holistic", "analysis_size": [480, 480]},
            "filters": [],
        }
    )
    sample = SampleRef(
        sample_id="vb_000015",
        subset="lexical_level",
        class_label="A",
        class_slug="a",
        video_path=video,
        label_source="manifest",
        duration_ms=266.0,
        split="train",
    )
    analyzer = VideoAnalyzer(
        config, landmarker_factory=lambda _cfg: _UpperBodyLandmarker()
    )
    analysis = analyzer.analyze(sample)
    output = VariantOutput(
        variant="uniform", target_frames=15, frames=_frames(12), status="ok"
    )
    metadata = build_metadata_document(
        sample,
        "uniform",
        output,
        analysis,
        config,
        tmp_path,
        SourceRef(manifest_path="dataset/manifest.csv"),
    )
    document = metadata.model_dump(mode="json")

    # Valida contra metadata.schema.json v1.1 + framing.schema.json (005)
    _validar_metadata_11(document)
    # Verifica compatibilidad de campos base contra metadata.schema.json v1.0 (004)
    doc_004 = json.loads(json.dumps(document))
    doc_004["schema_version"] = "1.0"
    doc_004["preprocess"].pop("framing", None)
    jsonschema.validate(doc_004, _schema("metadata.schema.json"))

    framing = document["preprocess"]["framing"]
    assert framing["output_size"] == [640, 640]
    assert framing["method"] == "adaptive_signer"
    assert framing["fallback_frames"] == 0
    assert framing["transforms"][0]["mode"] == "adaptive_signer"
    for item in framing["transforms"]:
        assert item["output_size"] == [640, 640]
        assert item["pad"][0] == 0 or item["pad"][1] == 0
