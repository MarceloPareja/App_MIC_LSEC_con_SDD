"""Pruebas del flujo de video externo hasta keypoints e inferencia."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from clasificacion_helpers import crear_secuencia, escribir_keypoints, escribir_metadata
from vision_pipeline.clasificacion.cli import construir_parser
from vision_pipeline.clasificacion.datos import ErrorClasificacion, Resultado
from vision_pipeline.clasificacion.video_externo import (
    MANIFEST_RELATIVO,
    descubrir_videos,
    leer_etiquetas,
    procesar_video_externo,
    procesar_videos_externos,
)
from vision_pipeline.dataset.models import IndexEntry

CONFIG_DATASET = Path(__file__).resolve().parents[1] / "config" / "dataset.json"


def _crear_builder_falso(llamadas: list[dict] | None = None):
    class BuilderFalso:
        def __init__(self, config):
            self.config = config

        def build(self, **kwargs):
            if llamadas is not None:
                llamadas.append(kwargs)
            destino = Path(kwargs["output_root"])
            sample_id = kwargs["sample_ids"][0]
            variante = kwargs["strategies"][0]
            with (Path(kwargs["dataset_root"]) / MANIFEST_RELATIVO).open(
                "r", encoding="utf-8", newline=""
            ) as manejador:
                fila = next(csv.DictReader(manejador))
            etiqueta = fila["label_clean"]
            slug = etiqueta.lower().replace(" ", "_")
            base_rel = Path("lexical_level") / slug / sample_id / variante
            ruta_keypoints = destino / base_rel / "keypoints.json"
            ruta_metadata = destino / base_rel / "metadata.json"
            secuencia = crear_secuencia(12, nombre=sample_id)
            escribir_keypoints(
                ruta_keypoints,
                secuencia,
                sample_id=sample_id,
                class_label=etiqueta,
                variant=variante,
            )
            escribir_metadata(
                ruta_metadata,
                sample_id=sample_id,
                subset="lexical_level",
                class_label=etiqueta,
                variant=variante,
                version="1.1",
            )
            entrada = IndexEntry(
                sample_id=sample_id,
                subset="lexical_level",
                class_label=etiqueta,
                variant=variante,
                status="ok",
                frames_count=12,
                keypoints_path=(base_rel / "keypoints.json").as_posix(),
                metadata_path=(base_rel / "metadata.json").as_posix(),
            )
            return SimpleNamespace(entries=[entrada], summary=None)

    return BuilderFalso


class ClasificadorFalso:
    def __init__(self, glosa: str | None, estado: str = "reconocido"):
        self.paquete = SimpleNamespace(vocabulario=["hola", "adios"])
        self.glosa = glosa
        self.estado = estado

    def clasificar(self, secuencia):
        return Resultado(
            secuencia_id=secuencia.secuencia_id,
            estado=self.estado,
            glosa=self.glosa if self.estado == "reconocido" else None,
            confianza=0.9 if self.estado == "reconocido" else 0.2,
            cobertura=0.95,
            cobertura_por_grupo={"pose": 1.0},
            motivo=None if self.estado == "reconocido" else "confianza_baja",
            version_modelo="v1",
        )


def _crear_paquete_minimo(directorio: Path, vocabulario=("hola", "adios")) -> Path:
    directorio.mkdir(parents=True, exist_ok=True)
    (directorio / "metadata.json").write_text(
        json.dumps({"modelo": "modelo.tflite", "vocabulario": list(vocabulario)}),
        encoding="utf-8",
    )
    (directorio / "modelo.tflite").write_bytes(b"modelo-falso")
    return directorio


def test_descubrir_videos_y_leer_etiquetas(tmp_path: Path):
    (tmp_path / "B.mp4").write_bytes(b"")
    (tmp_path / "a.MP4").write_bytes(b"")
    (tmp_path / "notas.txt").write_text("x", encoding="utf-8")
    assert [p.name for p in descubrir_videos(tmp_path)] == ["a.MP4", "B.mp4"]

    (tmp_path / "etiquetas.csv").write_text(
        "video,etiqueta\nB.mp4,hola\na,fresco\n", encoding="utf-8"
    )
    etiquetas = leer_etiquetas(tmp_path / "etiquetas.csv")
    assert etiquetas["b.mp4"] == "hola"
    assert etiquetas["a"] == "fresco"
    assert leer_etiquetas(tmp_path / "no_existe.csv") == {}


def test_procesar_video_sin_paquete_prepara_keyframes(tmp_path: Path):
    video = tmp_path / "FRESCO A.mp4"
    video.write_bytes(b"video-falso")
    salida = tmp_path / "salida"
    llamadas: list[dict] = []

    resultado = procesar_video_externo(
        video,
        etiqueta="fresco",
        paquete=tmp_path / "no-existe-paquete",
        salida=salida,
        sample_id="vb_900001",
        config_dataset=CONFIG_DATASET,
        constructor_dataset=_crear_builder_falso(llamadas),
    )

    assert resultado["preparacion"]["estado"] == "preparado"
    assert resultado["preparacion"]["frames"] == 12
    keypoints = Path(resultado["preparacion"]["keypoints_path"])
    assert keypoints.is_file()
    assert resultado["inferencia"]["estado"] == "omitida"
    assert "paquete_no_encontrado" in resultado["inferencia"]["motivo"]
    assert resultado["etiqueta_en_vocabulario"] is None
    assert resultado["acierto"] is None

    assert len(llamadas) == 1
    assert llamadas[0]["subsets"] == ["lexical_level"]
    assert llamadas[0]["sample_ids"] == ["vb_900001"]
    assert llamadas[0]["strategies"] == ["uniform"]
    manifiesto = Path(llamadas[0]["dataset_root"]) / MANIFEST_RELATIVO
    with manifiesto.open("r", encoding="utf-8", newline="") as manejador:
        fila = next(csv.DictReader(manejador))
    assert fila["sample_id"] == "vb_900001"
    assert fila["label_clean"] == "fresco"
    assert Path(fila["video_path"]).name == "FRESCO A.mp4"


def test_procesar_video_sin_modelo_tflite_omite_inferencia(tmp_path: Path):
    video = tmp_path / "hola.mp4"
    video.write_bytes(b"video-falso")
    paquete = tmp_path / "paquete"
    paquete.mkdir()
    (paquete / "metadata.json").write_text(
        json.dumps({"modelo": "modelo.tflite", "vocabulario": ["hola"]}),
        encoding="utf-8",
    )

    resultado = procesar_video_externo(
        video,
        etiqueta="hola",
        paquete=paquete,
        salida=tmp_path / "salida",
        config_dataset=CONFIG_DATASET,
        constructor_dataset=_crear_builder_falso(),
    )

    assert resultado["preparacion"]["estado"] == "preparado"
    assert resultado["etiqueta_en_vocabulario"] is True
    assert resultado["inferencia"]["estado"] == "omitida"
    assert "modelo_tflite_ausente" in resultado["inferencia"]["motivo"]
    assert resultado["acierto"] is None


def test_procesar_video_con_paquete_marca_acierto(tmp_path: Path):
    video = tmp_path / "hola.mp4"
    video.write_bytes(b"video-falso")
    paquete = _crear_paquete_minimo(tmp_path / "paquete")

    resultado = procesar_video_externo(
        video,
        etiqueta="hola",
        paquete=paquete,
        salida=tmp_path / "salida",
        config_dataset=CONFIG_DATASET,
        constructor_dataset=_crear_builder_falso(),
        creador_clasificador=lambda _ruta, _config: ClasificadorFalso("hola"),
    )

    assert resultado["inferencia"]["estado"] == "reconocido"
    assert resultado["inferencia"]["glosa"] == "hola"
    assert resultado["etiqueta_en_vocabulario"] is True
    assert resultado["acierto"] is True


def test_etiqueta_fuera_de_vocabulario_no_cuenta_como_acierto(tmp_path: Path):
    video = tmp_path / "FRESCO A.mp4"
    video.write_bytes(b"video-falso")
    paquete = _crear_paquete_minimo(tmp_path / "paquete")

    resultado = procesar_video_externo(
        video,
        etiqueta="fresco",
        paquete=paquete,
        salida=tmp_path / "salida",
        config_dataset=CONFIG_DATASET,
        constructor_dataset=_crear_builder_falso(),
        creador_clasificador=lambda _ruta, _config: ClasificadorFalso("hola"),
    )

    assert resultado["etiqueta_en_vocabulario"] is False
    assert resultado["inferencia"]["estado"] == "reconocido"
    assert resultado["inferencia"]["glosa"] == "hola"
    assert resultado["acierto"] is None


def test_lote_lee_etiquetas_csv_y_omite_paquete(tmp_path: Path):
    directorio = tmp_path / "test_videos"
    directorio.mkdir()
    (directorio / "uno.mp4").write_bytes(b"")
    (directorio / "dos.mp4").write_bytes(b"")
    (directorio / "etiquetas.csv").write_text(
        "video,etiqueta\nuno.mp4,hola\ndos,adios\n", encoding="utf-8"
    )

    resumen = procesar_videos_externos(
        directorio_videos=directorio,
        paquete=tmp_path / "sin-paquete",
        salida=tmp_path / "salida",
        config_dataset=CONFIG_DATASET,
        constructor_dataset=_crear_builder_falso(),
    )

    assert resumen["total"] == 2
    assert resumen["preparados"] == 2
    assert resumen["inferencias_omitidas"] == 2
    assert [item["etiqueta_esperada"] for item in resumen["resultados"]] == [
        "adios",
        "hola",
    ]


def test_lote_con_etiqueta_explicita_falla(tmp_path: Path):
    directorio = tmp_path / "test_videos"
    directorio.mkdir()
    (directorio / "uno.mp4").write_bytes(b"")
    (directorio / "dos.mp4").write_bytes(b"")
    with pytest.raises(ErrorClasificacion):
        procesar_videos_externos(
            directorio_videos=directorio,
            etiqueta="hola",
            salida=tmp_path / "salida",
            config_dataset=CONFIG_DATASET,
            constructor_dataset=_crear_builder_falso(),
        )


def test_recorte_por_inicio_y_fin_genera_segmento(tmp_path: Path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    video = tmp_path / "largo.mp4"
    escritor = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48)
    )
    assert escritor.isOpened()
    for indice in range(40):
        cuadro = np.full((48, 64, 3), indice * 5 % 255, dtype=np.uint8)
        escritor.write(cuadro)
    escritor.release()

    from vision_pipeline.clasificacion.video_externo import _recortar_video

    recorte = _recortar_video(video, tmp_path / "recorte.mp4", 1.0, 2.0)
    captura = cv2.VideoCapture(str(recorte))
    try:
        frames = int(captura.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        captura.release()
    assert 8 <= frames <= 12
    with pytest.raises(ErrorClasificacion):
        _recortar_video(video, tmp_path / "malo.mp4", 2.0, 1.0)


def test_parser_acepta_probar_video():
    parser = construir_parser()
    args = parser.parse_args(["probar-video", "--video", "hola.mp4", "--etiqueta", "hola"])
    assert args.video == "hola.mp4"
    assert args.etiqueta == "hola"
    assert args.estrategia == "uniform"
