from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from vision_pipeline.etapas import inferencia
from vision_pipeline.etapas.configuracion import cargar_config_etapas


def test_inferencia_valida_paquete_procesa_video_y_registra_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raiz = tmp_path / "proyecto"
    raiz.mkdir()
    paquete = raiz / "out" / "entrenamiento" / "paquete"
    paquete.mkdir(parents=True)
    video = raiz / "video.mp4"
    video.write_bytes(b"video")
    temporal = raiz / "out" / ".inferencia.tmp"
    temporal.mkdir(parents=True)

    config = cargar_config_etapas(Path(__file__).parents[1] / "config" / "etapas.json")

    class ContextoFalso:
        def __init__(self):
            self.base_dir = raiz
            self.base_manifest = raiz
            self.salida = raiz / "out" / "inferencia"
            self.temporal = temporal
            self.rutas = SimpleNamespace(inferencia_entrada=raiz / "out" / "entrenamiento")
            self.manifest: dict = {}
            self.entradas: list[tuple[Path, str]] = []

        def entrada(self, ruta, kind, **_kwargs):
            self.entradas.append((Path(ruta), kind))

        def completar(self, *, rutas_salida, rendimiento=None):
            return {
                "stage": "inferencia",
                "outputs": rutas_salida,
                "rendimiento": rendimiento,
                "inputs": self.entradas,
            }

    contexto = ContextoFalso()

    class Transaccion:
        def __enter__(self):
            return contexto

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(inferencia, "transaccion_etapa", lambda *_a, **_k: Transaccion())
    monkeypatch.setattr(
        inferencia,
        "validar_manifest_etapa_anterior",
        lambda *_a, **_k: {
            "stage": "entrenamiento",
            "outputs": [{"kind": "paquete", "path": "out/entrenamiento/paquete"}],
        },
    )
    llamadas = []
    monkeypatch.setattr(
        "vision_pipeline.clasificacion.video_externo.procesar_videos_externos",
        lambda **kwargs: llamadas.append(kwargs)
        or {"resultados": [{"inferencia": {"estado": "reconocido"}}]},
    )

    resultado = inferencia.ejecutar_inferencia(
        config, base_dir=raiz, videos=[video]
    )

    assert resultado["stage"] == "inferencia"
    assert resultado["rendimiento"]["unidad"] == "video"
    assert len(resultado["outputs"]) == 1
    assert llamadas[0]["paquete"] == paquete
    assert llamadas[0]["video"] == video
    assert (temporal / "resultados.json").is_file()


def test_inferencia_rechaza_video_ausente_antes_de_iniciar_procesamiento(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = cargar_config_etapas(Path(__file__).parents[1] / "config" / "etapas.json")
    raiz = tmp_path / "proyecto"
    raiz.mkdir()
    temporal = raiz / "temporal"
    temporal.mkdir()
    paquete = raiz / "entrenamiento" / "paquete"
    paquete.mkdir(parents=True)

    class ContextoFalso:
        def __init__(self):
            self.base_dir = raiz
            self.base_manifest = raiz
            self.temporal = temporal
            self.rutas = SimpleNamespace(inferencia_entrada=raiz / "entrenamiento")
            self.manifest: dict = {}

        def entrada(self, *_args, **_kwargs):
            pytest.fail("no debe registrar entradas antes de validar videos")

    class Transaccion:
        def __enter__(self):
            return ContextoFalso()

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(inferencia, "transaccion_etapa", lambda *_a, **_k: Transaccion())
    monkeypatch.setattr(
        inferencia,
        "validar_manifest_etapa_anterior",
        lambda *_a, **_k: {
            "outputs": [{"kind": "paquete", "path": "entrenamiento/paquete"}]
        },
    )
    with pytest.raises(Exception, match="No existe el video externo"):
        inferencia.ejecutar_inferencia(config, base_dir=raiz, videos=[raiz / "faltante.mp4"])


def test_inferencia_calcula_percentil_por_video_y_registra_condiciones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raiz = tmp_path / "proyecto"
    raiz.mkdir()
    paquete = raiz / "out" / "entrenamiento" / "paquete"
    paquete.mkdir(parents=True)
    videos = [raiz / "uno.mp4", raiz / "dos.mp4"]
    for video in videos:
        video.write_bytes(b"video")
    temporal = raiz / "out" / ".inferencia.tmp"
    temporal.mkdir(parents=True)
    config = cargar_config_etapas(Path(__file__).parents[1] / "config" / "etapas.json")

    class ContextoFalso:
        base_dir = raiz
        base_manifest = raiz
        salida = raiz / "out" / "inferencia"
        rutas = SimpleNamespace(inferencia_entrada=raiz / "out" / "entrenamiento")
        manifest: dict = {}

        def __init__(self):
            self.temporal = temporal

        def entrada(self, *_args, **_kwargs):
            pass

        def completar(self, *, rutas_salida, rendimiento=None):
            return {"rendimiento": rendimiento, "outputs": rutas_salida}

    contexto = ContextoFalso()

    class Transaccion:
        def __enter__(self):
            return contexto

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(inferencia, "transaccion_etapa", lambda *_a, **_k: Transaccion())
    monkeypatch.setattr(
        inferencia,
        "validar_manifest_etapa_anterior",
        lambda *_a, **_k: {
            "stage": "entrenamiento",
            "outputs": [{"kind": "paquete", "path": "out/entrenamiento/paquete"}],
        },
    )
    monkeypatch.setattr(
        "vision_pipeline.clasificacion.video_externo.procesar_videos_externos",
        lambda **_kwargs: {"resultados": []},
    )
    tiempos = iter([0.0, 1.0, 1.1, 3.0, 3.4, 4.0])
    monkeypatch.setattr(inferencia.time, "perf_counter", lambda: next(tiempos))

    resultado = inferencia.ejecutar_inferencia(config, base_dir=raiz, videos=videos)

    assert resultado["rendimiento"]["latencia_ms_media"] == pytest.approx(250.0)
    assert resultado["rendimiento"]["latencia_ms_p95"] == pytest.approx(385.0)
    assert resultado["rendimiento"]["tasa_unidad_s"] == pytest.approx(0.5)
    assert resultado["rendimiento"]["condiciones"]["equipo"]
    assert resultado["rendimiento"]["condiciones"]["sistema_operativo"]


def test_inferencia_propaga_manifest_de_entrenamiento_invalido_sin_procesar_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raiz = tmp_path / "proyecto"
    raiz.mkdir()
    video = raiz / "video.mp4"
    video.write_bytes(b"video corrupto")
    temporal = raiz / "temporal"
    temporal.mkdir()
    config = cargar_config_etapas(Path(__file__).parents[1] / "config" / "etapas.json")

    class ContextoFalso:
        base_dir = raiz
        base_manifest = raiz
        rutas = SimpleNamespace(inferencia_entrada=raiz / "entrenamiento")
        manifest: dict = {}

        def __init__(self):
            self.temporal = temporal

    class Transaccion:
        def __enter__(self):
            return ContextoFalso()

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(inferencia, "transaccion_etapa", lambda *_a, **_k: Transaccion())

    def manifest_invalido(*_args, **_kwargs):
        raise inferencia.ErrorEtapa("manifest de entrenamiento incompleto", codigo="estado_no_completado")

    monkeypatch.setattr(inferencia, "validar_manifest_etapa_anterior", manifest_invalido)
    with pytest.raises(inferencia.ErrorEtapa, match="manifest de entrenamiento incompleto"):
        inferencia.ejecutar_inferencia(config, base_dir=raiz, videos=[video])
