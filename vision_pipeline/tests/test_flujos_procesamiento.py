"""Pruebas de probabilidades de inferencia y del flujo de procesamiento."""

from __future__ import annotations

import ast
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from clasificacion_helpers import (
    CONFIG,
    InterpreteFalso,
    crear_paquete_sintetico,
    crear_secuencia,
)
from vision_pipeline.clasificacion.inferencia import ClasificadorLocal
from vision_pipeline.flujos import flujo_procesamiento
from vision_pipeline.flujos.comun import ErrorProcesamiento


def _clasificador(
    tmp_path,
    *,
    vocabulario: list[str],
    salida: list[float] | None = None,
    umbral_confianza: float = 0.6,
):
    paquete = crear_paquete_sintetico(
        tmp_path / "paquete",
        vocabulario=vocabulario,
        umbral_confianza=umbral_confianza,
    )
    interprete = InterpreteFalso(
        vocabulario=vocabulario,
        salida=np.asarray([salida], dtype=np.float32) if salida else None,
    )
    return ClasificadorLocal(
        paquete,
        config=CONFIG,
        fabrica_interprete=lambda _ruta: interprete,
    )


def test_inferencia_expone_confianza_y_probabilidades_completas(tmp_path):
    clasificador = _clasificador(
        tmp_path,
        vocabulario=["A", "B", "C"],
        salida=[0.7, 0.2, 0.1],
    )
    resultado, probabilidades = clasificador.clasificar_detallado(
        crear_secuencia(12, nombre="seq-p")
    )
    assert resultado.estado == "reconocido"
    assert resultado.glosa == "A"
    assert resultado.confianza == pytest.approx(0.7, abs=1e-5)
    assert probabilidades is not None
    assert set(probabilidades) == {"A", "B", "C"}
    assert sum(probabilidades.values()) == pytest.approx(1.0, abs=1e-5)
    assert probabilidades["A"] == pytest.approx(0.7, abs=1e-5)

    # clasificar() conserva el contrato 006 (solo Resultado).
    simple = clasificador.clasificar(crear_secuencia(12, nombre="seq-p"))
    assert simple == resultado


def test_inferencia_indeterminada_por_confianza_conserva_probabilidades(tmp_path):
    clasificador = _clasificador(
        tmp_path,
        vocabulario=["A", "B", "C"],
        salida=[0.4, 0.35, 0.25],
        umbral_confianza=0.6,
    )
    resultado, probabilidades = clasificador.clasificar_detallado(
        crear_secuencia(12, nombre="seq-baja")
    )
    assert resultado.estado == "indeterminado"
    assert resultado.glosa is None
    assert resultado.motivo
    assert probabilidades is not None
    assert set(probabilidades) == {"A", "B", "C"}
    assert resultado.confianza == pytest.approx(0.4, abs=1e-5)


def test_inferencia_invalida_no_expone_probabilidades(tmp_path):
    clasificador = _clasificador(tmp_path, vocabulario=["A", "B"])
    secuencia_vacia = crear_secuencia(3, nombre="corta")
    resultado, probabilidades = clasificador.clasificar_detallado(secuencia_vacia)
    assert resultado.estado == "invalido"
    assert probabilidades is None


@pytest.mark.parametrize(
    ("metadatos", "mensaje"),
    [
        ({}, "flujo_entrenamiento requerido"),
        (
            {"flujo_entrenamiento": {"muestreo": {"estrategia": "uniform"}}},
            "no declara estrategia_muestreo",
        ),
        (
            {
                "flujo_entrenamiento": {"muestreo": {"estrategia": "fantasma"}},
                "estrategia_muestreo": "fantasma",
                "version_esquema_flujo": "flujos.entrenamiento/9.0",
            },
            "estrategia_muestreo desconocida",
        ),
        (
            {
                "flujo_entrenamiento": {"muestreo": {"estrategia": "uniform"}},
                "estrategia_muestreo": "uniform",
                "version_esquema_flujo": "flujos.entrenamiento/9.0",
            },
            "version_esquema_flujo incompatible",
        ),
    ],
)
def test_paquete_incompatible_se_rechaza_antes_de_reconstruir_config(
    monkeypatch, tmp_path, metadatos, mensaje
):
    import vision_pipeline.clasificacion.inferencia as inferencia

    monkeypatch.setattr(
        inferencia,
        "validar_paquete",
        lambda _ruta: SimpleNamespace(metadatos=metadatos),
    )
    with pytest.raises(ErrorProcesamiento, match=mensaje):
        flujo_procesamiento.validar_paquete_procesamiento(tmp_path / "paquete")


def test_paquete_corrupto_se_expone_como_error_de_procesamiento(monkeypatch, tmp_path):
    import vision_pipeline.clasificacion.inferencia as inferencia
    from vision_pipeline.clasificacion.datos import ErrorClasificacion

    monkeypatch.setattr(
        inferencia,
        "validar_paquete",
        lambda _ruta: (_ for _ in ()).throw(ErrorClasificacion("hash incorrecto")),
    )
    with pytest.raises(ErrorProcesamiento, match="Paquete inválido.*hash incorrecto"):
        flujo_procesamiento.validar_paquete_procesamiento(tmp_path / "paquete")


def _metadatos_paquete_de_flujo_validos():
    from vision_pipeline.clasificacion.datos import cargar_configuracion
    from vision_pipeline.dataset.config import load_dataset_config
    from vision_pipeline.flujos.comun import (
        ESQUEMA_FLUJO_ENTRENAMIENTO,
        construir_filtros,
        construir_normalizacion,
        construir_preprocesamiento,
    )

    raiz = Path(__file__).resolve().parents[1]
    config_dataset = load_dataset_config(raiz / "config" / "dataset.json")
    config_clasificacion = cargar_configuracion()
    flujo = {
        "muestreo": {"estrategia": "uniform"},
        "filtros": construir_filtros(config_dataset),
        "preprocesamiento": construir_preprocesamiento(config_dataset),
        "normalizacion": construir_normalizacion(config_clasificacion),
    }
    return {
        "version_esquema_flujo": ESQUEMA_FLUJO_ENTRENAMIENTO,
        "estrategia_muestreo": "uniform",
        "flujo_entrenamiento": flujo,
    }


def _validar_metadatos_flujo(monkeypatch, metadatos):
    import vision_pipeline.clasificacion.inferencia as inferencia

    monkeypatch.setattr(
        inferencia,
        "validar_paquete",
        lambda _ruta: SimpleNamespace(metadatos=metadatos),
    )
    return flujo_procesamiento.validar_paquete_procesamiento("paquete-sintetico")


def test_paquete_valido_reconstruye_preparacion_y_normalizacion(monkeypatch):
    metadatos = _metadatos_paquete_de_flujo_validos()
    contexto = _validar_metadatos_flujo(monkeypatch, metadatos)
    flujo = metadatos["flujo_entrenamiento"]
    assert contexto["estrategia_muestreo"] == flujo["muestreo"]["estrategia"]
    assert contexto["preprocesamiento"] == flujo["preprocesamiento"]
    assert contexto["hash_preprocesamiento"] == flujo["preprocesamiento"][
        "hash_preprocesamiento"
    ]
    assert contexto["normalizacion"] == flujo["normalizacion"]
    assert contexto["version_normalizacion"] == flujo["normalizacion"][
        "version_normalizacion"
    ]


def test_paquete_con_hash_preprocesamiento_alterado_se_rechaza(monkeypatch):
    metadatos = copy.deepcopy(_metadatos_paquete_de_flujo_validos())
    metadatos["flujo_entrenamiento"]["preprocesamiento"][
        "hash_preprocesamiento"
    ] = "f" * 64
    with pytest.raises(ErrorProcesamiento, match="hash_preprocesamiento incompatible"):
        _validar_metadatos_flujo(monkeypatch, metadatos)


def test_paquete_con_version_de_normalizacion_desconocida_se_rechaza(monkeypatch):
    metadatos = copy.deepcopy(_metadatos_paquete_de_flujo_validos())
    metadatos["flujo_entrenamiento"]["normalizacion"][
        "version_normalizacion"
    ] = "hombros-v999"
    with pytest.raises(ErrorProcesamiento, match="version_normalizacion incompatible"):
        _validar_metadatos_flujo(monkeypatch, metadatos)


def _contexto_procesamiento():
    validado = SimpleNamespace(
        paquete=SimpleNamespace(version_modelo="modelo-prueba", hash_paquete="hash-prueba"),
        ruta_paquete=Path("paquete-prueba"),
    )
    return {
        "validado": validado,
        "estrategia_muestreo": "quality",
        "hash_preprocesamiento": "prepro-prueba",
        "version_normalizacion": "1.0",
    }


def test_resultado_conserva_trazabilidad_y_configuracion_del_paquete():
    resultado = flujo_procesamiento._resultado_base(
        _contexto_procesamiento(),
        solicitud_id="solicitud-1",
        secuencia_id="video:prueba",
        origen={"tipo": "video", "fuente": "ejemplo.mp4"},
        estado="indeterminado",
        motivo="confianza_baja",
        ventana_stream_s=None,
        confianza=0.42,
        probabilidades={"A": 0.42, "B": 0.58},
    )
    assert resultado["solicitud_id"] == "solicitud-1"
    assert resultado["secuencia_id"] == "video:prueba"
    assert resultado["origen"]["fuente"] == "ejemplo.mp4"
    assert resultado["version_modelo"] == "modelo-prueba"
    assert resultado["hash_paquete"] == "hash-prueba"
    assert resultado["glosa"] is None
    assert resultado["probabilidades"] == {"A": 0.42, "B": 0.58}
    assert resultado["configuracion_procesamiento"] == {
        "estrategia_muestreo": "quality",
        "hash_preprocesamiento": "prepro-prueba",
        "version_normalizacion": "1.0",
        "ventana_stream_s": None,
    }


def test_revision_de_diez_resultados_confirma_trazabilidad_completa():
    resultados = []
    for indice in range(10):
        reconocido = indice % 2 == 0
        resultados.append(
            flujo_procesamiento._resultado_base(
                _contexto_procesamiento(),
                solicitud_id=f"solicitud-{indice}",
                secuencia_id=f"video:secuencia-{indice}",
                origen={
                    "tipo": "video",
                    "fuente": f"video-sintetico-{indice}.mp4",
                },
                estado="reconocido" if reconocido else "indeterminado",
                motivo=None if reconocido else "confianza_baja",
                ventana_stream_s=None,
                glosa="A" if reconocido else None,
                confianza=0.8 if reconocido else 0.4,
                probabilidades={"A": 0.8, "B": 0.2},
            )
        )

    assert len(resultados) == 10
    for resultado in resultados:
        assert resultado["glosa"] or resultado["motivo"]
        assert resultado["origen"]["fuente"]
        assert resultado["version_modelo"] == "modelo-prueba"
        assert resultado["hash_paquete"] == "hash-prueba"
        assert resultado["configuracion_procesamiento"] == {
            "estrategia_muestreo": "quality",
            "hash_preprocesamiento": "prepro-prueba",
            "version_normalizacion": "1.0",
            "ventana_stream_s": None,
        }


def test_integracion_stream_audita_diez_resultados_trazables(monkeypatch, tmp_path):
    cuadros = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(20)]

    class CapturaFalsa:
        def __init__(self):
            self.indice = 0

        def isOpened(self):
            return True

        def get(self, _propiedad):
            return 2.0

        def read(self):
            if self.indice >= len(cuadros):
                return False, None
            cuadro = cuadros[self.indice]
            self.indice += 1
            return True, cuadro

        def release(self):
            return None

    cv2_falso = SimpleNamespace(
        CAP_PROP_FPS=5,
        VideoCapture=lambda _fuente: CapturaFalsa(),
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2_falso)
    monkeypatch.setattr(
        flujo_procesamiento,
        "cargar_config_flujo_procesamiento",
        lambda _ruta: SimpleNamespace(
            stream=SimpleNamespace(ventana_s=1.0),
            salida=SimpleNamespace(directorio=str(tmp_path / "salida")),
        ),
    )
    monkeypatch.setattr(
        flujo_procesamiento,
        "validar_paquete_procesamiento",
        lambda _ruta: _contexto_procesamiento(),
    )
    trabajo = tmp_path / "trabajo-diez-ventanas"

    def crear_trabajo(*_args, **_kwargs):
        trabajo.mkdir()
        return trabajo

    monkeypatch.setattr(flujo_procesamiento, "_directorio_trabajo", crear_trabajo)
    monkeypatch.setattr(flujo_procesamiento, "_escribir_ventana", lambda *_args: None)

    def procesar_ventana(contexto, _video, **opciones):
        indice = int(opciones["secuencia_id"].split(":")[-1])
        reconocido = indice % 2 == 0
        return flujo_procesamiento._resultado_base(
            contexto,
            solicitud_id=opciones["solicitud_id"],
            secuencia_id=opciones["secuencia_id"],
            origen=opciones["origen"],
            estado="reconocido" if reconocido else "indeterminado",
            motivo=None if reconocido else "confianza_baja",
            ventana_stream_s=opciones["ventana_stream_s"],
            glosa="A" if reconocido else None,
            confianza=0.8 if reconocido else 0.4,
            probabilidades={"A": 0.8, "B": 0.2},
        )

    monkeypatch.setattr(
        flujo_procesamiento,
        "_procesar_video_en_directorio",
        procesar_ventana,
    )
    ventanas = flujo_procesamiento.procesar_stream(
        tmp_path / "paquete",
        "fuente-sintetica",
        base_dir=tmp_path,
        max_ventanas=10,
        solicitud_id="solicitud-diez",
    )

    assert len(ventanas) == 10
    for indice, ventana in enumerate(ventanas):
        resultado = ventana["resultado"]
        assert ventana["indice_ventana"] == indice
        assert ventana["completa"] is True
        assert resultado["solicitud_id"] == "solicitud-diez"
        assert resultado["origen"]["fuente"] == "fuente-sintetica"
        assert resultado["version_modelo"] == "modelo-prueba"
        assert resultado["hash_paquete"] == "hash-prueba"
        assert resultado["configuracion_procesamiento"] == {
            "estrategia_muestreo": "quality",
            "hash_preprocesamiento": "prepro-prueba",
            "version_normalizacion": "1.0",
            "ventana_stream_s": 1.0,
        }
        if indice % 2 == 0:
            assert resultado["glosa"] == "A"
            assert resultado["motivo"] is None
        else:
            assert resultado["glosa"] is None
            assert resultado["motivo"] == "confianza_baja"


def test_video_externo_aplica_muestreo_del_paquete_y_devuelve_probabilidades(
    monkeypatch, tmp_path
):
    import vision_pipeline.clasificacion.importacion as importacion

    contexto = _contexto_procesamiento()
    contexto["dataset_config"] = object()
    contexto["clasificacion_config"] = {"normalizacion": {"version": "1.0"}}
    llamadas = []

    class ConstructorDataset:
        def __init__(self, _config):
            pass

        def build(self, **opciones):
            llamadas.append(opciones)
            Path(opciones["output_root"]).mkdir(parents=True, exist_ok=True)
            ruta = Path(opciones["output_root"]) / "keypoints.json"
            ruta.write_text("{}", encoding="utf-8")
            entrada = SimpleNamespace(
                sample_id="vb_900001",
                variant="quality",
                status="ok",
                keypoints_path="keypoints.json",
            )
            return SimpleNamespace(entries=[entrada])

    secuencia = SimpleNamespace(secuencia_id="")
    monkeypatch.setattr(
        importacion,
        "cargar_secuencia_suelta",
        lambda *_args: secuencia,
    )
    monkeypatch.setattr(
        flujo_procesamiento,
        "_preparar_entrada_video",
        lambda *_args, **_kwargs: None,
    )

    class ResultadoFalso:
        def model_dump(self):
            return {
                "estado": "reconocido",
                "glosa": "A",
                "confianza": 0.8,
                "cobertura": 0.9,
                "cobertura_por_grupo": {"pose": 0.9},
                "motivo": None,
            }

    clasificador = SimpleNamespace(
        clasificar_detallado=lambda _secuencia: (
            ResultadoFalso(), {"A": 0.8, "B": 0.2}
        )
    )
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video-sintetico")
    resultado = flujo_procesamiento._procesar_video_en_directorio(
        contexto,
        video,
        solicitud_id="solicitud-video",
        secuencia_id="video:video",
        origen={"tipo": "video", "fuente": str(video)},
        ventana_stream_s=None,
        directorio_trabajo=tmp_path / "trabajo-video",
        constructor_dataset=ConstructorDataset,
        creador_clasificador=lambda *_args: clasificador,
    )
    assert llamadas[0]["strategies"] == ["quality"]
    assert resultado["estado"] == "reconocido"
    assert resultado["glosa"] == "A"
    assert resultado["confianza"] == pytest.approx(0.8)
    assert resultado["probabilidades"] == {"A": 0.8, "B": 0.2}
    assert resultado["configuracion_procesamiento"]["hash_preprocesamiento"] == "prepro-prueba"


def test_video_externo_sin_secuencia_muestreada_es_indeterminado(monkeypatch, tmp_path):
    contexto = _contexto_procesamiento()
    contexto["dataset_config"] = object()
    llamadas = []

    class ConstructorDataset:
        def __init__(self, _config):
            pass

        def build(self, **opciones):
            llamadas.append(opciones)
            return SimpleNamespace(entries=[])

    monkeypatch.setattr(
        flujo_procesamiento,
        "_preparar_entrada_video",
        lambda *_args, **_kwargs: None,
    )
    resultado = flujo_procesamiento._procesar_video_en_directorio(
        contexto,
        tmp_path / "video.mp4",
        solicitud_id="solicitud-sin-frames",
        secuencia_id="video:sin-frames",
        origen={"tipo": "video", "fuente": "video.mp4"},
        ventana_stream_s=None,
        directorio_trabajo=tmp_path / "trabajo-sin-frames",
        constructor_dataset=ConstructorDataset,
        creador_clasificador=lambda *_args: pytest.fail("no debe invocar el modelo"),
    )
    assert llamadas[0]["strategies"] == ["quality"]
    assert resultado["estado"] == "indeterminado"
    assert resultado["glosa"] is None
    assert resultado["motivo"]
    assert resultado["probabilidades"] is None


def test_stream_emite_ventana_incompleta_con_motivo_y_limite(monkeypatch, tmp_path):
    cuadros = [np.zeros((3, 3, 3), dtype=np.uint8) for _ in range(3)]

    class CapturaFalsa:
        def __init__(self):
            self.restantes = iter(cuadros)
            self.liberada = False

        def isOpened(self):
            return True

        def get(self, _propiedad):
            return 2.0

        def read(self):
            cuadro = next(self.restantes, None)
            return (cuadro is not None, cuadro)

        def release(self):
            self.liberada = True

    captura = CapturaFalsa()
    cv2_falso = SimpleNamespace(CAP_PROP_FPS=5, VideoCapture=lambda _fuente: captura)
    monkeypatch.setitem(sys.modules, "cv2", cv2_falso)
    monkeypatch.setattr(
        flujo_procesamiento,
        "cargar_config_flujo_procesamiento",
        lambda _ruta: SimpleNamespace(
            stream=SimpleNamespace(ventana_s=1.0),
            salida=SimpleNamespace(directorio=str(tmp_path / "salida")),
        ),
    )
    monkeypatch.setattr(
        flujo_procesamiento,
        "validar_paquete_procesamiento",
        lambda _ruta: _contexto_procesamiento(),
    )
    trabajo = tmp_path / "trabajo"
    trabajo.mkdir()
    monkeypatch.setattr(
        flujo_procesamiento,
        "_directorio_trabajo",
        lambda *_args, **_kwargs: trabajo,
    )
    monkeypatch.setattr(flujo_procesamiento, "_escribir_ventana", lambda *_args: None)
    monkeypatch.setattr(
        flujo_procesamiento,
        "_procesar_video_en_directorio",
        lambda _contexto, _video, **kw: flujo_procesamiento._resultado_base(
            _contexto,
            solicitud_id=kw["solicitud_id"],
            secuencia_id=kw["secuencia_id"],
            origen=kw["origen"],
            estado="reconocido",
            motivo=None,
            ventana_stream_s=kw["ventana_stream_s"],
            glosa="A",
        ),
    )

    ventanas = flujo_procesamiento.procesar_stream(
        tmp_path / "paquete", "archivo-simulado", base_dir=tmp_path, max_ventanas=2
    )
    assert len(ventanas) == 2
    assert ventanas[0]["completa"] is True
    assert ventanas[0]["resultado"]["configuracion_procesamiento"]["estrategia_muestreo"] == "quality"
    assert ventanas[1]["completa"] is False
    assert ventanas[1]["resultado"]["estado"] == "indeterminado"
    assert "ventana_incompleta" in ventanas[1]["resultado"]["motivo"]
    assert ventanas[1]["resultado"]["glosa"] is None
    assert captura.liberada is True


def test_stream_no_deja_trabajo_temporal_si_la_fuente_no_abre(monkeypatch, tmp_path):
    monkeypatch.setattr(
        flujo_procesamiento,
        "cargar_config_flujo_procesamiento",
        lambda _ruta: SimpleNamespace(
            stream=SimpleNamespace(ventana_s=1.0),
            salida=SimpleNamespace(directorio=str(tmp_path / "salida")),
        ),
    )
    monkeypatch.setattr(
        flujo_procesamiento,
        "validar_paquete_procesamiento",
        lambda _ruta: _contexto_procesamiento(),
    )
    trabajo = tmp_path / "trabajo-incompleto"

    def crear_trabajo(*_args, **_kwargs):
        trabajo.mkdir()
        return trabajo

    monkeypatch.setattr(flujo_procesamiento, "_directorio_trabajo", crear_trabajo)
    monkeypatch.setattr(
        flujo_procesamiento,
        "_abrir_stream",
        lambda _fuente: (_ for _ in ()).throw(ErrorProcesamiento("stream cerrado")),
    )
    with pytest.raises(ErrorProcesamiento, match="stream cerrado"):
        flujo_procesamiento.procesar_stream(
            tmp_path / "paquete", "sin-fuente", base_dir=tmp_path
        )
    assert not trabajo.exists()


def test_ruta_de_procesamiento_no_importa_dependencias_de_graficos():
    raiz = Path(__file__).resolve().parents[1] / "src" / "vision_pipeline"
    rutas = [
        raiz / "flujos" / "flujo_procesamiento.py",
        raiz / "flujos" / "comun.py",
        raiz / "clasificacion" / "inferencia.py",
    ]
    for ruta in rutas:
        arbol = ast.parse(ruta.read_text(encoding="utf-8"), filename=str(ruta))
        importaciones = []
        for nodo in ast.walk(arbol):
            if isinstance(nodo, ast.Import):
                importaciones.extend(alias.name for alias in nodo.names)
            elif isinstance(nodo, ast.ImportFrom) and nodo.module:
                importaciones.append(nodo.module)
        assert not any(
            nombre == "sklearn"
            or nombre.startswith("sklearn.")
            or nombre == "matplotlib"
            or nombre.startswith("matplotlib.")
            for nombre in importaciones
        ), f"{ruta} importa dependencias de gráficos en la ruta de inferencia"




