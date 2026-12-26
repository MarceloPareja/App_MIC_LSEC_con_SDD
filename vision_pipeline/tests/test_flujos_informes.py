"""Pruebas de informes Markdown, gráficos, plantilla, guía y privacidad."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from vision_pipeline.flujos.comun import (
    ErrorConfiguracion,
    ruta_ignorada_por_git,
    validar_ruta_salida,
)
from vision_pipeline.flujos.graficos import NOMBRES_GRAFICOS, generar_graficos
from vision_pipeline.flujos.informes import (
    SECCIONES_OBLIGATORIAS,
    construir_markdown,
    crear_directorio_ejecucion,
    escribir_ejecucion,
)

RAIZ_REPO = Path(__file__).resolve().parents[2]


def _informe_falso() -> dict[str, Any]:
    return {
        "hash_paquete": "1234567890abcdef",
        "vocabulario": ["A", "B"],
        "metricas": {
            "accuracy": 0.5,
            "macro": {"precision": 0.5, "recall": 0.5, "f1": 0.5},
            "ponderado": {"precision": 0.5, "recall": 0.5, "f1": 0.5},
            "por_clase": {
                "A": {"precision": 0.5, "recall": 0.5, "f1": 0.5, "soporte": 2},
                "B": {"precision": 0.5, "recall": 0.5, "f1": 0.5, "soporte": 2},
            },
            "matriz_confusion": {
                "filas": ["A", "B"],
                "columnas": ["A", "B", "indeterminado"],
                "matriz": [[1, 1, 0], [0, 1, 1]],
            },
            "indeterminados": 1,
            "cobertura_predicciones": 0.75,
            "objetivo_sc002": {"cumple_metrica": False},
            "aceptable": True,
        },
        "objetivo_sc002": {"cumple_metrica": False},
        "aceptable": True,
        "cumple_sc002": True,
        "bloqueos": [],
        "limitaciones": [
            "La evaluación por video no garantiza generalización entre intérpretes.",
            "WER y secuencias de oraciones quedan fuera de esta iteración.",
        ],
        "resultados_trazables": [
            {"muestra": "A-0", "referencia": "A", "prediccion": "A", "confianza": 0.9},
            {"muestra": "B-0", "referencia": "B", "prediccion": "indeterminado", "confianza": 0.3},
        ],
    }


def _configuracion_efectiva() -> dict[str, Any]:
    return {
        "id": "cfg-abcdef12",
        "esquema": "flujos.entrenamiento/1.0",
        "version_esquema": "flujos.entrenamiento/1.0",
        "version_configuracion": "1.0",
        "semilla": 42,
        "hash_configuracion": "f" * 64,
        "muestreo": {
            "estrategia": "motion",
            "target_frames": 15,
            "cuadros_minimos": 10,
            "cuadros_maximos": 15,
        },
        "filtros": [
            {"nombre": "gaussian", "parametros": {"sigma": 10.0}},
            {"nombre": "saturation", "parametros": {"factor": 1.25}},
            {"nombre": "grayscale", "parametros": {"clip_limit": 2.0}},
            {"nombre": "focus", "parametros": {"amount": 0.6}},
        ],
        "preprocesamiento": {
            "hash_preprocesamiento": "a" * 64,
            "sampling": {"target_frames": 15},
        },
        "normalizacion": {"version_normalizacion": "hombros-v1"},
        "aumentacion": {
            "tecnicas": ["espejado_horizontal", "rotacion_ligera"],
            "parametros": {"rotacion_ligera": {"angulo_max_grados": 14.0}},
            "orden": ["espejado_horizontal", "rotacion_ligera"],
            "copias_por_muestra": 3,
            "solo_entrenamiento": True,
        },
        "entrenamiento": {
            "epocas": 5,
            "lote": 4,
            "tasa_aprendizaje": 0.002,
            "modo": "puntos",
            "version_modelo": "glosas-1",
        },
        "particiones": {
            "regla": "proporciones",
            "proporciones": {"entrenamiento": 0.7, "validacion": 0.15, "prueba": 0.15},
            "minimo_videos": 2,
            "semilla": 42,
            "hash_asignaciones": "b" * 64,
            "clases_excluidas": [
                {
                    "label_clean": "C",
                    "motivo": "soporte_insuficiente",
                    "videos_independientes": 1,
                    "minimo_requerido": 2,
                }
            ],
            "validacion_ausente": [
                {"label_clean": "A", "motivo": "dos_videos_sin_validacion_independiente"}
            ],
        },
        "vocabulario": ["A", "B"],
        "paquete": {"version_modelo": "glosas-1", "hash_paquete": "1234567890abcdef"},
    }


def _datos_extra() -> dict[str, Any]:
    return {
        "subconjuntos": ["lexical_level"],
        "particiones": {
            "regla": "proporciones",
            "semilla": 42,
            "hash_asignaciones": "b" * 64,
            "conteos": {"A": {"entrenamiento": 1, "validacion": 0, "prueba": 1}},
            "clases_excluidas": [
                {
                    "label_clean": "C",
                    "motivo": "soporte_insuficiente",
                    "videos_independientes": 1,
                    "minimo_requerido": 2,
                }
            ],
            "validacion_ausente": [
                {"label_clean": "A", "motivo": "dos_videos_sin_validacion_independiente"}
            ],
        },
        "aumentacion": _configuracion_efectiva()["aumentacion"],
        "entrenamiento": {
            **_configuracion_efectiva()["entrenamiento"],
            "umbrales": {"umbral_confianza": 0.6},
            "validacion_ausente": True,
        },
        "copias_aumentadas": 6,
        "total_videos": 4,
        "total_muestras": 8,
        "exclusiones": [
            {
                "label_clean": "C",
                "motivo": "soporte_insuficiente",
                "videos_independientes": 1,
                "minimo_requerido": 2,
            }
        ],
        "fallos_persistentes": [
            {"sample_id": "corto-01", "motivo": "menos de 10 frames procesables"}
        ],
        "bloqueos_operativos": [],
        "limitaciones": [
            "La evaluación por video no garantiza generalización entre intérpretes.",
            "Validación independiente ausente para: A.",
        ],
        "observaciones": [
            "Exactitud de línea base 0.500 inferior a la referencia 0.80 (no bloqueante)."
        ],
    }


def test_escribir_ejecucion_crea_estructura_y_contenido_obligatorio(tmp_path: Path):
    resultado = escribir_ejecucion(
        tmp_path / "ejecuciones-modelo",
        version_modelo="glosas-1",
        hash_paquete="1234567890abcdef",
        resultado="exitosa",
        configuracion_efectiva=_configuracion_efectiva(),
        informe=_informe_falso(),
        historial={"loss": [0.9, 0.7], "accuracy": [0.4, 0.6]},
        y_true=["A", "B"],
        probabilidades=[{"A": 0.9, "B": 0.1}, {"A": 0.2, "B": 0.8}],
        ahora=datetime(2026, 1, 2, 3, 4, 5),
        datos_extra={**_datos_extra(), "generar_graficos": False},
    )
    directorio = Path(resultado["directorio"])
    assert directorio.name == "20260102-030405-glosas-1-12345678"
    assert Path(resultado["informe_md"]).is_file()
    assert Path(resultado["configuracion_json"]).is_file()
    assert Path(resultado["metricas_json"]).is_file()
    assert (directorio / "capturas" / "README.md").is_file()
    assert (directorio / "graficos").is_dir()

    markdown = Path(resultado["informe_md"]).read_text(encoding="utf-8")
    for seccion in SECCIONES_OBLIGATORIAS:
        assert seccion in markdown
    assert "`exitosa`" in markdown
    assert "<!-- Insertar captura:" in markdown
    assert "![descripción](capturas/<archivo>.png)" in (
        directorio / "capturas" / "README.md"
    ).read_text(encoding="utf-8")
    assert "no bloqueante" in markdown
    assert "Línea base" in markdown or "línea base" in markdown
    # Contenido mínimo del contrato.
    assert "motion" in markdown
    assert "target_frames" in markdown
    assert "gaussian" in markdown and "saturation" in markdown
    assert "grayscale" in markdown and "focus" in markdown
    assert "espejado_horizontal" in markdown
    assert "rotacion_ligera" in markdown
    assert "hombros-v1" in markdown
    assert "proporciones" in markdown
    assert "0.7" in markdown and "0.15" in markdown
    assert "b" * 64 in markdown
    assert "Validación ausente declarada" in markdown
    assert "soporte_insuficiente" in markdown
    assert "umbral_confianza" in markdown
    assert "Matriz de confusión" in markdown
    assert "indeterminado" in markdown
    assert "cobertura" in markdown.lower()
    assert "0.7500" in markdown
    assert "La evaluación por video no garantiza generalización" in markdown
    assert "WER" in markdown
    assert "fallo persistente" in markdown.lower() or "Fallo persistente" in markdown
    assert "abajo de" not in markdown

    config = json.loads(Path(resultado["configuracion_json"]).read_text(encoding="utf-8"))
    assert config["id"] == "cfg-abcdef12"
    metricas = json.loads(Path(resultado["metricas_json"]).read_text(encoding="utf-8"))
    assert metricas["metricas"]["accuracy"] == pytest.approx(0.5)


def test_construir_markdown_sin_graficos_lo_indica():
    markdown = construir_markdown(
        {
            "id_ejecucion": "20260101-000000-x-hash0000",
            "resultado": "bloqueada",
            "motivo": "sin datos",
            "version_modelo": "x",
            "hash_paquete": None,
            "configuracion_efectiva": {},
            "metricas": {},
            "graficos": [],
            "capturas": [],
            "particiones": {},
            "observaciones": [],
            "exclusiones": [],
            "limitaciones": [],
            "trazabilidad": {},
        }
    )
    assert "No se generaron gráficos" in markdown
    assert "`bloqueada`" in markdown
    assert "sin datos" in markdown
    for seccion in SECCIONES_OBLIGATORIAS:
        assert seccion in markdown


def test_crear_directorio_ejecucion_evita_colisiones(tmp_path: Path):
    momento = datetime(2026, 5, 6, 7, 8, 9)
    primero, id1 = crear_directorio_ejecucion(
        tmp_path, version_modelo="v 1/2", hash_paquete="abcdef1234", ahora=momento
    )
    segundo, id2 = crear_directorio_ejecucion(
        tmp_path, version_modelo="v 1/2", hash_paquete="abcdef1234", ahora=momento
    )
    assert primero.is_dir() and segundo.is_dir()
    assert id1 != id2
    assert id1 == "20260506-070809-v-1-2-abcdef12"
    assert id2.endswith("-1")
    assert not primero.samefile(segundo)


def test_graficos_genera_matriz_metricas_historial_confianza_y_roc(tmp_path: Path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")
    salida = tmp_path / "graficos"
    rutas = generar_graficos(
        salida,
        metricas=_informe_falso()["metricas"],
        vocabulario=["A", "B"],
        resultados=_informe_falso()["resultados_trazables"],
        historial={"loss": [0.9, 0.7], "accuracy": [0.4, 0.6]},
        y_true=["A", "A", "B", "B"],
        probabilidades=[
            {"A": 0.9, "B": 0.1},
            {"A": 0.7, "B": 0.3},
            {"A": 0.2, "B": 0.8},
            {"A": 0.4, "B": 0.6},
        ],
    )
    assert set(rutas) == set(NOMBRES_GRAFICOS)
    for nombre in NOMBRES_GRAFICOS:
        archivo = salida / nombre
        assert archivo.is_file()
        assert archivo.stat().st_size > 0
        assert archivo.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_graficos_omite_roc_si_no_hay_positivos_y_negativos(tmp_path: Path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")
    salida = tmp_path / "graficos"
    rutas = generar_graficos(
        salida,
        metricas=_informe_falso()["metricas"],
        vocabulario=["A", "B"],
        resultados=_informe_falso()["resultados_trazables"],
        historial={},
        y_true=["A", "A", "A"],
        probabilidades=[
            {"A": 0.9, "B": 0.1},
            {"A": 0.8, "B": 0.2},
            {"A": 0.7, "B": 0.3},
        ],
    )
    assert "curvas_roc.png" not in rutas
    assert not (salida / "curvas_roc.png").exists()
    assert "historial_entrenamiento.png" in rutas
    assert "matriz_confusion.png" in rutas


def test_graficos_sin_dependencias_da_error_accionable(tmp_path: Path, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ErrorConfiguracion, match="matplotlib"):
        generar_graficos(
            tmp_path / "graficos",
            metricas=_informe_falso()["metricas"],
            vocabulario=["A", "B"],
        )


def test_plantilla_gitignore_y_privacidad_de_ejecuciones(tmp_path: Path):
    gitignore = (RAIZ_REPO / ".gitignore").read_text(encoding="utf-8")
    assert "ejecuciones-modelo/*" in gitignore
    assert "!ejecuciones-modelo/PLANTILLA_INFORME.md" in gitignore
    assert "!ejecuciones-modelo/.gitkeep" in gitignore
    plantilla = (RAIZ_REPO / "ejecuciones-modelo" / "PLANTILLA_INFORME.md").read_text(
        encoding="utf-8"
    )
    for seccion in (
        "Resumen de configuración",
        "Dataset y particiones",
        "Resultados de entrenamiento",
        "Evaluación de prueba",
        "Gráficos",
        "Capturas de la ejecución",
        "Trazabilidad y limitaciones",
    ):
        assert seccion in plantilla
    assert "Insertar captura" in plantilla
    assert "no bloquean" in plantilla

    assert ruta_ignorada_por_git(
        RAIZ_REPO / "ejecuciones-modelo" / "20260101-000000-x-y" / "informe.md"
    )
    assert not ruta_ignorada_por_git(RAIZ_REPO / "ejecuciones-modelo" / "PLANTILLA_INFORME.md")
    assert not ruta_ignorada_por_git(RAIZ_REPO / "ejecuciones-modelo" / ".gitkeep")

    # Las salidas de ejecución solo se permiten en raíces ignoradas o temporales.
    permitida = validar_ruta_salida(
        RAIZ_REPO / "ejecuciones-modelo" / "20260101-000000-x-y",
        base_dir=tmp_path,
    )
    assert permitida.name == "20260101-000000-x-y"
    with pytest.raises(ErrorConfiguracion):
        validar_ruta_salida(
            RAIZ_REPO / "vision_pipeline" / "salida_no_ignorada",
            base_dir=tmp_path,
        )

    # Las salidas creadas por pruebas viven en temporales, nunca dentro del repo.
    ejecucion = escribir_ejecucion(
        tmp_path / "ejecuciones-modelo",
        version_modelo="privacidad",
        hash_paquete="1234567890abcdef",
        resultado="exitosa",
        configuracion_efectiva=_configuracion_efectiva(),
        informe=_informe_falso(),
        datos_extra={**_datos_extra(), "generar_graficos": False},
    )
    assert str(tmp_path) in ejecucion["directorio"]
    assert not Path(ejecucion["directorio"]).is_relative_to(RAIZ_REPO)


def test_config_entrenamiento_documenta_requisitos_campos_y_capturas():
    ruta = RAIZ_REPO / "CONFIG_ENTRENAMIENTO.md"
    assert ruta.is_file()
    texto = ruta.read_text(encoding="utf-8")
    for esperado in (
        'pip install -e ".[clasificacion,dev]"',
        "Python 3.11",
        "scikit-learn",
        "matplotlib",
        "config/flujo_entrenamiento.json",
        "config/dataset.json",
        "config/clasificacion.json",
        "config/flujo_procesamiento.json",
        "muestreo.estrategia",
        "gaussian",
        "saturation",
        "grayscale",
        "focus",
        "uniform",
        "motion",
        "quality",
        "histogram",
        "espejado_horizontal",
        "rotacion_ligera",
        "traslacion",
        "escala",
        "rotacion_perspectiva",
        "rotacion_articulaciones",
        "entrenamiento.epocas",
        "entrenamiento.lote",
        "tasa_aprendizaje",
        "minimo_videos",
        "proporciones",
        "heredada",
        "ejecuciones-modelo",
        "PLANTILLA_INFORME.md",
        "capturas/README.md",
        "Insertar captura",
        "flujo-entrenamiento --config",
        "flujo-procesamiento",
        "no bloqueante",
        "línea base",
    ):
        assert esperado in texto, f"Falta documentar: {esperado}"
