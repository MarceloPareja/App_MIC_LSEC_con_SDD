"""Entrenamiento reproducible y calibración de umbrales solo en validación."""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from .datos import cargar_configuracion, orden_puntos_estandar
from .red import crear_modelo, obtener_unidades

GRUPOS_UMBRAL = ("pose", "face", "manos", "hombros")


@dataclass
class Entrenamiento:
    modelo: tf.keras.Model
    vocabulario: list[str]
    umbrales: dict[str, Any]
    version_modelo: str
    modo: str
    historial: dict[str, list[float]] = field(default_factory=dict)
    multiplicadores: list[dict[str, Any]] = field(default_factory=list)
    ruta_salida: Path | None = None


def fijar_semillas(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    tf.keras.utils.set_random_seed(semilla)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        # Algunas compilaciones/CPU no permiten determinismo estricto.
        pass


def _f1_macro(
    y_true: np.ndarray,
    predicciones: np.ndarray,
    num_clases: int,
) -> tuple[float, float]:
    """F1 macro con indeterminados (-1) contados como error de la clase real."""

    f1s: list[float] = []
    for clase in range(num_clases):
        verdadero_positivo = int(np.sum((y_true == clase) & (predicciones == clase)))
        falsos_positivos = int(np.sum((y_true != clase) & (predicciones == clase)))
        falsos_negativos = int(np.sum((y_true == clase) & (predicciones != clase)))
        precision = (
            verdadero_positivo / (verdadero_positivo + falsos_positivos)
            if (verdadero_positivo + falsos_positivos) > 0
            else 0.0
        )
        recall = (
            verdadero_positivo / (verdadero_positivo + falsos_negativos)
            if (verdadero_positivo + falsos_negativos) > 0
            else 0.0
        )
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        f1s.append(f1)
    cobertura_predicciones = (
        float(np.mean(predicciones >= 0)) if predicciones.size else 0.0
    )
    return (float(np.mean(f1s)) if f1s else 0.0), coberturas_predicciones_compat(
        cobertura_predicciones
    )


def coberturas_predicciones_compat(valor: float) -> float:
    return float(valor)


def seleccionar_umbrales(
    probabilidades: np.ndarray,
    y_true: np.ndarray,
    coberturas: np.ndarray | None,
    coberturas_grupos: dict[str, np.ndarray] | list[dict[str, float]] | None,
    *,
    num_clases: int,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Elige confianza y mínimos de cobertura maximizando F1 macro en validación."""

    datos = config if config is not None else cargar_configuracion()
    entrenamiento_cfg = datos.get("entrenamiento", {})
    rejilla_confianza = [
        float(v) for v in entrenamiento_cfg.get("rejilla_confianza", [0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ]
    rejilla_cobertura = [
        float(v) for v in entrenamiento_cfg.get("rejilla_cobertura", [0.0, 0.25, 0.5, 0.75])
    ]
    probs = np.asarray(probabilidades, dtype=np.float32)
    y = np.asarray(y_true, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[1] != num_clases:
        raise ValueError("probabilidades debe tener forma [N, num_clases]")
    if y.ndim != 1 or len(y) != len(probs):
        raise ValueError("y_true debe tener una etiqueta por muestra")
    n = len(y)
    if coberturas is None:
        coberturas_arr = np.ones(n, dtype=np.float32)
    else:
        coberturas_arr = np.asarray(coberturas, dtype=np.float32)
        if coberturas_arr.shape != (n,):
            raise ValueError("coberturas debe tener forma [N]")
    grupos_arr: dict[str, np.ndarray] = {}
    for grupo in GRUPOS_UMBRAL:
        if isinstance(coberturas_grupos, dict) and grupo in coberturas_grupos:
            grupos_arr[grupo] = np.asarray(coberturas_grupos[grupo], dtype=np.float32)
        elif isinstance(coberturas_grupos, list):
            grupos_arr[grupo] = np.asarray(
                [float(fila.get(grupo, 1.0)) for fila in coberturas_grupos],
                dtype=np.float32,
            )
        else:
            grupos_arr[grupo] = np.ones(n, dtype=np.float32)
        if grupos_arr[grupo].shape != (n,):
            raise ValueError(f"cobertura de {grupo} debe tener forma [N]")
    confianza_max = np.max(probs, axis=1)
    clase_predicha = np.argmax(probs, axis=1)
    mejor_puntaje: tuple[float, float, float, float] | None = None
    mejor: dict[str, Any] | None = None
    for umbral in sorted(set(rejilla_confianza)):
        base = (confianza_max >= umbral) & (coberturas_arr >= 0.0)
        for umbral_global in sorted(set(rejilla_cobertura)):
            for valores_grupo in itertools.product(sorted(set(rejilla_cobertura)), repeat=len(GRUPOS_UMBRAL)):
                mascara = base & (coberturas_arr >= umbral_global)
                for grupo, valor in zip(GRUPOS_UMBRAL, valores_grupo):
                    mascara &= grupos_arr[grupo] >= valor
                predicciones = np.where(mascara, clase_predicha, -1)
                f1, cobertura_pred = _f1_macro(y, predicciones, num_clases)
                # Desempate: mayor cobertura de predicciones y luego umbrales más simples.
                simplicidad = -(umbral_global + sum(valores_grupo))
                puntaje = (round(f1, 8), round(cobertura_pred, 8), round(simplicidad, 8), -umbral)
                if mejor_puntaje is None or puntaje > mejor_puntaje:
                    mejor_puntaje = puntaje
                    mejor = {
                        "umbral_confianza": float(umbral),
                        "cobertura_minima": float(umbral_global),
                        "cobertura_minima_grupos": {
                            grupo: float(valor)
                            for grupo, valor in zip(GRUPOS_UMBRAL, valores_grupo)
                        },
                        "criterio": {
                            "f1_macro_validacion": f1,
                            "cobertura_predicciones_validacion": cobertura_pred,
                            "seleccionado_solo_en_validacion": True,
                        },
                    }
    assert mejor is not None
    return mejor


def _entradas_keras(conjunto: dict[str, Any]) -> Any:
    if "regiones" in conjunto and conjunto["regiones"] is not None:
        return {
            "puntos": np.asarray(conjunto["puntos"], dtype=np.float32),
            "regiones": np.asarray(conjunto["regiones"], dtype=np.float32),
            "mascara_regiones": np.asarray(
                conjunto["mascara_regiones"], dtype=np.float32
            ),
        }
    return np.asarray(conjunto["puntos"], dtype=np.float32)


def _coberturas_validacion(
    conjunto: dict[str, Any], cantidad: int
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    globales = (
        np.asarray(conjunto["coberturas"], dtype=np.float32)
        if conjunto.get("coberturas") is not None
        else np.ones(cantidad, dtype=np.float32)
    )
    grupos = conjunto.get("coberturas_grupos")
    if grupos is None:
        return globales, {g: np.ones(cantidad, dtype=np.float32) for g in GRUPOS_UMBRAL}
    salida: dict[str, np.ndarray] = {}
    for g in GRUPOS_UMBRAL:
        if isinstance(grupos, dict):
            arreglo = np.asarray(grupos.get(g, np.ones(cantidad)), dtype=np.float32)
        else:
            arreglo = np.asarray([float(f[g]) for f in grupos], dtype=np.float32)
        if arreglo.shape != (cantidad,):
            raise ValueError(f"coberturas_grupos.{g} debe tener forma [N]")
        salida[g] = arreglo
    if globales.shape != (cantidad,):
        raise ValueError("coberturas debe tener forma [N]")
    return globales, salida


def entrenar_clasificador(
    datos: dict[str, dict[str, Any]],
    vocabulario: list[str],
    config: dict[str, Any] | None = None,
    *,
    modelo: tf.keras.Model | None = None,
    version_modelo: str = "glosas-1",
    ruta_salida: str | Path | None = None,
    permitir_validacion_vacia: bool = False,
) -> Entrenamiento:
    """Entrena la red con datos de entrenamiento/validación y congela umbrales.

    Si la validación está vacía y ``permitir_validacion_vacia`` es verdadero,
    se entrenamiento solo con entrenamiento y se usan los umbrales por defecto
    (sin calibrar con entrenamiento), dejando constancia en el historial.
    """

    datos_config = config if config is not None else cargar_configuracion()
    if not vocabulario or len(set(vocabulario)) != len(vocabulario):
        raise ValueError("El vocabulario debe ser una lista no vacía y sin duplicados")
    if "entrenamiento" not in datos or "validacion" not in datos:
        raise ValueError("datos debe incluir entrenamiento y validacion")
    conjunto_ent = datos["entrenamiento"]
    conjunto_val = datos["validacion"]
    puntos_ent = conjunto_ent.get("puntos")
    puntos_val = conjunto_val.get("puntos")
    if puntos_ent is None or len(puntos_ent) == 0:
        raise ValueError("El conjunto de entrenamiento no puede estar vacío")
    validacion_vacia = puntos_val is None or len(puntos_val) == 0
    if validacion_vacia and not permitir_validacion_vacia:
        raise ValueError("Los conjuntos de entrenamiento y validación no pueden estar vacíos")
    modo = "regiones" if conjunto_ent.get("regiones") is not None else "puntos"
    semilla = int(datos_config.get("semilla", 42))
    fijar_semillas(semilla)
    if modelo is None:
        modelo = crear_modelo(len(vocabulario), datos_config, modo=modo)
    red_cfg = datos_config.get("entrenamiento", {})
    epocas = int(red_cfg.get("epocas", 20))
    lote = int(red_cfg.get("lote", 8))
    tasa = float(red_cfg.get("tasa_aprendizaje", 1e-3))
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=tasa),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    x_ent = _entradas_keras(conjunto_ent)
    y_ent = np.asarray(conjunto_ent["y"], dtype=np.int64)
    if validacion_vacia:
        historia = modelo.fit(
            x_ent,
            y_ent,
            epochs=epocas,
            batch_size=lote,
            verbose=0,
            shuffle=True,
        )
        inferencia_cfg = datos_config.get("inferencia", {})
        umbrales = {
            "umbral_confianza": float(inferencia_cfg.get("umbral_confianza", 0.6)),
            "cobertura_minima": float(inferencia_cfg.get("cobertura_minima", 0.5)),
            "cobertura_minima_grupos": dict(
                inferencia_cfg.get("cobertura_minima_grupos", {})
            ),
            "criterio": {
                "seleccionado_solo_en_validacion": False,
                "validacion_ausente": True,
                "umbrales_por_defecto": True,
            },
        }
    else:
        x_val = _entradas_keras(conjunto_val)
        y_val = np.asarray(conjunto_val["y"], dtype=np.int64)
        historia = modelo.fit(
            x_ent,
            y_ent,
            validation_data=(x_val, y_val),
            epochs=epocas,
            batch_size=lote,
            verbose=0,
            shuffle=True,
        )
        probabilidades_val = np.asarray(
            modelo.predict(x_val, verbose=0), dtype=np.float32
        )
        coberturas, coberturas_grupos = _coberturas_validacion(
            conjunto_val, len(probabilidades_val)
        )
        umbrales = seleccionar_umbrales(
            probabilidades_val,
            y_val,
            coberturas,
            coberturas_grupos,
            num_clases=len(vocabulario),
            config=datos_config,
        )
    # Los umbrales se congelan antes de cualquier prueba.
    umbrales["congelado"] = True
    multiplicadores = obtener_unidades(modelo)
    historial = {clave: [float(v) for v in valores] for clave, valores in historia.history.items()}
    entrenamiento = Entrenamiento(
        modelo=modelo,
        vocabulario=list(vocabulario),
        umbrales=umbrales,
        version_modelo=version_modelo,
        modo=modo,
        historial=historial,
        multiplicadores=multiplicadores,
        ruta_salida=Path(ruta_salida) if ruta_salida is not None else None,
    )
    if ruta_salida is not None:
        directorio = Path(ruta_salida)
        directorio.mkdir(parents=True, exist_ok=True)
        modelo.save_weights(str(directorio / "modelo.weights.h5"))
        metadata = {
            "esquema": "clasificacion.entrenamiento/1.0",
            "version_modelo": version_modelo,
            "modo": modo,
            "vocabulario": list(vocabulario),
            "umbrales": umbrales,
            "multiplicadores": multiplicadores,
            "historial": historial,
            "semilla": semilla,
            "red": datos_config.get("red", {}),
            "configuracion": datos_config,
            "orden_puntos": orden_puntos_estandar(datos_config),
        }
        (directorio / "entrenamiento.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        entrenamiento.ruta_salida = directorio
    return entrenamiento
