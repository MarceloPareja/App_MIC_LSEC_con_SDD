"""Gráficos PNG del informe de entrenamiento usando matplotlib/sklearn.

Las dependencias se importan de forma diferida para que el paquete ``flujos``
pueda importarse en la ruta de procesamiento sin cargar scikit-learn ni
matplotlib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .comun import ErrorConfiguracion

NOMBRES_GRAFICOS = (
    "matriz_confusion.png",
    "metricas_por_clase.png",
    "curvas_precision_recall.png",
    "historial_entrenamiento.png",
    "distribucion_confianza.png",
    "curvas_roc.png",
)


def _requerir_dependencias() -> tuple[Any, Any]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - depende del entorno
        raise ErrorConfiguracion(
            "informes.graficos=true requiere matplotlib; instálalo con "
            'pip install -e ".[clasificacion]" o establece informes.graficos=false'
        ) from error
    try:
        import sklearn  # noqa: F401
        from sklearn.metrics import (
            ConfusionMatrixDisplay,
            PrecisionRecallDisplay,
            RocCurveDisplay,
            precision_recall_fscore_support,
        )
    except ImportError as error:  # pragma: no cover - depende del entorno
        raise ErrorConfiguracion(
            "informes.graficos=true requiere scikit-learn; instálalo con "
            'pip install -e ".[clasificacion]" o establece informes.graficos=false'
        ) from error
    return matplotlib, plt


def _guardar(fig: Any, ruta: Path) -> None:
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    fig.clf()


def _matriz_confusion(
    plt: Any,
    ConfusionMatrixDisplay: Any,
    metricas: dict[str, Any],
    ruta: Path,
) -> None:
    bloque = metricas.get("matriz_confusion") or {}
    filas = list(bloque.get("filas") or [])
    columnas = list(bloque.get("columnas") or [])
    matriz = np.asarray(bloque.get("matriz") or [], dtype=int)
    if matriz.size == 0:
        return
    ancho = min(max(4.0, len(columnas) * 0.8), 24.0)
    alto = min(max(3.0, len(filas) * 0.6), 20.0)
    fig, ax = plt.subplots(figsize=(ancho, alto))
    display = ConfusionMatrixDisplay(confusion_matrix=matriz)
    display.plot(
        ax=ax,
        colorbar=False,
        include_values=len(columnas) <= 25,
    )
    ax.set_xticks(np.arange(len(columnas)))
    ax.set_xticklabels(columnas, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(filas)))
    ax.set_yticklabels(filas)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Referencia")
    ax.set_title("Matriz de confusión (indeterminado como columna)")
    _guardar(fig, ruta)


def _metricas_por_clase(
    plt: Any,
    precision_recall_fscore_support: Any,
    metricas: dict[str, Any],
    ruta: Path,
) -> None:
    por_clase = metricas.get("por_clase") or {}
    clases = list(por_clase.keys())
    if not clases:
        return
    precision = [float(por_clase[c].get("precision", 0.0)) for c in clases]
    recall = [float(por_clase[c].get("recall", 0.0)) for c in clases]
    f1 = [float(por_clase[c].get("f1", 0.0)) for c in clases]
    # Llamada explícita para dejar constancia de la métrica sklearn disponible.
    _ = precision_recall_fscore_support
    x = np.arange(len(clases))
    ancho = 0.25
    fig, ax = plt.subplots(figsize=(min(max(5.0, len(clases) * 1.2), 32.0), 4.0))
    ax.bar(x - ancho, precision, ancho, label="Precisión")
    ax.bar(x, recall, ancho, label="Exhaustividad")
    ax.bar(x + ancho, f1, ancho, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(clases, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Métricas por clase")
    ax.legend(loc="best")
    _guardar(fig, ruta)


def _precision_recall(
    plt: Any,
    PrecisionRecallDisplay: Any,
    y_true: list[str],
    probabilidades: list[dict[str, float]] | None,
    vocabulario: list[str],
    ruta: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    trazado = False
    if probabilidades and y_true and len(probabilidades) == len(y_true):
        try:
            import sklearn.preprocessing  # noqa: F401
        except ImportError:  # pragma: no cover
            pass
        for clase in vocabulario:
            binaria = [1 if valor == clase else 0 for valor in y_true]
            if sum(binaria) == 0 or sum(binaria) == len(binaria):
                continue
            puntajes = [float(p.get(clase, 0.0)) for p in probabilidades]
            try:
                PrecisionRecallDisplay.from_predictions(
                    binaria, puntajes, name=clase, ax=ax
                )
                trazado = True
            except Exception:  # noqa: BLE001 - datos insuficientes para curva
                continue
    if not trazado:
        ax.text(0.5, 0.5, "Sin datos suficientes para curvas PR", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.set_title("Curvas precisión-exhaustividad")
        ax.legend(loc="best", fontsize="small")
    _guardar(fig, ruta)


def _historial(
    plt: Any,
    historial: dict[str, list[float]] | None,
    ruta: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    datos = historial or {}
    if not datos:
        ax.text(0.5, 0.5, "Sin historial de entrenamiento", ha="center", va="center")
        ax.set_axis_off()
    else:
        for clave, valores in datos.items():
            if not valores:
                continue
            ax.plot(range(1, len(valores) + 1), valores, marker="o", label=str(clave))
        ax.set_xlabel("Época")
        ax.set_ylabel("Valor")
        ax.set_title("Historial de entrenamiento")
        ax.legend(loc="best", fontsize="small")
    _guardar(fig, ruta)


def _distribucion_confianza(
    plt: Any,
    resultados: list[dict[str, Any]] | None,
    ruta: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    confianzas = [
        float(r["confianza"])
        for r in (resultados or [])
        if r.get("confianza") is not None
    ]
    if not confianzas:
        ax.text(0.5, 0.5, "Sin confianzas registradas", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.hist(confianzas, bins=min(10, max(1, len(confianzas))), range=(0.0, 1.0))
        ax.set_xlabel("Confianza")
        ax.set_ylabel("Muestras")
        ax.set_title("Distribución de confianza")
    _guardar(fig, ruta)


def _curvas_roc(
    plt: Any,
    RocCurveDisplay: Any,
    y_true: list[str],
    probabilidades: list[dict[str, float]] | None,
    vocabulario: list[str],
    ruta: Path,
) -> bool:
    if not probabilidades or not y_true or len(probabilidades) != len(y_true):
        return False
    fig, ax = plt.subplots(figsize=(5, 4))
    trazado = False
    for clase in vocabulario:
        binaria = [1 if valor == clase else 0 for valor in y_true]
        if sum(binaria) == 0 or sum(binaria) == len(binaria):
            continue
        puntajes = [float(p.get(clase, 0.0)) for p in probabilidades]
        try:
            RocCurveDisplay.from_predictions(binaria, puntajes, name=clase, ax=ax)
            trazado = True
        except Exception:  # noqa: BLE001
            continue
    if not trazado:
        plt.close(fig)
        return False
    ax.set_title("Curvas ROC (uno contra el resto)")
    ax.legend(loc="best", fontsize="small")
    _guardar(fig, ruta)
    return True


def generar_graficos(
    directorio_graficos: str | Path,
    *,
    metricas: dict[str, Any],
    vocabulario: list[str],
    resultados: list[dict[str, Any]] | None = None,
    historial: dict[str, list[float]] | None = None,
    y_true: list[str] | None = None,
    probabilidades: list[dict[str, float]] | None = None,
) -> list[str]:
    """Genera los gráficos PNG y devuelve sus rutas relativas."""

    _matplotlib, plt = _requerir_dependencias()
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        PrecisionRecallDisplay,
        RocCurveDisplay,
        precision_recall_fscore_support,
    )

    destino = Path(directorio_graficos)
    destino.mkdir(parents=True, exist_ok=True)
    vocabulario = list(vocabulario)
    y_true = list(y_true or [])
    resultados = list(resultados or [])
    probabilidades = list(probabilidades or []) if probabilidades else None
    rutas: list[str] = []

    ruta = destino / "matriz_confusion.png"
    _matriz_confusion(plt, ConfusionMatrixDisplay, metricas, ruta)
    if ruta.is_file():
        rutas.append(ruta.name)

    ruta = destino / "metricas_por_clase.png"
    _metricas_por_clase(plt, precision_recall_fscore_support, metricas, ruta)
    if ruta.is_file():
        rutas.append(ruta.name)

    ruta = destino / "curvas_precision_recall.png"
    _precision_recall(plt, PrecisionRecallDisplay, y_true, probabilidades, vocabulario, ruta)
    if ruta.is_file():
        rutas.append(ruta.name)

    ruta = destino / "historial_entrenamiento.png"
    _historial(plt, historial, ruta)
    if ruta.is_file():
        rutas.append(ruta.name)

    ruta = destino / "distribucion_confianza.png"
    _distribucion_confianza(plt, resultados, ruta)
    if ruta.is_file():
        rutas.append(ruta.name)

    ruta = destino / "curvas_roc.png"
    if _curvas_roc(plt, RocCurveDisplay, y_true, probabilidades, vocabulario, ruta):
        rutas.append(ruta.name)
    plt.close("all")
    return rutas
