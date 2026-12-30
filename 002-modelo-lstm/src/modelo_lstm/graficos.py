"""Suite de gráficos PNG de evaluación estilo vision_pipeline adaptada a 325 clases."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

NOMBRES_GRAFICOS: tuple[str, ...] = (
    "matriz_confusion.png",
    "metricas_por_clase.png",
    "curvas_precision_recall.png",
    "historial_entrenamiento.png",
    "distribucion_confianza.png",
    "curvas_roc.png",
)


def _cargar_historial_csv(run_dir: Path | None) -> dict[str, list[float]]:
    """Lee ``history.csv`` del mejor pliegue (o del primero disponible) para graficar."""

    if run_dir is None:
        return {}
    candidatos = sorted(run_dir.glob("pliegue_*/history.csv"))
    if not candidatos:
        directo = run_dir / "history.csv"
        if directo.is_file():
            candidatos = [directo]
    if not candidatos:
        return {}

    # Si existe reporte_kfold.json, priorizar el pliegue ganador
    reporte_path = run_dir / "reporte_kfold.json"
    objetivo = candidatos[0]
    if reporte_path.is_file():
        import json

        try:
            rep = json.loads(reporte_path.read_text(encoding="utf-8"))
            ganador = rep.get("pliegue_modelo_final")
            if ganador is not None:
                posible = run_dir / f"pliegue_{ganador}" / "history.csv"
                if posible.is_file():
                    objetivo = posible
        except Exception:
            pass

    series: dict[str, list[float]] = {}
    with objetivo.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for fila in reader:
            for clave, valor in fila.items():
                if not clave or clave in ("epoch", "duracion_seg"):
                    continue
                try:
                    num = float(valor)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(num):
                    series.setdefault(clave, []).append(num)
    return series


def _guardar(fig: Any, ruta: Path) -> None:
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    fig.clf()


def _graficar_matriz_confusion(
    plt: Any,
    matrix: np.ndarray,
    labels: list[str],
    ruta: Path,
) -> None:
    n = len(labels)
    lado = min(max(6.0, n * 0.35), 20.0)
    fig, ax = plt.subplots(figsize=(lado, lado))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Referencia")
    ax.set_title("Matriz de confusión")
    if n <= 30:
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
    fig.colorbar(im, ax=ax)
    _guardar(fig, ruta)
    plt.close(fig)


def _graficar_metricas_por_clase(
    plt: Any,
    per_class: dict[str, dict[str, Any]],
    ruta: Path,
) -> None:
    clases = list(per_class.keys())
    if not clases:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "Sin métricas por clase", ha="center", va="center")
        ax.set_axis_off()
        _guardar(fig, ruta)
        plt.close(fig)
        return

    # Si hay más de 40 clases, mostrar las 20 mejores y 20 peores por F1 para legibilidad
    titulo = "Métricas por clase (Precisión, Recall, F1)"
    if len(clases) > 40:
        ordenadas = sorted(clases, key=lambda c: float(per_class[c].get("f1", 0.0)), reverse=True)
        clases = ordenadas[:20] + ordenadas[-20:]
        titulo = "Métricas por clase (Top 20 y Bottom 20 por F1)"

    precision = [float(per_class[c].get("precision", 0.0)) for c in clases]
    recall = [float(per_class[c].get("recall", 0.0)) for c in clases]
    f1 = [float(per_class[c].get("f1", 0.0)) for c in clases]

    x = np.arange(len(clases))
    ancho = 0.25
    fig, ax = plt.subplots(figsize=(min(max(6.0, len(clases) * 0.45), 24.0), 4.5))
    ax.bar(x - ancho, precision, ancho, label="Precisión")
    ax.bar(x, recall, ancho, label="Exhaustividad")
    ax.bar(x + ancho, f1, ancho, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(clases, rotation=60, ha="right", fontsize=7)
    ax.set_ylim(0.0, 1.05)
    ax.set_title(titulo)
    ax.legend(loc="best")
    _guardar(fig, ruta)
    plt.close(fig)


def _graficar_curvas_pr(
    plt: Any,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: list[str],
    ruta: Path,
) -> None:
    from sklearn.metrics import PrecisionRecallDisplay, average_precision_score, precision_recall_curve

    fig, ax = plt.subplots(figsize=(6, 4.5))
    n_classes = len(labels)
    trazado = False
    if len(y_true) > 0 and probabilities.ndim == 2 and probabilities.shape[1] == n_classes:
        if n_classes <= 15:
            for idx, clase in enumerate(labels):
                binaria = (y_true == idx).astype(int)
                if binaria.sum() == 0 or binaria.sum() == len(binaria):
                    continue
                try:
                    PrecisionRecallDisplay.from_predictions(
                        binaria, probabilities[:, idx], name=clase, ax=ax
                    )
                    trazado = True
                except Exception:
                    continue
        else:
            y_bin = np.eye(n_classes, dtype=int)[y_true]
            try:
                prec, rec, _ = precision_recall_curve(y_bin.ravel(), probabilities.ravel())
                ap_micro = float(average_precision_score(y_bin.ravel(), probabilities.ravel()))
                ax.plot(rec, prec, label=f"Micro-promedio (AP={ap_micro:.3f})")
                trazado = True
            except Exception:
                pass

    if not trazado:
        ax.text(0.5, 0.5, "Sin datos suficientes para curvas PR", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.set_xlabel("Exhaustividad (Recall)")
        ax.set_ylabel("Precisión")
        ax.set_title("Curvas precisión-exhaustividad")
        ax.legend(loc="best", fontsize="small")
    _guardar(fig, ruta)
    plt.close(fig)


def _graficar_historial(
    plt: Any,
    historial: dict[str, list[float]] | None,
    ruta: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    datos = historial or {}
    trazado = False
    for clave, valores in datos.items():
        if not valores:
            continue
        ax.plot(range(1, len(valores) + 1), valores, marker="o", label=str(clave))
        trazado = True
    if not trazado:
        ax.text(0.5, 0.5, "Sin historial de entrenamiento", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.set_xlabel("Época")
        ax.set_ylabel("Valor")
        ax.set_title("Historial de entrenamiento")
        ax.legend(loc="best", fontsize="small")
    _guardar(fig, ruta)
    plt.close(fig)


def _graficar_distribucion_confianza(
    plt: Any,
    probabilities: np.ndarray,
    ruta: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    if probabilities.size == 0:
        ax.text(0.5, 0.5, "Sin confianzas registradas", ha="center", va="center")
        ax.set_axis_off()
    else:
        confianzas = np.max(probabilities, axis=1)
        ax.hist(confianzas, bins=min(20, max(5, len(confianzas))), range=(0.0, 1.0))
        ax.set_xlabel("Probabilidad máxima predicha")
        ax.set_ylabel("Muestras")
        ax.set_title("Distribución de confianza")
    _guardar(fig, ruta)
    plt.close(fig)


def _graficar_curvas_roc(
    plt: Any,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: list[str],
    ruta: Path,
) -> None:
    from sklearn.metrics import RocCurveDisplay, auc, roc_curve

    fig, ax = plt.subplots(figsize=(6, 4.5))
    n_classes = len(labels)
    trazado = False
    if len(y_true) > 0 and probabilities.ndim == 2 and probabilities.shape[1] == n_classes:
        if n_classes <= 15:
            for idx, clase in enumerate(labels):
                binaria = (y_true == idx).astype(int)
                if binaria.sum() == 0 or binaria.sum() == len(binaria):
                    continue
                try:
                    RocCurveDisplay.from_predictions(
                        binaria, probabilities[:, idx], name=clase, ax=ax
                    )
                    trazado = True
                except Exception:
                    continue
        else:
            y_bin = np.eye(n_classes, dtype=int)[y_true]
            try:
                fpr, tpr, _ = roc_curve(y_bin.ravel(), probabilities.ravel())
                roc_auc = float(auc(fpr, tpr))
                ax.plot(fpr, tpr, label=f"Micro-promedio (AUC={roc_auc:.3f})")
                ax.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.6)
                trazado = True
            except Exception:
                pass

    if not trazado:
        ax.text(0.5, 0.5, "Sin datos suficientes para curvas ROC", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.set_xlabel("Tasa de falsos positivos")
        ax.set_ylabel("Tasa de verdaderos positivos")
        ax.set_title("Curvas ROC (uno contra el resto)")
        ax.legend(loc="best", fontsize="small")
    _guardar(fig, ruta)
    plt.close(fig)


def generar_graficos_evaluacion(
    directorio_graficos: Path | str,
    *,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: list[str],
    per_class: dict[str, dict[str, Any]],
    confusion_matrix: np.ndarray,
    run_dir: Path | None = None,
    historial: dict[str, list[float]] | None = None,
) -> list[str]:
    """Genera los 6 gráficos PNG estilo ``vision_pipeline`` y devuelve sus nombres."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destino = Path(directorio_graficos)
    destino.mkdir(parents=True, exist_ok=True)
    hist = historial if historial is not None else _cargar_historial_csv(run_dir)

    _graficar_matriz_confusion(plt, confusion_matrix, labels, destino / "matriz_confusion.png")
    _graficar_metricas_por_clase(plt, per_class, destino / "metricas_por_clase.png")
    _graficar_curvas_pr(plt, y_true, probabilities, labels, destino / "curvas_precision_recall.png")
    _graficar_historial(plt, hist, destino / "historial_entrenamiento.png")
    _graficar_distribucion_confianza(plt, probabilities, destino / "distribucion_confianza.png")
    _graficar_curvas_roc(plt, y_true, probabilities, labels, destino / "curvas_roc.png")

    return list(NOMBRES_GRAFICOS)
