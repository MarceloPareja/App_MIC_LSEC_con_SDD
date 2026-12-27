"""Gráficos cartesianos PNG por muestra y variante de keypoints (etapa 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .comun import ErrorEtapa


def _puntos_visibles(cuadro: Any) -> list[tuple[float, float]]:
    puntos: list[tuple[float, float]] = []
    for grupo in cuadro.grupos.values():
        for punto in grupo:
            if getattr(punto, "ausente", False) or getattr(punto, "fuera_de_cuadro", False):
                continue
            visibilidad = float(getattr(punto, "visibilidad", 1.0))
            if visibilidad <= 0.0:
                continue
            presencia = getattr(punto, "presencia", None)
            if presencia is not None and float(presencia) <= 0.0:
                continue
            x = float(getattr(punto, "x", 0.0))
            y = float(getattr(punto, "y", 0.0))
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                puntos.append((x, y))
    return puntos


def generar_grafico_variante(
    secuencia: Any,
    ruta: str | Path,
    *,
    titulo: str | None = None,
) -> Path:
    """Dibuja los keypoints visibles de una secuencia en un PNG cartesiano.

    Si no hay puntos visibles se genera igualmente la imagen con un aviso,
    de modo que toda variante tenga su ``grafico.png`` auditable.
    """

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - depende del entorno
        raise ErrorEtapa(
            "La generación de gráficos requiere matplotlib; instala el extra "
            f"'aumentacion': {error}",
            codigo="dependencia_ausente",
        ) from error

    destino = Path(ruta)
    destino.parent.mkdir(parents=True, exist_ok=True)
    cuadros = list(getattr(secuencia, "cuadros", []) or [])
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    trazo = False
    for cuadro in cuadros:
        puntos = _puntos_visibles(cuadro)
        if not puntos:
            continue
        xs = [x for x, _ in puntos]
        ys = [y for _, y in puntos]
        ax.scatter(xs, ys, s=10, alpha=0.65, label=f"frame {cuadro.indice}")
        trazo = True
    if not trazo:
        ax.text(
            0.5,
            0.5,
            "Sin puntos visibles en la variante",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11,
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(1.0, 0.0)
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(1.0, 0.0)
        ax.set_xlabel("x normalizado")
        ax.set_ylabel("y normalizado")
        ax.grid(True, linestyle="--", alpha=0.3)
        if len(cuadros) <= 16:
            ax.legend(loc="best", fontsize="x-small", ncol=2)
    ax.set_title(titulo or "Keypoints de la variante")
    fig.tight_layout()
    fig.savefig(destino, dpi=120)
    plt.close(fig)
    return destino
