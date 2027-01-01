"""Resume las métricas de encuadre de las salidas regeneradas sin modificarlas."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def resumir_encuadre(raiz: Path) -> dict:
    metodos: Counter[str] = Counter()
    rellenos_horizontales: list[float] = []
    tiempos: list[float] = []
    transformaciones = 0
    rellenos_dobles = 0
    iniciales: Counter[str] = Counter()
    orientaciones: Counter[str] = Counter()
    variantes_totales = 0
    muestras_vistas: set[str] = set()
    for ruta in sorted(raiz.rglob("metadata.json")):
        variantes_totales += 1
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        sample_id = str(datos.get("sample_id") or ruta.parent.parent.name)
        if sample_id in muestras_vistas:
            continue
        muestras_vistas.add(sample_id)
        encuadre = datos["preprocess"]["framing"]
        metodos[encuadre["method"]] += 1
        orientaciones[encuadre["source_orientation"]] += 1
        tiempos.append(datos["metrics"]["elapsed_ms"] / 1000)
        if encuadre["transforms"]:
            inicial = encuadre["transforms"][0]
            iniciales[f"{inicial['frame_index']}:{inicial['mode']}"] += 1
        rellenos = []
        for transformacion in encuadre["transforms"]:
            transformaciones += 1
            pad_x, pad_y = transformacion["pad"]
            rellenos_dobles += int(pad_x > 0 and pad_y > 0)
            _, _, ancho, alto = transformacion["crop_rect"]
            salida_x, salida_y = transformacion["output_size"]
            escala = min(salida_x / ancho, salida_y / alto)
            area = round(ancho * escala) * round(alto * escala)
            rellenos.append(1 - area / (salida_x * salida_y))
        if (
            rellenos
            and encuadre["source_orientation"] == "landscape"
            and abs(encuadre["source_aspect"] - 16 / 9) < 0.02
        ):
            rellenos_horizontales.append(median(rellenos))

    return {
        "muestras": sum(metodos.values()),
        "variantes_totales": variantes_totales,
        "metodos": dict(metodos),
        "orientaciones": dict(orientaciones),
        "transformaciones": transformaciones,
        "transformaciones_iniciales": dict(iniciales),
        "rellenos_en_dos_ejes": rellenos_dobles,
        "muestras_16_9": len(rellenos_horizontales),
        "mediana_relleno_16_9": median(rellenos_horizontales) if rellenos_horizontales else None,
        "mediana_segundos_analisis": median(tiempos) if tiempos else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raiz", type=Path)
    argumentos = parser.parse_args()
    print(json.dumps(resumir_encuadre(argumentos.raiz), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
