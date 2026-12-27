"""Etapa 2: aumentación geométrica, gráficos y particiones en ``dataset_augmented``."""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .comun import ErrorEtapa, dependencias_relevantes
from .configuracion import ConfiguracionEtapas
from .ejecucion import transaccion_etapa
from .graficos import generar_grafico_variante
from .manifests import validar_manifest_etapa_anterior
from .particiones import PARTICIONES, construir_inventario, particionar_muestras

_DEPENDENCIAS_AUMENTACION = ("numpy", "pydantic", "matplotlib")


def _ahora_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _leer_filas_indice(dataset_out: Path) -> list[dict[str, str]]:
    ruta = dataset_out / "index.csv"
    if not ruta.is_file():
        raise ErrorEtapa(
            f"dataset_out no contiene index.csv: {ruta}",
            codigo="entrada_incompleta",
        )
    with ruta.open("r", encoding="utf-8-sig", newline="") as manejador:
        return [dict(fila) for fila in csv.DictReader(manejador)]


def _estrategia_base(manifest_previo: dict[str, Any], filas: list[dict[str, str]]) -> str:
    configuracion = manifest_previo.get("configuration") or {}
    preprocesamiento = configuracion.get("preprocesamiento") or {}
    estrategia = preprocesamiento.get("estrategia")
    if isinstance(estrategia, str) and estrategia.strip():
        return estrategia.strip()
    variantes = sorted({str(fila.get("variant")) for fila in filas if fila.get("variant")})
    if len(variantes) == 1:
        return variantes[0]
    return "uniform"


def _serializar_cuadro(cuadro: Any, imagen_relativa: str | None) -> dict[str, Any]:
    grupos: dict[str, list[dict[str, Any]]] = {}
    for grupo, puntos in cuadro.grupos.items():
        serializados: list[dict[str, Any]] = []
        for punto in puntos:
            item: dict[str, Any] = {
                "name": punto.nombre,
                "x": float(punto.x),
                "y": float(punto.y),
                "z": float(punto.z),
                "visibility": float(punto.visibilidad),
                "out_of_frame": bool(punto.fuera_de_cuadro or punto.ausente),
            }
            if punto.presencia is not None:
                item["presence"] = float(punto.presencia)
            if punto.ausente:
                item["presence"] = 0.0
            serializados.append(item)
        grupos[grupo] = serializados
    documento: dict[str, Any] = {
        "frame_index": int(cuadro.indice),
        "timestamp_ms": float(cuadro.tiempo_ms),
        "image": imagen_relativa,
        "groups": grupos,
    }
    extra = getattr(cuadro, "extra", {}) or {}
    for clave in ("scores", "detection"):
        if clave in extra:
            documento[clave] = extra[clave]
    return documento


def _copiar_frames(
    secuencia: Any,
    dir_variante: Path,
    raiz_salida: Path,
    *,
    prefijo_relativo: str,
) -> dict[int, str | None]:
    """Copia las imágenes de la secuencia a la variante y devuelve rutas relativas."""

    rutas: dict[int, str | None] = {}
    for cuadro in secuencia.cuadros:
        origen = getattr(cuadro, "imagen", None)
        if not origen:
            rutas[cuadro.indice] = None
            continue
        ruta_origen = Path(origen)
        if not ruta_origen.is_file():
            rutas[cuadro.indice] = None
            continue
        sufijo = ruta_origen.suffix.lower() or ".jpg"
        nombre_archivo = f"frm_{int(cuadro.indice):06d}{sufijo}"
        destino = dir_variante / "frames" / nombre_archivo
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ruta_origen, destino)
        relativa = f"{prefijo_relativo}/frames/{nombre_archivo}"
        rutas[cuadro.indice] = relativa
    return rutas


def _escribir_variante(
    *,
    secuencia: Any,
    metadata_origen: dict[str, Any],
    dir_variante: Path,
    raiz_salida: Path,
    split: str,
    subset: str,
    class_slug: str,
    sample_id: str,
    variante: str,
    variante_base: str,
    parametros: dict[str, Any],
    graficos: bool,
) -> None:
    relativa_dir = f"{split}/{subset}/{class_slug}/{sample_id}/{variante}"
    dir_variante.mkdir(parents=True, exist_ok=True)
    imagenes = _copiar_frames(
        secuencia,
        dir_variante,
        raiz_salida,
        prefijo_relativo=relativa_dir,
    )
    frames = [
        _serializar_cuadro(cuadro, imagenes.get(cuadro.indice))
        for cuadro in secuencia.cuadros
    ]
    documento_keypoints = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "subset": subset,
        "class_label": metadata_origen.get("class_label"),
        "variant": variante,
        "origin": metadata_origen.get("origin", "full_video"),
        "origin_id": metadata_origen.get("origin_id"),
        "frames": frames,
    }
    (dir_variante / "keypoints.json").write_text(
        json.dumps(documento_keypoints, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    artifacts_origen = metadata_origen.get("artifacts") or {}
    processed_rel = str(artifacts_origen.get("processed_video") or "")
    processed_destino = raiz_salida / processed_rel if processed_rel else None
    processed_salida = ""
    if processed_destino is not None and processed_destino.is_file():
        destino_proc = raiz_salida / split / subset / class_slug / sample_id / "processed.mp4"
        destino_proc.parent.mkdir(parents=True, exist_ok=True)
        if not destino_proc.exists():
            shutil.copy2(processed_destino, destino_proc)
        processed_salida = f"{split}/{subset}/{class_slug}/{sample_id}/processed.mp4"

    grafico_rel = f"{relativa_dir}/grafico.png"
    if graficos:
        generar_grafico_variante(
            secuencia,
            raiz_salida / grafico_rel,
            titulo=f"{sample_id} · {variante}",
        )
    metadata = dict(metadata_origen)
    metadata.update(
        {
            "split": split,
            "variant": variante,
            "variant_id": variante,
            "variant_name": variante,
            "source_variant": variante_base,
            "source_sample_id": sample_id,
            "parametros_aumentacion": parametros,
            "artifacts": {
                "processed_video": processed_salida,
                "frames_dir": f"{relativa_dir}/frames",
                "grafico": grafico_rel if graficos else None,
            },
            "frames_written": len(frames),
            "created_at": _ahora_iso(),
            "status": metadata_origen.get("status", "ok"),
            "error": None,
        }
    )
    (dir_variante / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def ejecutar_aumentacion(
    config: ConfiguracionEtapas,
    *,
    base_dir: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Genera ``dataset_augmented`` con splits, originales, aumentadas y gráficos."""

    from ..flujos.aumentacion import (
        generar_aumentadas,
        parametros_efectivos,
        validar_tecnicas,
    )

    deps = dependencias_relevantes(_DEPENDENCIAS_AUMENTACION)
    with transaccion_etapa(
        "aumentacion",
        config,
        base_dir=base_dir,
        config_path=config_path,
        dependencias=deps,
    ) as ctx:
        entrada = ctx.rutas.aumentacion_entrada
        opciones = config.aumentacion
        manifest_previo = validar_manifest_etapa_anterior(
            entrada, "preprocesamiento", base_dir=ctx.base_manifest
        )
        filas = _leer_filas_indice(entrada)
        estrategia_base = _estrategia_base(manifest_previo, filas)
        filas_base = [
            fila
            for fila in filas
            if fila.get("status") in ("ok", "partial")
            and fila.get("variant") == estrategia_base
        ]
        if not filas_base:
            raise ErrorEtapa(
                "dataset_out no contiene muestras consumibles para la estrategia "
                f"{estrategia_base!r}",
                codigo="entrada_vacia",
            )

        descriptores: list[dict[str, Any]] = []
        metadata_por_clave: dict[str, dict[str, Any]] = {}
        clave_a_fila: dict[str, dict[str, str]] = {}
        for fila in filas_base:
            metadata_rel = fila.get("metadata_path")
            if not metadata_rel:
                raise ErrorEtapa(
                    f"La muestra {fila.get('sample_id')} no declara metadata_path",
                    codigo="entrada_incompleta",
                )
            ruta_metadata = entrada / metadata_rel
            try:
                metadata = json.loads(ruta_metadata.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ErrorEtapa(
                    f"metadata.json inválido para {fila.get('sample_id')}: {error}",
                    codigo="metadata_invalida",
                ) from error
            if not isinstance(metadata, dict):
                raise ErrorEtapa(
                    f"metadata.json no es un objeto para {fila.get('sample_id')}",
                    codigo="metadata_invalida",
                )
            video = metadata.get("video") if isinstance(metadata.get("video"), dict) else {}
            clase = str(metadata.get("class_label") or fila.get("class_label") or "")
            subset = str(metadata.get("subset") or fila.get("subset") or "")
            sample_id = str(metadata.get("sample_id") or fila.get("sample_id") or "")
            class_slug = str(metadata.get("class_slug") or clase)
            if not clase or not subset or not sample_id:
                raise ErrorEtapa(
                    f"metadata incompleta para la muestra {sample_id!r}",
                    codigo="metadata_invalida",
                )
            clave = f"{subset}/{sample_id}"
            clave_a_fila[clave] = fila
            metadata_por_clave[clave] = metadata
            descriptores.append(
                {
                    "sample_id": sample_id,
                    "subset": subset,
                    "class_label": clase,
                    "class_slug": class_slug,
                    "video_path": video.get("path"),
                    "video_sha256": video.get("sha256"),
                    "label_source": metadata.get("label_source"),
                }
            )

        inventario, _mapa = construir_inventario(
            descriptores, variante_base=estrategia_base
        )
        config_particiones = opciones.particiones.model_dump(mode="json")
        config_particiones["variante_base"] = estrategia_base
        manifiesto_particiones, reparto = particionar_muestras(
            inventario,
            semilla=opciones.particiones.semilla,
            configuracion=config_particiones,
            salida=ctx.temporal / "particiones.json",
        )
        if not reparto:
            exclusiones = manifiesto_particiones.get("clases_excluidas") or []
            detalle = "; ".join(
                f"{item.get('label_clean')}: {item.get('motivo')}"
                for item in exclusiones
                if isinstance(item, dict)
            )
            raise ErrorEtapa(
                "Ninguna clase quedó particionada; se requieren al menos "
                f"{opciones.particiones.minimo_videos} videos independientes por clase"
                + (f" ({detalle})" if detalle else ""),
                codigo="clases_insuficientes",
            )

        tecnicas = validar_tecnicas(opciones.tecnicas)
        parametros = parametros_efectivos(tecnicas, opciones.parametros)
        for split in PARTICIONES:
            (ctx.temporal / split).mkdir(parents=True, exist_ok=True)

        contadores = {split: 0 for split in PARTICIONES}
        variantes_generadas = 0
        for descriptor in sorted(
            descriptores,
            key=lambda item: (item["subset"], item["class_label"], item["sample_id"]),
        ):
            clave = f"{descriptor['subset']}/{descriptor['sample_id']}"
            split = reparto.get(clave)
            if split is None:
                continue
            fila = clave_a_fila[clave]
            metadata = metadata_por_clave[clave]
            try:
                from ..clasificacion.importacion import cargar_secuencia_desde_indice

                secuencia = cargar_secuencia_desde_indice(fila, entrada)
            except Exception as error:  # noqa: BLE001 - contrato de muestra
                raise ErrorEtapa(
                    f"Keypoints o metadatos inválidos para {descriptor['sample_id']}: {error}",
                    codigo="keypoints_invalidos",
                ) from error

            class_slug = descriptor["class_slug"]
            dir_sample = (
                ctx.temporal
                / split
                / descriptor["subset"]
                / class_slug
                / descriptor["sample_id"]
            )
            _escribir_variante(
                secuencia=secuencia,
                metadata_origen=metadata,
                dir_variante=dir_sample / "original",
                raiz_salida=ctx.temporal,
                split=split,
                subset=descriptor["subset"],
                class_slug=class_slug,
                sample_id=descriptor["sample_id"],
                variante="original",
                variante_base=estrategia_base,
                parametros={
                    "tecnicas": [],
                    "parametros": {},
                    "sub_semilla": None,
                },
                graficos=opciones.graficos,
            )
            contadores[split] += 1
            variantes_generadas += 1
            if split != "entrenamiento" or not tecnicas:
                continue
            for muestra_aumentada in generar_aumentadas(
                secuencia,
                tecnicas,
                opciones.parametros,
                semilla=opciones.semilla,
                identidad=f"{descriptor['subset']}/{descriptor['sample_id']}",
            ):
                nombre_variante = "+".join(muestra_aumentada.tecnicas)
                _escribir_variante(
                    secuencia=muestra_aumentada.secuencia,
                    metadata_origen=metadata,
                    dir_variante=dir_sample / nombre_variante,
                    raiz_salida=ctx.temporal,
                    split=split,
                    subset=descriptor["subset"],
                    class_slug=class_slug,
                    sample_id=descriptor["sample_id"],
                    variante=nombre_variante,
                    variante_base=estrategia_base,
                    parametros={
                        "tecnicas": list(muestra_aumentada.tecnicas),
                        "parametros": {
                            tecnica: parametros.get(tecnica, {})
                            for tecnica in muestra_aumentada.tecnicas
                        },
                        "sub_semilla": int(muestra_aumentada.sub_semilla),
                    },
                    graficos=opciones.graficos,
                )
                variantes_generadas += 1

        ctx.entrada(entrada, "dataset")
        ctx.entrada(entrada / "manifest.json", "manifest")

        resumen_particiones = manifiesto_particiones.get("conteos") or {}
        ctx.manifest["configuration"] = {
            "aumentacion": {
                "tecnicas": tecnicas,
                "parametros": parametros,
                "semilla": opciones.semilla,
                "graficos": opciones.graficos,
                "particiones": {
                    "regla": opciones.particiones.regla,
                    "semilla": opciones.particiones.semilla,
                    "minimo_videos": opciones.particiones.minimo_videos,
                    "proporciones": opciones.particiones.proporciones,
                    "variante_base": estrategia_base,
                },
                "resultado": {
                    "muestras": contadores,
                    "variantes": variantes_generadas,
                    "clases": sorted(resumen_particiones.keys()),
                    "clases_excluidas": manifiesto_particiones.get("clases_excluidas") or [],
                    "hash_asignaciones": manifiesto_particiones.get("hash_asignaciones"),
                },
            }
        }
        ctx.completar(
            rutas_salida=[
                (ctx.salida, "dataset", None),
                (ctx.salida / "particiones.json", "archivo", None),
                *[
                    (ctx.salida / split, "directorio", None)
                    for split in PARTICIONES
                ],
            ]
        )
        return ctx.manifest
