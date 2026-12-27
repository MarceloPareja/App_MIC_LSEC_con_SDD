"""Auditoría de etiquetas, hashes, procedencia y disponibilidad de muestras."""

from __future__ import annotations

import csv
import hashlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .datos import ErrorClasificacion, Muestra, cargar_configuracion
from .importacion import (
    cargar_indice,
    cargar_keypoints,
    cargar_metadatos,
    resolver_ruta_en_raices,
    resolver_ruta_segura,
    sha256_archivo,
)

ESQUEMA_INVENTARIO = "clasificacion.inventario/1.0"
SUBSETS_PERMITIDOS = ("lexical_level", "fruits_subset")


def slugificar(texto: str) -> str:
    """Convierte una etiqueta a slug estable sin acentos ni mayúsculas."""

    normalizado = unicodedata.normalize("NFKD", texto)
    sin_acentos = "".join(c for c in normalizado if not unicodedata.combining(c))
    caracteres = [
        c.lower() if (c.isalnum() or c == "_") else "_" for c in sin_acentos.strip()
    ]
    slug = "".join(caracteres)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")


def cargar_manifiesto_lexico(
    ruta: str | Path,
) -> tuple[dict[str, dict[str, str]], set[str]]:
    """Lee el manifiesto léxico; devuelve registros únicos y sample_id duplicados."""

    archivo = Path(ruta)
    if not archivo.is_file():
        raise FileNotFoundError(f"No existe el manifiesto léxico: {archivo}")
    registros: dict[str, dict[str, str]] = {}
    duplicados: set[str] = set()
    with archivo.open("r", encoding="utf-8-sig", newline="") as manejador:
        lector = csv.DictReader(manejador)
        columnas = set(lector.fieldnames or [])
        for requerida in ("sample_id", "label_raw", "label_clean"):
            if requerida not in columnas:
                raise ValueError(f"Manifiesto léxico sin columna {requerida}")
        for fila in lector:
            sample_id = (fila.get("sample_id") or "").strip()
            if not sample_id:
                continue
            if sample_id in registros:
                duplicados.add(sample_id)
            else:
                registros[sample_id] = dict(fila)
    return registros, duplicados


def _a_lista_raices(valor: str | Path | Iterable[str | Path] | None) -> list[Path]:
    if valor is None:
        return []
    if isinstance(valor, (str, Path)):
        return [Path(valor)]
    return [Path(v) for v in valor]


def _resolver_raices_config(
    config: dict[str, Any],
    raices_originales: str | Path | Iterable[str | Path] | None,
    raiz_manifiestos: str | Path | Iterable[str | Path] | None,
    base: Path,
) -> tuple[list[Path], list[Path]]:
    cfg = config.get("raices_para_auditoria", {})
    originales = _a_lista_raices(
        raices_originales
        if raices_originales is not None
        else cfg.get("raices_originales", [])
    )
    manifiestos = _a_lista_raices(
        raiz_manifiestos
        if raiz_manifiestos is not None
        else cfg.get("raiz_manifiestos", [])
    )
    if not originales and raiz_manifiestos is None and not cfg:
        originales = []
    # Las rutas relativas de configuración se resuelven contra la raíz indicada.
    def _absolutas(lista: list[Path]) -> list[Path]:
        return [p if p.is_absolute() else (base / p) for p in lista]

    return _absolutas(originales), _absolutas(manifiestos)


def _leer_manifiestos(
    raices_manifiestos: list[Path],
) -> tuple[dict[str, dict[str, str]], set[str], list[str]]:
    registros: dict[str, dict[str, str]] = {}
    duplicados: set[str] = set()
    errores: list[str] = []
    for raiz in raices_manifiestos:
        if raiz.is_file():
            archivos = [raiz]
        elif raiz.is_dir():
            archivos = sorted(raiz.glob("*manifest*.csv"))
        else:
            errores.append(f"No existe raíz de manifiestos: {raiz}")
            continue
        for archivo in archivos:
            try:
                nuevos, dups = cargar_manifiesto_lexico(archivo)
            except Exception as error:
                errores.append(f"{archivo}: {error}")
                continue
            for sample_id, fila in nuevos.items():
                if sample_id in registros:
                    duplicados.add(sample_id)
                else:
                    registros[sample_id] = fila
            duplicados.update(dups)
    return registros, duplicados, errores


def _validar_variante(
    filas: list[dict[str, Any]],
    raiz_salidas: Path,
    variante_base: str,
) -> tuple[bool, str | None]:
    """Comprueba que exista la variante base y sea estructuralmente válida."""

    candidatas = [f for f in filas if f.get("variant") == variante_base]
    if not candidatas:
        return False, f"{variante_base}_ausente"
    fila = candidatas[0]
    try:
        ruta_kp = resolver_ruta_segura(
            fila["keypoints_path"],
            raiz_salidas,
            debe_existir=True,
            descripcion=f"keypoints {variante_base}",
        )
        ruta_meta = resolver_ruta_segura(
            fila["metadata_path"],
            raiz_salidas,
            debe_existir=True,
            descripcion=f"metadata {variante_base}",
        )
        cargar_metadatos(ruta_meta, raiz_salidas)
        secuencia = cargar_keypoints(
            ruta_kp,
            raiz_salidas,
            sample_id=str(fila["sample_id"]),
            subset=str(fila["subset"]),
            variante=variante_base,
        )
        if not 10 <= len(secuencia.cuadros) <= 15:
            return False, f"{variante_base}_invalido"
        return True, None
    except Exception:
        return False, f"{variante_base}_invalido"


def _validar_uniforme(
    filas: list[dict[str, Any]],
    raiz_salidas: Path,
) -> tuple[bool, str | None]:
    """Compatibilidad para consumidores que mantienen la política 006."""

    return _validar_variante(filas, raiz_salidas, "uniform")


class _UnionFind:
    def __init__(self, claves: list[int]) -> None:
        self.padre = {clave: clave for clave in claves}

    def buscar(self, x: int) -> int:
        while self.padre[x] != x:
            self.padre[x] = self.padre[self.padre[x]]
            x = self.padre[x]
        return x

    def unir(self, a: int, b: int) -> None:
        ra, rb = self.buscar(a), self.buscar(b)
        if ra != rb:
            if ra < rb:
                self.padre[rb] = ra
            else:
                self.padre[ra] = rb


def _resolver_equivalencias(
    muestras: list[Muestra],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Aplica el mapa revisado y excluye colisiones de slug sin revisión."""

    equivalencias = config.get("equivalencias_revisadas", {})
    if not isinstance(equivalencias, dict):
        equivalencias = {}
    alias = {str(k): str(v) for k, v in equivalencias.items()}
    registros: list[dict[str, Any]] = []
    for muestra in muestras:
        limpia = muestra.label_clean or ""
        clave = limpia
        if muestra.label_raw and muestra.label_raw in alias:
            clave = muestra.label_raw
        elif limpia in alias:
            clave = limpia
        resuelta = alias.get(clave, limpia)
        revisada = resuelta != limpia or clave in alias
        muestra.label_clean = resuelta
        if revisada:
            muestra.provenance["equivalencia_revisada"] = True
            muestra.label_source = (muestra.label_source or "") + "+equivalencia_revisada"
        registros.append(
            {
                "muestra": muestra,
                "slug": slugificar(resuelta),
                "label": resuelta,
                "subset": muestra.subset,
                "raw": muestra.label_raw or "",
                "revisada": revisada,
                "clave_original": clave,
            }
        )
    por_slug: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for registro in registros:
        por_slug[registro["slug"]].append(registro)
    for slug, grupo in por_slug.items():
        if not slug:
            continue
        etiquetas = {r["label"] for r in grupo}
        subsets = {r["subset"] for r in grupo}
        raws = {r["raw"] for r in grupo}
        if len(etiquetas) > 1 or len(subsets) > 1:
            # Si todas las claves originales fueron revisadas y convergen a una
            # única etiqueta, la equivalencia está autorizada.
            if len(etiquetas) == 1 and all(r["revisada"] for r in grupo):
                continue
            for r in grupo:
                if "equivalencia_sin_revisar" not in r["muestra"].motivos:
                    r["muestra"].motivos.append("equivalencia_sin_revisar")
    return registros


def auditar_dataset(
    raiz_salidas: str | Path,
    *,
    raices_originales: str | Path | Iterable[str | Path] | None = None,
    raiz_manifiestos: str | Path | Iterable[str | Path] | None = None,
    ruta_indice: str | Path | None = None,
    config: dict[str, Any] | None = None,
    salida: str | Path | None = None,
    base_raices: str | Path | None = None,
    max_muestras: int | None = None,
) -> dict[str, Any]:
    """Audita el dataset y devuelve un inventario con exclusiones y grupos."""

    datos_config = config if config is not None else cargar_configuracion()
    raiz = Path(raiz_salidas).expanduser().resolve()
    base = Path(base_raices).expanduser().resolve() if base_raices is not None else Path.cwd().resolve()
    origenes_cfg, manifiestos_cfg = _resolver_raices_config(
        datos_config, raices_originales, raiz_manifiestos, base
    )
    # Las rutas explícitas relativas se interpretan relativas a la base indicada.
    origenes = [
        p if p.is_absolute() else (base / p).resolve() for p in origenes_cfg
    ]
    manifiestos = [
        p if p.is_absolute() else (base / p).resolve() for p in manifiestos_cfg
    ]
    manifiestos_regs, manifiestos_dups, errores_manifiestos = _leer_manifiestos(manifiestos)
    filas = cargar_indice(raiz, ruta_indice=ruta_indice, validar_existencia=False)
    if max_muestras is not None:
        filas = filas[: max(0, int(max_muestras))]
    variante_base = str(datos_config.get("particiones", {}).get("variante_base", "uniform"))
    # Pre-scan de la variante base por (subset, sample_id).
    filas_por_muestra: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for fila in filas:
        filas_por_muestra[(str(fila.get("subset")), str(fila.get("sample_id")))].append(fila)
    variante_base_cache: dict[tuple[str, str], tuple[bool, str | None]] = {}
    for clave, grupo_filas in filas_por_muestra.items():
        variante_base_cache[clave] = _validar_variante(grupo_filas, raiz, variante_base)

    muestras: list[Muestra] = []
    for fila in filas:
        sample_id = str(fila.get("sample_id"))
        subset = str(fila.get("subset"))
        variante = str(fila.get("variant"))
        class_label = str(fila.get("class_label") or "")
        muestra = Muestra(
            sample_id=sample_id,
            subset=subset,
            variante=variante,
            class_label=class_label,
            keypoints_path=str(fila.get("keypoints_path") or ""),
            metadata_path=str(fila.get("metadata_path") or ""),
            raiz_salidas=str(raiz),
            signer_id=(fila.get("signer_id") or None),
        )
        motivos: list[str] = muestra.motivos
        if subset not in SUBSETS_PERMITIDOS:
            motivos.append("subset_no_permitido")
        if variante not in ("uniform", "motion", "quality", "histogram"):
            motivos.append("variante_desconocida")
        # Resolver y cargar artefactos.
        metadata: dict[str, Any] | None = None
        try:
            ruta_kp = resolver_ruta_segura(
                fila.get("keypoints_path"),
                raiz,
                debe_existir=True,
                descripcion="keypoints_path",
            )
            ruta_meta = resolver_ruta_segura(
                fila.get("metadata_path"),
                raiz,
                debe_existir=True,
                descripcion="metadata_path",
            )
        except FileNotFoundError:
            motivos.append("archivo_ausente")
            ruta_kp = ruta_meta = None
        except ErrorClasificacion as error:
            motivos.append(f"ruta_no_autorizada: {error}")
            ruta_kp = ruta_meta = None
        if ruta_meta is not None:
            try:
                metadata = cargar_metadatos(ruta_meta, raiz)
                muestra.metadata_version = metadata["version"]
                if (
                    metadata["sample_id"] != sample_id
                    or metadata["subset"] != subset
                    or (metadata["variant"] is not None and metadata["variant"] != variante)
                ):
                    motivos.append("identidad_metadatos_inconsistente")
                if metadata.get("class_label") is not None:
                    muestra.class_label = str(metadata["class_label"])
            except Exception:
                motivos.append("metadatos_invalidos")
        if ruta_kp is not None:
            try:
                secuencia = cargar_keypoints(
                    ruta_kp,
                    raiz,
                    sample_id=sample_id,
                    subset=subset,
                    variante=variante,
                )
                muestra.keypoints_version = secuencia.keypoints_version
                if metadata is not None and metadata.get("class_label") is not None:
                    if secuencia.class_label != metadata.get("class_label"):
                        motivos.append("identidad_metadatos_inconsistente")
                if not 10 <= len(secuencia.cuadros) <= 15:
                    motivos.append("cuadros_insuficientes")
            except Exception:
                motivos.append("keypoints_invalidos")
        # Etiquetas.
        registro_manifiesto: dict[str, str] | None = None
        if subset == "lexical_level":
            if sample_id in manifiestos_dups:
                motivos.append("manifiesto_duplicado")
            registro_manifiesto = manifiestos_regs.get(sample_id)
            if registro_manifiesto is None:
                motivos.append("manifiesto_ausente")
            else:
                muestra.label_raw = registro_manifiesto.get("label_raw")
                muestra.label_clean = registro_manifiesto.get("label_clean")
                muestra.label_source = registro_manifiesto.get("label_source", "manifest")
                muestra.provenance["manifiesto"] = {
                    "label_raw": muestra.label_raw,
                    "label_clean": muestra.label_clean,
                    "label_source": muestra.label_source,
                    "subset": subset,
                }
                esperada = (registro_manifiesto.get("label_clean") or "").strip()
                if class_label.strip() != esperada or (
                    muestra.class_label and muestra.class_label.strip() != esperada
                ):
                    motivos.append("etiqueta_inconsistente")
        elif subset == "fruits_subset":
            partes = Path(str(fila.get("metadata_path") or "")).parts
            carpeta = None
            if subset in partes:
                indice_subset = partes.index(subset)
                if len(partes) > indice_subset + 1:
                    carpeta = partes[indice_subset + 1]
            if not carpeta:
                motivos.append("carpeta_ausente")
            else:
                muestra.carpeta = carpeta
                muestra.label_raw = carpeta
                muestra.label_clean = slugificar(carpeta)
                muestra.label_source = "carpeta"
                muestra.provenance["carpeta"] = {
                    "carpeta": carpeta,
                    "label_clean": muestra.label_clean,
                    "subset": subset,
                }
                if slugificar(class_label) != muestra.label_clean or (
                    muestra.class_label
                    and slugificar(muestra.class_label) != muestra.label_clean
                ):
                    motivos.append("etiqueta_inconsistente")
        # Verificar la variante base declarada por la configuración.
        variante_ok, variante_motivo = variante_base_cache.get(
            (subset, sample_id), (False, f"{variante_base}_ausente")
        )
        if not variante_ok and variante_motivo and variante_motivo not in motivos:
            motivos.append(variante_motivo)
        # Verificar video original y hash.
        if metadata is not None and metadata.get("video_path"):
            try:
                ruta_video = resolver_ruta_en_raices(
                    metadata["video_path"],
                    raiz,
                    origenes,
                    debe_existir=True,
                    descripcion="video original",
                )
                hash_calculado = sha256_archivo(ruta_video)
                muestra.video_sha256 = hash_calculado
                muestra.video_path = str(ruta_video)
                hashes_esperados: list[str] = []
                if metadata.get("video_sha256"):
                    hashes_esperados.append(str(metadata["video_sha256"]))
                if registro_manifiesto and registro_manifiesto.get("video_sha256"):
                    hashes_esperados.append(str(registro_manifiesto["video_sha256"]))
                if hashes_esperados and len(set(hashes_esperados)) > 1:
                    motivos.append("hash_registrado_inconsistente")
                if any(h != hash_calculado for h in set(hashes_esperados)):
                    motivos.append("hash_inconsistente")
                muestra.provenance["video"] = {
                    "video_path_registrado": metadata.get("video_path"),
                    "hash_calculado": hash_calculado,
                    "hashes_registrados": hashes_esperados,
                }
            except ErrorClasificacion:
                motivos.append("ruta_original_no_autorizada")
            except FileNotFoundError:
                motivos.append("original_ausente")
            except OSError:
                motivos.append("original_no_legible")
        else:
            if metadata is not None:
                motivos.append("video_original_no_declarado")
        if metadata is not None:
            origen_id = metadata["raw"].get("origin_id") or metadata["raw"].get("origen_id")
            if origen_id:
                muestra.origen_id = str(origen_id)
            evidencia = metadata["raw"].get("evidencia_origen")
            if evidencia:
                muestra.evidencia_origen = str(evidencia)
            elif origen_id:
                muestra.evidencia_origen = "origin_id_metadatos"
        muestras.append(muestra)

    _resolver_equivalencias(muestras, datos_config)
    for muestra in muestras:
        if muestra.motivos:
            muestra.estado = "excluida"
        else:
            muestra.estado = "elegible"

    # Agrupar globalmente por hash, origen verificado y variantes del mismo sample.
    uf = _UnionFind(list(range(len(muestras))))
    por_hash: dict[str, int] = {}
    por_origen: dict[str, int] = {}
    por_sample: dict[tuple[str, str], int] = {}
    for i, muestra in enumerate(muestras):
        if muestra.video_sha256:
            if muestra.video_sha256 in por_hash:
                uf.unir(i, por_hash[muestra.video_sha256])
            else:
                por_hash[muestra.video_sha256] = i
        if muestra.origen_id:
            if muestra.origen_id in por_origen:
                uf.unir(i, por_origen[muestra.origen_id])
            else:
                por_origen[muestra.origen_id] = i
        clave_sample = (muestra.subset, muestra.sample_id)
        if clave_sample in por_sample:
            uf.unir(i, por_sample[clave_sample])
        else:
            por_sample[clave_sample] = i
    componentes: dict[int, list[Muestra]] = defaultdict(list)
    for i, muestra in enumerate(muestras):
        componentes[uf.buscar(i)].append(muestra)
    grupos: dict[str, dict[str, Any]] = {}
    usados: set[str] = set()
    for _, miembros in componentes.items():
        hashes = sorted({m.video_sha256 for m in miembros if m.video_sha256})
        origenes = sorted({m.origen_id for m in miembros if m.origen_id})
        base_id = hashes[0][:16] if hashes else (
            hashlib.sha256(origenes[0].encode("utf-8")).hexdigest()[:16] if origenes else "sin_hash"
        )
        grupo_id = f"grupo_{base_id}"
        sufijo = 2
        while grupo_id in usados:
            grupo_id = f"grupo_{base_id}_{sufijo}"
            sufijo += 1
        usados.add(grupo_id)
        for m in miembros:
            m.grupo_id = grupo_id
        elegibles = [m for m in miembros if m.estado == "elegible"]
        grupos[grupo_id] = {
            "grupo_id": grupo_id,
            "hashes": hashes,
            "origenes": origenes,
            "sample_ids": sorted({m.sample_id for m in miembros}),
            "subsets": sorted({m.subset for m in miembros}),
            "variantes": sorted({m.variante for m in miembros}),
            "clases": sorted({m.label_clean or "" for m in elegibles if m.label_clean}),
            "clases_todas": sorted({m.label_clean or "" for m in miembros if m.label_clean}),
            "variantes_elegibles": sorted({m.variante for m in elegibles}),
            "evidencia": sorted(
                {m.evidencia_origen for m in miembros if m.evidencia_origen}
            ),
            "evidencia_por_variante": {
                f"{m.subset}/{m.sample_id}/{m.variante}": m.evidencia_origen
                or ("hash" if m.video_sha256 else "sin_evidencia")
                for m in miembros
            },
            "elegible": bool(elegibles),
        }
    # Resumen por clase y exclusiones.
    clases: dict[str, dict[str, Any]] = {}
    for muestra in muestras:
        etiqueta = muestra.label_clean or "(sin_etiqueta)"
        entrada = clases.setdefault(
            etiqueta,
            {
                "label_clean": etiqueta,
                "subsets": set(),
                "variantes_elegibles": 0,
                "variantes_excluidas": 0,
                "grupos_elegibles": set(),
                "motivos": {},
            },
        )
        entrada["subsets"].add(muestra.subset)
        if muestra.estado == "elegible":
            entrada["variantes_elegibles"] += 1
            if muestra.grupo_id:
                entrada["grupos_elegibles"].add(muestra.grupo_id)
        else:
            entrada["variantes_excluidas"] += 1
            for motivo in muestra.motivos:
                clave_motivo = motivo.split(":")[0]
                entrada["motivos"][clave_motivo] = entrada["motivos"].get(clave_motivo, 0) + 1
    resumen_clases = {
        etiqueta: {
            "label_clean": etiqueta,
            "subsets": sorted(info["subsets"]),
            "videos_independientes": len(info["grupos_elegibles"]),
            "variantes_elegibles": info["variantes_elegibles"],
            "variantes_excluidas": info["variantes_excluidas"],
            "motivos_exclusion": info["motivos"],
        }
        for etiqueta, info in sorted(clases.items())
    }
    exclusiones = [
        {
            "sample_id": m.sample_id,
            "subset": m.subset,
            "variante": m.variante,
            "motivos": list(m.motivos),
        }
        for m in muestras
        if m.estado == "excluida"
    ]
    inventario: dict[str, Any] = {
        "esquema": ESQUEMA_INVENTARIO,
        "raiz_salidas": str(raiz),
        "raices_originales": [str(p) for p in origenes],
        "raiz_manifiestos": [str(p) for p in manifiestos],
        "errores_manifiestos": errores_manifiestos,
        "muestras": [m.model_dump() for m in muestras],
        "grupos": grupos,
        "clases": resumen_clases,
        "exclusiones": exclusiones,
        "resumen": {
            "total_filas": len(muestras),
            "elegibles": sum(1 for m in muestras if m.estado == "elegible"),
            "excluidas": len(exclusiones),
            "grupos": len(grupos),
            "clases": len(resumen_clases),
        },
        "limitaciones": [
            "La evaluacion por video no demuestra generalizacion entre interpretes.",
            "Sin procedencia comun, el hash no detecta todas las recodificaciones.",
        ],
    }
    if salida is not None:
        destino = Path(salida)
        if destino.suffix.lower() == ".json":
            ruta_salida = destino
        else:
            destino.mkdir(parents=True, exist_ok=True)
            ruta_salida = destino / "inventario.json"
        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        ruta_salida.write_text(
            json.dumps(inventario, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return inventario
