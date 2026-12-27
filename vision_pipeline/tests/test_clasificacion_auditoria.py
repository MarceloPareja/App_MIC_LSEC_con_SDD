"""Pruebas de auditoría de hashes, manifiestos, etiquetas y procedencia."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from clasificacion_helpers import (
    CONFIG,
    crear_secuencia,
    escribir_keypoints,
    escribir_metadata,
)
from vision_pipeline.clasificacion.auditoria import auditar_dataset, slugificar
from vision_pipeline.clasificacion.datos import ErrorRutaNoAutorizada
from vision_pipeline.clasificacion.importacion import resolver_ruta_segura


class Escenario:
    """Genera un dataset_out sintético con originales y manifiesto autorizados."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.dataset = tmp_path / "dataset"
        self.out = tmp_path / "dataset_out"
        self.videos = self.dataset / "videos"
        self.videos.mkdir(parents=True)
        self.out.mkdir()
        self.manifiesto = self.dataset / "manifiesto.csv"
        self.filas_indice: list[dict[str, str]] = []
        self.filas_manifiesto: list[dict[str, str]] = []
        self._contador = 0

    def crear_caso(
        self,
        sample_id: str,
        *,
        subset: str = "lexical_level",
        variantes: tuple[str, ...] = ("uniform",),
        class_label: str = "1",
        label_raw: str | None = "Uno",
        label_clean: str | None = "1",
        label_source: str = "manifest",
        carpeta: str | None = None,
        video_bytes: bytes | None = None,
        video_nombre: str | None = None,
        metadata_sha: str | None = None,
        metadata_video_path: str | None = None,
        origin_id: str | None = None,
        frames_uniform: int = 12,
        escribir_en_manifiesto: bool = True,
        manifest_sample_id: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
        keypoints_path_especial: str | None = None,
    ) -> dict[str, Any]:
        self._contador += 1
        video_nombre = video_nombre or f"{sample_id}_{self._contador}.mp4"
        ruta_video = self.videos / video_nombre
        contenido = video_bytes if video_bytes is not None else (
            f"video-original-{sample_id}-{self._contador}".encode()
        )
        ruta_video.write_bytes(contenido)
        hash_real = hashlib.sha256(contenido).hexdigest()
        video_path = (
            metadata_video_path
            if metadata_video_path is not None
            else os.path.relpath(ruta_video, self.out)
        )
        carpeta = carpeta or class_label
        if subset == "lexical_level":
            base = self.out / "lexical_level" / class_label / sample_id
        else:
            base = self.out / "fruits_subset" / carpeta / sample_id
        extra = dict(extra_metadata or {})
        if origin_id:
            extra["origin_id"] = origin_id
        informacion: dict[str, Any] = {
            "sample_id": sample_id,
            "base": base,
            "ruta_video": ruta_video,
            "hash_real": hash_real,
            "filas": [],
        }
        for variante in variantes:
            n = frames_uniform if variante == "uniform" else 12
            secuencia = crear_secuencia(n, nombre=sample_id)
            kp = escribir_keypoints(
                base / variante / "keypoints.json",
                secuencia,
                sample_id=sample_id,
                subset=subset,
                class_label=class_label,
                variant=variante,
            )
            meta = escribir_metadata(
                base / variante / "metadata.json",
                sample_id=sample_id,
                subset=subset,
                class_label=class_label,
                variant=variante,
                video_path=video_path,
                video_sha256=metadata_sha if metadata_sha is not None else hash_real,
                extra=extra,
            )
            fila = {
                "sample_id": sample_id,
                "subset": subset,
                "class_label": class_label,
                "variant": variante,
                "status": "ok",
                "num_frames": str(n),
                "keypoints_path": keypoints_path_especial
                or str(kp.relative_to(self.out)),
                "metadata_path": str(meta.relative_to(self.out)),
                "processed_video_path": "",
            }
            self.filas_indice.append(fila)
            informacion["filas"].append(fila)
        if subset == "lexical_level" and escribir_en_manifiesto:
            self.filas_manifiesto.append(
                {
                    "sample_id": manifest_sample_id or sample_id,
                    "subset": subset,
                    "video_path": f"lexical_level/videos/{video_nombre}",
                    "label_raw": label_raw if label_raw is not None else "",
                    "label_clean": label_clean if label_clean is not None else "",
                    "label_source": label_source,
                    "video_sha256": hash_real,
                }
            )
        return informacion

    def escribir_archivos(self) -> None:
        columnas = [
            "sample_id",
            "subset",
            "class_label",
            "variant",
            "status",
            "num_frames",
            "keypoints_path",
            "metadata_path",
            "processed_video_path",
        ]
        with (self.out / "index.csv").open("w", encoding="utf-8", newline="") as f:
            escritor = csv.DictWriter(f, fieldnames=columnas)
            escritor.writeheader()
            escritor.writerows(self.filas_indice)
        columnas_m = [
            "sample_id",
            "subset",
            "video_path",
            "label_raw",
            "label_clean",
            "label_source",
            "video_sha256",
        ]
        with self.manifiesto.open("w", encoding="utf-8", newline="") as f:
            escritor = csv.DictWriter(f, fieldnames=columnas_m)
            escritor.writeheader()
            escritor.writerows(self.filas_manifiesto)

    def auditar(self, **kwargs) -> dict[str, Any]:
        self.escribir_archivos()
        kwargs.setdefault("raices_originales", [self.dataset])
        kwargs.setdefault("raiz_manifiestos", [self.manifiesto])
        datos_config = kwargs.pop("config", CONFIG)
        return auditar_dataset(self.out, config=datos_config, **kwargs)


def _por_clave(resultado: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (m["subset"], m["sample_id"]): m
        for m in resultado["muestras"]
    }


def _motivos(resultado: dict[str, Any], subset: str, sample_id: str) -> list[str]:
    muestra = _por_clave(resultado)[(subset, sample_id)]
    return [m.split(":")[0] for m in muestra["motivos"]]


def test_auditoria_une_manifiesto_hash_procedencia_y_variantes(tmp_path: Path):
    esc = Escenario(tmp_path)
    lex = esc.crear_caso(
        "lex1",
        subset="lexical_level",
        variantes=("uniform", "motion", "quality", "histogram"),
        class_label="1",
        label_raw="Uno",
        label_clean="1",
        label_source="filename_stem",
    )
    fruta = esc.crear_caso(
        "fruta1",
        subset="fruits_subset",
        variantes=("uniform", "motion"),
        class_label="Badea",
        carpeta="Badea",
    )
    salida = tmp_path / "inventario_dir"
    resultado = esc.auditar(salida=salida)

    assert (salida / "inventario.json").is_file()
    persistido = json.loads((salida / "inventario.json").read_text(encoding="utf-8"))
    assert persistido["resumen"] == resultado["resumen"]
    assert resultado["resumen"]["total_filas"] == 6
    assert resultado["resumen"]["elegibles"] == 6
    assert resultado["resumen"]["excluidas"] == 0

    muestras = _por_clave(resultado)
    for fila in lex["filas"]:
        muestra = muestras[("lexical_level", "lex1")]
        assert muestra["estado"] == "elegible"
        assert muestra["label_raw"] == "Uno"
        assert muestra["label_clean"] == "1"
        assert muestra["label_source"] == "filename_stem"
        assert muestra["video_sha256"] == lex["hash_real"]
    # Las cuatro variantes léxicas comparten grupo por sample_id y hash.
    ids_lex = {
        m["grupo_id"]
        for m in resultado["muestras"]
        if m["subset"] == "lexical_level" and m["sample_id"] == "lex1"
    }
    assert len(ids_lex) == 1
    grupo_lex = resultado["grupos"][next(iter(ids_lex))]
    assert set(grupo_lex["variantes"]) == {
        "uniform",
        "motion",
        "quality",
        "histogram",
    }
    assert grupo_lex["hashes"] == [lex["hash_real"]]
    assert grupo_lex["clases"] == ["1"]

    muestra_fruta = muestras[("fruits_subset", "fruta1")]
    assert muestra_fruta["estado"] == "elegible"
    assert muestra_fruta["carpeta"] == "Badea"
    assert muestra_fruta["label_raw"] == "Badea"
    assert muestra_fruta["label_clean"] == "badea"
    assert muestra_fruta["label_source"] == "carpeta"
    assert muestra_fruta["provenance"]["carpeta"] == {
        "carpeta": "Badea",
        "label_clean": "badea",
        "subset": "fruits_subset",
    }
    assert muestra_fruta["provenance"]["video"]["hash_calculado"] == fruta["hash_real"]
    assert resultado["clases"]["badea"]["videos_independientes"] == 1
    assert resultado["clases"]["badea"]["variantes_elegibles"] == 2
    # La limitación de generalización entre intérpretes queda declarada.
    assert any("interpretes" in texto for texto in resultado["limitaciones"])


def test_hash_discrepante_y_original_ausente_se_excluyen_sin_usar_processed(tmp_path: Path):
    esc = Escenario(tmp_path)
    esc.crear_caso(
        "hash_malo",
        subset="fruits_subset",
        class_label="Badea",
        metadata_sha="0" * 64,
    )
    ausente = esc.crear_caso(
        "sin_original",
        subset="fruits_subset",
        class_label="Badea",
        metadata_video_path="../dataset/videos/no-existe.mp4",
    )
    # processed.mp4 existe, pero no puede sustituir al original ausente.
    (ausente["base"] / "processed.mp4").write_bytes(b"procesado")
    resultado = esc.auditar()
    assert "hash_inconsistente" in _motivos(resultado, "fruits_subset", "hash_malo")
    assert "original_ausente" in _motivos(resultado, "fruits_subset", "sin_original")
    muestras = _por_clave(resultado)
    assert muestras[("fruits_subset", "hash_malo")]["estado"] == "excluida"
    assert muestras[("fruits_subset", "sin_original")]["estado"] == "excluida"
    assert resultado["resumen"]["elegibles"] == 0
    assert len(resultado["exclusiones"]) == 2


def test_rutas_escapadas_se_rechazan_en_indice_y_originales(tmp_path: Path):
    esc = Escenario(tmp_path)
    fuera = tmp_path / "fuera"
    fuera.mkdir()
    kp_fuera = escribir_keypoints(
        fuera / "keypoints.json",
        crear_secuencia(12, nombre="fuera"),
        sample_id="escapa_indice",
        subset="fruits_subset",
        class_label="Badea",
        variant="uniform",
    )
    esc.crear_caso(
        "escapa_indice",
        subset="fruits_subset",
        class_label="Badea",
        keypoints_path_especial=os.path.relpath(kp_fuera, esc.out),
    )
    video_fuera = fuera / "video.mp4"
    video_fuera.write_bytes(b"video-fuera")
    esc.crear_caso(
        "escapa_original",
        subset="fruits_subset",
        class_label="Badea",
        metadata_video_path=os.path.relpath(video_fuera, esc.out),
    )
    resultado = esc.auditar()
    motivos_indice = _motivos(resultado, "fruits_subset", "escapa_indice")
    assert "ruta_no_autorizada" in motivos_indice
    assert _por_clave(resultado)[("fruits_subset", "escapa_indice")]["estado"] == "excluida"
    motivos_original = _motivos(resultado, "fruits_subset", "escapa_original")
    assert "ruta_original_no_autorizada" in motivos_original
    assert _por_clave(resultado)[("fruits_subset", "escapa_original")]["estado"] == "excluida"

    # Verificación directa del adaptador de rutas.
    with pytest.raises(ErrorRutaNoAutorizada):
        resolver_ruta_segura(str(kp_fuera), esc.out)


def test_manifiesto_duplicado_ausente_y_etiqueta_inconsistente(tmp_path: Path):
    esc = Escenario(tmp_path)
    esc.crear_caso("dup_manifest", class_label="1", label_clean="1")
    esc.filas_manifiesto.append(dict(esc.filas_manifiesto[-1]))
    esc.crear_caso(
        "sin_manifest",
        class_label="1",
        label_raw="Uno",
        label_clean="1",
        escribir_en_manifiesto=False,
    )
    esc.crear_caso(
        "etiqueta_mala",
        class_label="1",
        label_raw="Dos",
        label_clean="2",
    )
    resultado = esc.auditar()
    assert "manifiesto_duplicado" in _motivos(resultado, "lexical_level", "dup_manifest")
    assert "manifiesto_ausente" in _motivos(resultado, "lexical_level", "sin_manifest")
    assert "etiqueta_inconsistente" in _motivos(resultado, "lexical_level", "etiqueta_mala")
    for sample_id in ("dup_manifest", "sin_manifest", "etiqueta_mala"):
        assert _por_clave(resultado)[("lexical_level", sample_id)]["estado"] == "excluida"


def test_uniform_ausente_o_invalido_excluye_antes_de_particionar(tmp_path: Path):
    esc = Escenario(tmp_path)
    esc.crear_caso(
        "sin_uniform",
        subset="fruits_subset",
        class_label="Badea",
        variantes=("motion",),
    )
    esc.crear_caso(
        "uniform_corto",
        subset="fruits_subset",
        class_label="Badea",
        frames_uniform=5,
    )
    resultado = esc.auditar()
    assert "uniform_ausente" in _motivos(resultado, "fruits_subset", "sin_uniform")
    assert "uniform_invalido" in _motivos(resultado, "fruits_subset", "uniform_corto")
    assert resultado["clases"]["badea"]["variantes_elegibles"] == 0
    assert resultado["clases"]["badea"]["variantes_excluidas"] == 2
    assert resultado["clases"]["badea"]["motivos_exclusion"]["uniform_ausente"] >= 1
    assert resultado["clases"]["badea"]["motivos_exclusion"]["uniform_invalido"] == 1


def test_variante_base_configurable_acepta_motion(tmp_path: Path):
    esc = Escenario(tmp_path)
    esc.crear_caso(
        "solo_motion",
        subset="fruits_subset",
        class_label="Badea",
        variantes=("motion",),
    )
    config = copy.deepcopy(CONFIG)
    config["particiones"]["variante_base"] = "motion"

    resultado = esc.auditar(config=config)

    muestra = _por_clave(resultado)[("fruits_subset", "solo_motion")]
    assert muestra["estado"] == "elegible"
    assert "motion_ausente" not in muestra["motivos"]
    assert "uniform_ausente" not in muestra["motivos"]


def test_variante_base_ausente_informa_la_variante_configurada(tmp_path: Path):
    esc = Escenario(tmp_path)
    esc.crear_caso(
        "solo_motion",
        subset="fruits_subset",
        class_label="Badea",
        variantes=("motion",),
    )
    config = copy.deepcopy(CONFIG)
    config["particiones"]["variante_base"] = "quality"

    resultado = esc.auditar(config=config)

    motivos = _motivos(resultado, "fruits_subset", "solo_motion")
    assert "quality_ausente" in motivos
    assert "uniform_ausente" not in motivos


def test_colision_entre_subconjuntos_requiere_equivalencia_revisada(tmp_path: Path):
    esc = Escenario(tmp_path)
    esc.crear_caso(
        "lex_badea",
        subset="lexical_level",
        class_label="badea",
        label_raw="Badea",
        label_clean="badea",
        label_source="manifest",
    )
    esc.crear_caso(
        "fruta_badea",
        subset="fruits_subset",
        class_label="Badea",
        carpeta="Badea",
    )
    resultado = esc.auditar()
    assert any(
        "equivalencia_sin_revisar" in m["motivos"]
        for m in resultado["muestras"]
    )
    assert resultado["resumen"]["elegibles"] == 0

    config = copy.deepcopy(CONFIG)
    config["equivalencias_revisadas"] = {"Badea": "badea", "badea": "badea"}
    esc2 = Escenario(tmp_path / "revisado")
    esc2.crear_caso(
        "lex_badea",
        subset="lexical_level",
        class_label="badea",
        label_raw="Badea",
        label_clean="badea",
        label_source="manifest",
    )
    esc2.crear_caso(
        "fruta_badea",
        subset="fruits_subset",
        class_label="Badea",
        carpeta="Badea",
    )
    revisado = esc2.auditar(config=config)
    assert revisado["resumen"]["elegibles"] == 2
    assert all(
        not any("equivalencia" in m for m in muestra["motivos"])
        for muestra in revisado["muestras"]
    )
    assert all(
        muestra["label_clean"] == "badea" for muestra in revisado["muestras"]
    )
    assert all(
        muestra["provenance"].get("equivalencia_revisada") is True
        for muestra in revisado["muestras"]
    )


def test_recodificaciones_con_origen_verificable_se_agrupan(tmp_path: Path):
    esc = Escenario(tmp_path)
    # Mismo origin_id, distinto contenido/hash y distinto sample_id.
    esc.crear_caso(
        "original",
        subset="fruits_subset",
        class_label="Badea",
        video_bytes=b"version-original",
        origin_id="obra-123",
    )
    esc.crear_caso(
        "recodificado",
        subset="fruits_subset",
        class_label="Badea",
        video_bytes=b"version-recodificada",
        origin_id="obra-123",
    )
    resultado = esc.auditar()
    grupos = {
        m["grupo_id"]
        for m in resultado["muestras"]
        if m["subset"] == "fruits_subset"
    }
    assert len(grupos) == 1
    grupo = resultado["grupos"][next(iter(grupos))]
    assert set(grupo["sample_ids"]) == {"original", "recodificado"}
    assert len(grupo["hashes"]) == 2
    assert grupo["origenes"] == ["obra-123"]
    assert any("origin_id" in evidencia for evidencia in grupo["evidencia"])
    assert resultado["clases"]["badea"]["videos_independientes"] == 1


def test_slugificar_es_estable_sin_acentos_ni_mayusculas():
    assert slugificar("Badea") == "badea"
    assert slugificar("  Niño  ") == "nino"
    assert slugificar("Plátano/Maduro") == "platano_maduro"
    assert slugificar("A__B") == "a_b"
