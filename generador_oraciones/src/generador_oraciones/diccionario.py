"""Carga, normalización, búsqueda por alias y validación del diccionario de glosas LSEC."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from .modelos import DocumentoDiccionario, EntradaDiccionario, ErrorDiccionarioInvalido

RUTA_DICCIONARIO_DEFECTO = Path(__file__).resolve().parent / "datos" / "diccionario_glosas.json"


def normalizar_glosa(texto: str) -> str:
    """Convierte cualquier variante de glosa a identificador ASCII en minúsculas con guiones bajos."""
    if not isinstance(texto, str):
        return ""
    descompuesto = unicodedata.normalize("NFKD", texto)
    sin_marcas = "".join(c for c in descompuesto if not unicodedata.combining(c))
    en_minusculas = sin_marcas.lower().strip()
    limpio = re.sub(r"[^a-z0-9]+", "_", en_minusculas).strip("_")
    return limpio


class DiccionarioGlosas:
    """Índice en memoria de las glosas LSEC del dataset con resolución por alias."""

    def __init__(self, documento: DocumentoDiccionario) -> None:
        self._documento = documento
        self._por_id: dict[str, EntradaDiccionario] = {}
        self._por_alias: dict[str, str] = {}

        for entrada in documento.glosas:
            self._por_id[entrada.id] = entrada
            claves = [
                entrada.id,
                normalizar_glosa(entrada.etiqueta_dataset),
                normalizar_glosa(entrada.forma_espanol),
            ]
            claves.extend(normalizar_glosa(alias) for alias in entrada.aliases)
            for clave in claves:
                if clave and clave not in self._por_alias:
                    self._por_alias[clave] = entrada.id

    @property
    def documento(self) -> DocumentoDiccionario:
        return self._documento

    @property
    def entradas(self) -> list[EntradaDiccionario]:
        return list(self._documento.glosas)

    def __len__(self) -> int:
        return len(self._por_id)

    def buscar(self, texto: str | None) -> EntradaDiccionario | None:
        """Resuelve una glosa cruda, normalizada o alias a su EntradaDiccionario."""
        if not texto:
            return None
        clave = normalizar_glosa(texto)
        if not clave:
            return None
        if clave in self._por_id:
            return self._por_id[clave]
        id_resuelto = self._por_alias.get(clave)
        if id_resuelto:
            return self._por_id[id_resuelto]
        return None

    def filtrar(
        self,
        *,
        subconjunto: str | None = None,
        categoria: str | None = None,
        campo_semantico: str | None = None,
    ) -> list[EntradaDiccionario]:
        resultado = self.entradas
        if subconjunto:
            resultado = [e for e in resultado if subconjunto in e.subconjuntos]
        if categoria:
            resultado = [e for e in resultado if e.categoria_gramatical == categoria]
        if campo_semantico:
            resultado = [e for e in resultado if e.campo_semantico == campo_semantico]
        return resultado

    def validar(self, glosas_requeridas: set[str] | None = None) -> dict[str, Any]:
        """Verifica integridad estructural, limpieza de formas y cobertura opcional."""
        errores: list[str] = []
        subconjuntos: dict[str, int] = {"lexical_level": 0, "fruits_subset": 0}
        vistos: set[str] = set()

        for entrada in self._documento.glosas:
            if entrada.id in vistos:
                errores.append(f"Glosa duplicada: {entrada.id}")
            vistos.add(entrada.id)
            for sub in entrada.subconjuntos:
                subconjuntos[sub] = subconjuntos.get(sub, 0) + 1
            for marca in ("_", "+", "(1h)", "-HS"):
                if marca in entrada.forma_espanol:
                    errores.append(
                        f"Forma en español sucia en '{entrada.id}': '{entrada.forma_espanol}'"
                    )

        if glosas_requeridas is not None:
            normalizadas_req = {normalizar_glosa(g) for g in glosas_requeridas if normalizar_glosa(g)}
            faltantes = sorted(g for g in normalizadas_req if self.buscar(g) is None)
            if faltantes:
                errores.append(f"Faltan {len(faltantes)} glosas requeridas: {faltantes[:10]}")

        return {
            "valido": len(errores) == 0,
            "schema_version": self._documento.schema_version,
            "fuente_dataset": self._documento.fuente_dataset,
            "total_glosas": len(self._documento.glosas),
            "subconjuntos": subconjuntos,
            "errores": errores,
        }


_CACHE_DEFECTO: DiccionarioGlosas | None = None


def cargar_diccionario(ruta: Path | str | None = None) -> DiccionarioGlosas:
    """Carga y valida el diccionario léxico-gramatical desde disco (con caché para el de defecto)."""
    global _CACHE_DEFECTO
    if ruta is None and _CACHE_DEFECTO is not None:
        return _CACHE_DEFECTO

    ruta_resuelta = Path(ruta) if ruta is not None else RUTA_DICCIONARIO_DEFECTO
    if not ruta_resuelta.is_file():
        raise ErrorDiccionarioInvalido(f"No existe el archivo de diccionario: {ruta_resuelta}")

    try:
        datos = json.loads(ruta_resuelta.read_text(encoding="utf-8"))
        documento = DocumentoDiccionario.model_validate(datos)
    except Exception as exc:
        raise ErrorDiccionarioInvalido(f"Diccionario inválido en {ruta_resuelta}: {exc}") from exc

    diccionario = DiccionarioGlosas(documento)
    if ruta is None:
        _CACHE_DEFECTO = diccionario
    return diccionario
