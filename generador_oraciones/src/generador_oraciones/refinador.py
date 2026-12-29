"""Contrato extensible para refinadores opcionales de oraciones (LLM futuro o nulo offline)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class RefinadorOracion(Protocol):
    """Interfaz desacoplada para refinar la oración producida por el motor determinista."""

    nombre: str

    def refinar(
        self,
        oracion_base: str,
        glosas_usadas: list[str],
        contexto: dict[str, Any],
    ) -> str:
        """Devuelve una versión refinada de la oración base en español."""
        ...


class RefinadorNulo:
    """Implementación por defecto 100 % offline que conserva intacta la oración determinista."""

    nombre: str = "ninguno"

    def refinar(
        self,
        oracion_base: str,
        glosas_usadas: list[str],
        contexto: dict[str, Any],
    ) -> str:
        return oracion_base
