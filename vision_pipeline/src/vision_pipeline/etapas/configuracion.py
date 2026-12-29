"""Configuración versionada de las cuatro etapas (``config/etapas.json``)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..dataset.config import VARIANTS
from ..flujos.aumentacion import parametros_efectivos, validar_tecnicas
from .comun import ErrorEtapa
from .manifests import ErrorSalidaNoAutorizada

RUTA_CONFIG_POR_DEFECTO = Path("config/etapas.json")
PERFILES_ENTRENAMIENTO = ("cpu", "gpu")
PERFILES_OFICIALES = (
    "preprocesamiento",
    "aumentacion",
    "entrenamiento-cpu",
    "entrenamiento-gpu",
    "inferencia",
)


class ErrorConfiguracionEtapa(ErrorEtapa):
    """La configuración de etapas no cumple el contrato."""

    def __init__(self, mensaje: str) -> None:
        super().__init__(mensaje, codigo="configuracion_invalida")


class RutaEtapaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entrada: Path
    salida: Path


class RutasConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base: Path = Path("..")
    preprocesamiento: RutaEtapaConfig
    aumentacion: RutaEtapaConfig
    entrenamiento: RutaEtapaConfig
    inferencia: RutaEtapaConfig


class RecursosPreprocesamientoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_uso_cpu: float = Field(default=0.75, gt=0.0, le=1.0)
    max_workers_auto: int = Field(default=4, ge=1)
    ram_por_worker_mb: int = Field(default=768, ge=128)
    ram_libre_reserva_mb: int = Field(default=2048, ge=0)

    @field_validator("max_uso_cpu", mode="before")
    @classmethod
    def _max_uso_cpu_valido(cls, valor: Any) -> float:
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            raise ValueError("preprocesamiento.recursos.max_uso_cpu debe ser numérico")
        numero = float(valor)
        if not math.isfinite(numero) or not (0.0 < numero <= 1.0):
            raise ValueError("preprocesamiento.recursos.max_uso_cpu debe estar en (0, 1]")
        return numero

    @field_validator("max_workers_auto", "ram_por_worker_mb", "ram_libre_reserva_mb", mode="before")
    @classmethod
    def _entero_estricto(cls, valor: Any) -> int:
        if isinstance(valor, bool) or not isinstance(valor, int):
            raise ValueError("el parámetro de recursos debe ser un entero")
        return valor


class ForwardFillConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    habilitado: bool = False
    umbral_confianza: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("habilitado", mode="before")
    @classmethod
    def _habilitado_booleano(cls, valor: Any) -> bool:
        if not isinstance(valor, bool):
            raise ValueError("preprocesamiento.forward_fill.habilitado debe ser booleano")
        return valor

    @field_validator("umbral_confianza", mode="before")
    @classmethod
    def _umbral_valido(cls, valor: Any) -> float:
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            raise ValueError("preprocesamiento.forward_fill.umbral_confianza debe ser numérico")
        numero = float(valor)
        if not math.isfinite(numero) or not (0.0 <= numero <= 1.0):
            raise ValueError(
                "preprocesamiento.forward_fill.umbral_confianza debe estar en [0, 1]"
            )
        return numero


class PreprocesamientoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_config: Path = Path("config/dataset.json")
    estrategia: str = "uniform"
    subconjuntos: list[str] = Field(
        default_factory=lambda: ["lexical_level", "fruits_subset"]
    )
    max_videos: int | None = Field(default=None, ge=0)
    workers: int | None = Field(default=None, ge=1)
    recursos: RecursosPreprocesamientoConfig = Field(
        default_factory=RecursosPreprocesamientoConfig
    )
    forward_fill: ForwardFillConfig = Field(default_factory=ForwardFillConfig)

    @field_validator("workers", mode="before")
    @classmethod
    def _workers_valido(cls, valor: Any) -> int | None:
        if valor is None:
            return None
        if isinstance(valor, bool) or not isinstance(valor, int):
            raise ValueError("preprocesamiento.workers debe ser un entero >= 1 o null")
        if valor < 1:
            raise ValueError("preprocesamiento.workers debe ser >= 1")
        return valor

    @field_validator("forward_fill", mode="before")
    @classmethod
    def _normalizar_forward_fill(cls, valor: Any) -> Any:
        if isinstance(valor, bool):
            return {"habilitado": valor}
        return valor

    @field_validator("estrategia")
    @classmethod
    def _estrategia_valida(cls, valor: str) -> str:
        if valor not in VARIANTS:
            raise ValueError(
                f"preprocesamiento.estrategia inválida: {valor!r}; "
                f"usa una de {', '.join(VARIANTS)}"
            )
        return valor

    @field_validator("subconjuntos")
    @classmethod
    def _subconjuntos_validos(cls, valores: list[str]) -> list[str]:
        permitidos = {"lexical_level", "fruits_subset"}
        if not valores:
            raise ValueError("preprocesamiento.subconjuntos no puede estar vacío")
        if len(set(valores)) != len(valores):
            raise ValueError("preprocesamiento.subconjuntos no puede repetirse")
        for valor in valores:
            if valor not in permitidos:
                raise ValueError(
                    f"Subconjunto desconocido {valor!r}; admite {sorted(permitidos)}"
                )
        return valores


class ParticionesAumentacionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    minimo_videos: int = Field(default=2, ge=2)
    semilla: int = 42
    regla: Literal["heredada", "proporciones"] = "proporciones"
    proporciones: dict[str, float] | None = None
    variante_base: str = "uniform"

    @field_validator("proporciones")
    @classmethod
    def _proporciones(cls, valor: dict[str, float] | None) -> dict[str, float] | None:
        if valor is None:
            return None
        claves = {"entrenamiento", "validacion", "prueba"}
        if set(valor) != claves:
            raise ValueError(
                "particiones.proporciones debe tener entrenamiento, validacion y prueba"
            )
        for clave, numero in valor.items():
            if isinstance(numero, bool) or not isinstance(numero, (int, float)):
                raise ValueError(f"proporciones.{clave} debe ser numérico")
            if not math.isfinite(float(numero)) or not 0.0 <= float(numero) <= 1.0:
                raise ValueError(f"proporciones.{clave} debe estar en [0, 1]")
        if abs(sum(float(v) for v in valor.values()) - 1.0) > 1e-6:
            raise ValueError("particiones.proporciones debe sumar 1")
        if valor["entrenamiento"] <= 0 or valor["prueba"] <= 0:
            raise ValueError("entrenamiento y prueba deben ser mayores que 0")
        return {k: float(v) for k, v in valor.items()}

    @model_validator(mode="after")
    def _validar(self) -> "ParticionesAumentacionConfig":
        if self.regla == "proporciones" and self.proporciones is None:
            raise ValueError("particiones.proporciones es obligatorio con regla='proporciones'")
        if self.variante_base not in VARIANTS:
            raise ValueError(f"particiones.variante_base inválida: {self.variante_base!r}")
        return self


class AumentacionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tecnicas: list[str] = Field(default_factory=list)
    parametros: dict[str, dict[str, Any]] = Field(default_factory=dict)
    semilla: int = 42
    graficos: bool = True
    workers: int | None = Field(default=None, ge=1)
    particiones: ParticionesAumentacionConfig = Field(
        default_factory=ParticionesAumentacionConfig
    )

    @model_validator(mode="after")
    def _validar(self) -> "AumentacionConfig":
        validar_tecnicas(self.tecnicas)
        parametros_efectivos(self.tecnicas, self.parametros)
        return self


class EntrenamientoEtapaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    perfil: Literal["cpu", "gpu"] = "cpu"
    config_clasificacion: Path = Path("config/clasificacion.json")
    epocas: int = Field(default=20, ge=1)
    lote: int = Field(default=8, ge=1)
    tasa_aprendizaje: float = Field(default=0.001, gt=0)
    modo: Literal["puntos", "regiones"] = "puntos"
    version_modelo: str = "glosas-1"
    semilla: int = 42
    graficos: bool = True
    workers: int | None = Field(default=None, ge=1)

    @field_validator("tasa_aprendizaje")
    @classmethod
    def _tasa_finita(cls, valor: float) -> float:
        if not math.isfinite(valor) or valor <= 0:
            raise ValueError("entrenamiento.tasa_aprendizaje debe ser finita y > 0")
        return valor

    @field_validator("version_modelo")
    @classmethod
    def _version_no_vacia(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError("entrenamiento.version_modelo no puede estar vacío")
        return valor


class InferenciaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    estrategia: str = "uniform"
    videos: list[str] = Field(default_factory=list)

    @field_validator("estrategia")
    @classmethod
    def _estrategia(cls, valor: str) -> str:
        if valor not in VARIANTS:
            raise ValueError(f"inferencia.estrategia inválida: {valor!r}")
        return valor


class ConfiguracionEtapas(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    rutas: RutasConfig
    preprocesamiento: PreprocesamientoConfig = Field(
        default_factory=PreprocesamientoConfig
    )
    aumentacion: AumentacionConfig = Field(default_factory=AumentacionConfig)
    entrenamiento: EntrenamientoEtapaConfig = Field(
        default_factory=EntrenamientoEtapaConfig
    )
    inferencia: InferenciaConfig = Field(default_factory=InferenciaConfig)


@dataclass(frozen=True)
class RutasResueltas:
    config_dir: Path
    base_manifest: Path
    preprocesamiento_entrada: Path
    preprocesamiento_salida: Path
    aumentacion_entrada: Path
    aumentacion_salida: Path
    entrenamiento_entrada: Path
    entrenamiento_salida: Path
    inferencia_entrada: Path
    inferencia_salida: Path

    def entrada(self, etapa: str) -> Path:
        return getattr(self, f"{etapa}_entrada")

    def salida(self, etapa: str) -> Path:
        return getattr(self, f"{etapa}_salida")


def validar_configuracion_etapas(datos: Any) -> ConfiguracionEtapas:
    if isinstance(datos, ConfiguracionEtapas):
        return datos
    try:
        return ConfiguracionEtapas.model_validate(datos)
    except Exception as error:  # pydantic ValidationError
        raise ErrorConfiguracionEtapa(f"Configuración de etapas inválida: {error}") from error


def cargar_config_etapas(ruta: str | Path = RUTA_CONFIG_POR_DEFECTO) -> ConfiguracionEtapas:
    ruta_config = Path(ruta)
    if not ruta_config.is_file():
        raise FileNotFoundError(f"No existe el archivo de configuración de etapas: {ruta_config}")
    try:
        datos = json.loads(ruta_config.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ErrorConfiguracionEtapa(
            f"config/etapas.json inválido en {ruta_config}: {error}"
        ) from error
    return validar_configuracion_etapas(datos)


def _resolver(base_dir: Path, ruta: Path) -> Path:
    return (base_dir / ruta).resolve() if not ruta.is_absolute() else ruta.resolve()


def resolver_rutas(
    config: ConfiguracionEtapas,
    *,
    base_dir: str | Path | None = None,
) -> RutasResueltas:
    base = (
        Path(base_dir).expanduser().resolve()
        if base_dir is not None
        else Path.cwd().resolve()
    )
    rutas = config.rutas
    return RutasResueltas(
        config_dir=base,
        base_manifest=_resolver(base, rutas.base),
        preprocesamiento_entrada=_resolver(base, rutas.preprocesamiento.entrada),
        preprocesamiento_salida=_resolver(base, rutas.preprocesamiento.salida),
        aumentacion_entrada=_resolver(base, rutas.aumentacion.entrada),
        aumentacion_salida=_resolver(base, rutas.aumentacion.salida),
        entrenamiento_entrada=_resolver(base, rutas.entrenamiento.entrada),
        entrenamiento_salida=_resolver(base, rutas.entrenamiento.salida),
        inferencia_entrada=_resolver(base, rutas.inferencia.entrada),
        inferencia_salida=_resolver(base, rutas.inferencia.salida),
    )


def confirmar_salida_configurada(
    salida: str | Path,
    *,
    etapa: str,
    config: ConfiguracionEtapas,
    base_dir: str | Path | None = None,
) -> Path:
    """Rechaza cualquier reemplazo que no coincida con la salida configurada."""

    rutas = resolver_rutas(config, base_dir=base_dir)
    esperada = rutas.salida(etapa)
    destino = Path(salida).resolve()
    if destino != esperada:
        raise ErrorSalidaNoAutorizada(
            f"La salida {destino} no coincide con la salida configurada de "
            f"{etapa}: {esperada}"
        )
    return destino
