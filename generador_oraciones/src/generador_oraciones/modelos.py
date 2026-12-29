"""Modelos de dominio Pydantic v2 y excepciones del generador de oraciones LSEC."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CategoriaGramatical = Literal[
    "verbo",
    "sustantivo",
    "adjetivo",
    "adverbio",
    "numeral",
    "cuantificador",
    "negacion",
    "interrogativo",
    "temporal",
    "frase_hecha",
    "conector",
    "pronombre",
    "letra",
]

EstadoModelo = Literal["reconocido", "indeterminado", "invalido", "omitida", "error"]
EstadoOracion = Literal["ok", "low_confidence", "indeterminado"]
FormatoOrigen = Literal[
    "modelo_lstm_002",
    "vision_pipeline",
    "vision_pipeline_lote",
    "canonico",
]


class ErrorGeneradorOraciones(Exception):
    """Error base del paquete generador_oraciones."""


class ErrorEntradaInvalida(ErrorGeneradorOraciones):
    """La carga JSON/JSONL recibida no cumple ningún contrato admitido."""


class ErrorDiccionarioInvalido(ErrorGeneradorOraciones):
    """El diccionario de glosas es inválido o inconsistente."""


class ErrorRecuperableGeneracion(ErrorGeneradorOraciones):
    """Fallo transitorio elegible para reintento con la misma carga (RQF 3)."""


class EntradaDiccionario(BaseModel):
    """Definición léxico-gramatical de una glosa del dataset LSEC."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9]+(_[a-z0-9]+)*$")
    etiqueta_dataset: str = Field(min_length=1)
    subconjuntos: list[Literal["lexical_level", "fruits_subset"]] = Field(min_length=1)
    forma_espanol: str = Field(min_length=1)
    categoria_gramatical: CategoriaGramatical
    genero: Literal["m", "f", "invariable"] | None = None
    numero: Literal["sg", "pl", "invariable"] | None = None
    subcategoria: str | None = None
    campo_semantico: str = Field(min_length=1)
    plural_irregular: str | None = None
    aliases: list[str] = Field(default_factory=list)


class DocumentoDiccionario(BaseModel):
    """Documento raíz versionado de diccionario_glosas.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    fuente_dataset: str = Field(min_length=1)
    total_glosas: int = Field(ge=1)
    glosas: list[EntradaDiccionario] = Field(min_length=1)

    @model_validator(mode="after")
    def _validar_integridad(self) -> DocumentoDiccionario:
        if self.total_glosas != len(self.glosas):
            raise ValueError(
                f"total_glosas ({self.total_glosas}) no coincide con la cantidad real ({len(self.glosas)})"
            )
        ids = [g.id for g in self.glosas]
        if len(ids) != len(set(ids)):
            raise ValueError("El diccionario contiene identificadores de glosa duplicados")
        return self


class AlternativaGlosa(BaseModel):
    """Candidato alternativo (top-k) entregado por el modelo de inferencia."""

    model_config = ConfigDict(extra="forbid")

    glosa: str = Field(min_length=1)
    probabilidad: float = Field(ge=0.0, le=1.0)


class GlosaDetectada(BaseModel):
    """Unidad normalizada procedente de cualquiera de los formatos JSON del modelo."""

    model_config = ConfigDict(extra="forbid")

    glosa_original: str | None = None
    glosa_canonica: str | None = None
    confianza: float | None = Field(default=None, ge=0.0, le=1.0)
    estado: EstadoModelo = "reconocido"
    orden: int = Field(ge=0, default=0)
    timestamp_ms: float | None = None
    formato_origen: FormatoOrigen = "canonico"
    muestra_id: str | None = None
    motivo_modelo: str | None = None
    alternativas: list[AlternativaGlosa] = Field(default_factory=list)
    version_modelo: str | None = None
    cambio_contexto: bool = False


class ConfiguracionGenerador(BaseModel):
    """Parámetros de comportamiento del motor y de la ventana de composición."""

    model_config = ConfigDict(extra="forbid")

    max_glosas_ventana: int = Field(default=4, ge=1, le=12)
    umbral_descarte: float = Field(default=0.35, ge=0.0, le=1.0)
    umbral_confianza: float = Field(default=0.60, ge=0.0, le=1.0)
    umbral_pausa_contexto_ms: float = Field(default=5000.0, gt=0.0)
    deduplicar_consecutivas: bool = True
    max_reintentos: int = Field(default=1, ge=0, le=5)
    reiniciar_por_cambio_contexto: bool = True

    @field_validator("umbral_confianza")
    @classmethod
    def _validar_umbrales(cls, valor: float, info: object) -> float:
        datos = getattr(info, "data", {})
        descarte = datos.get("umbral_descarte", 0.0)
        if valor < descarte:
            raise ValueError("umbral_confianza debe ser mayor o igual que umbral_descarte")
        return valor


class TrazaGlosa(BaseModel):
    """Trazabilidad de una glosa incorporada en la oración generada."""

    model_config = ConfigDict(extra="forbid")

    glosa_canonica: str = Field(min_length=1)
    glosa_original: str | None = None
    forma_espanol: str = Field(min_length=1)
    categoria_gramatical: str = Field(min_length=1)
    confianza: float = Field(ge=0.0, le=1.0)
    orden: int = Field(ge=0)
    timestamp_ms: float | None = None
    en_diccionario: bool


class TrazaDescarte(BaseModel):
    """Registro de una glosa omitida por indeterminación, baja confianza o duplicado."""

    model_config = ConfigDict(extra="forbid")

    glosa_original: str | None = None
    confianza: float | None = Field(default=None, ge=0.0, le=1.0)
    motivo: str = Field(min_length=1)
    orden: int = Field(ge=0)


class OracionGenerada(BaseModel):
    """Contrato JSON canónico de salida del generador (oracion-salida.schema.json)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    solicitud_id: str = Field(min_length=1)
    estado: EstadoOracion
    oracion: str
    confianza: float = Field(ge=0.0, le=1.0)
    idioma_origen: Literal["ecs"] = "ecs"
    idioma_destino: Literal["es"] = "es"
    glosas_usadas: list[TrazaGlosa] = Field(default_factory=list)
    glosas_descartadas: list[TrazaDescarte] = Field(default_factory=list)
    reglas_aplicadas: list[str] = Field(default_factory=list)
    refinador_usado: str = Field(default="ninguno", min_length=1)
    reintentos_realizados: int = Field(default=0, ge=0)
    motivo: str | None = None
    advertencias: list[str] = Field(default_factory=list)
    latencia_ms: float = Field(ge=0.0)
