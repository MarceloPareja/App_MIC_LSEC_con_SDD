"""Modelos y utilidades compartidas del clasificador de glosas individuales.

El paquete implementa un prototipo local conectado únicamente al pipeline
MediaPipe. Los nombres públicos están en español y los contratos se validan con
Pydantic para evitar ambigüedad entre preparación, inferencia y evaluación.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

GrupoNombre = Literal["pose", "face", "left_hand", "right_hand"]
EstadoResultado = Literal["reconocido", "indeterminado", "invalido"]
EstadoSecuencia = Literal["valida", "invalida", "insuficiente"]

RUTA_CONFIG_POR_DEFECTO = (
    Path(__file__).resolve().parents[3] / "config" / "clasificacion.json"
)


class ErrorClasificacion(Exception):
    """Error base con mensaje recuperable para la persona usuaria."""


class ErrorRutaNoAutorizada(ErrorClasificacion):
    """La ruta resuelta escapa de la raíz permitida o de los originales."""


class ErrorEsquema(ErrorClasificacion):
    """El documento no cumple el esquema o la identidad esperada."""


class ErrorSecuenciaInvalida(ErrorClasificacion):
    """La secuencia no puede convertirse en un tensor válido."""


class ErrorPaquete(ErrorClasificacion):
    """El paquete TFLite es incompleto, incompatible o corrupto."""


class ErrorModoRegiones(ErrorClasificacion):
    """Faltan imágenes alineadas o se detectó una imagen renderizada."""


class Punto(BaseModel):
    """Un landmark con marca explícita de ausencia."""

    model_config = ConfigDict(extra="allow")

    nombre: str
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    visibilidad: float = 1.0
    presencia: float | None = None
    ausente: bool = False
    fuera_de_cuadro: bool = False

    def es_valido(self, visibilidad_minima: float = 0.0) -> bool:
        """Indica si el punto puede participar en el tensor preparado."""

        if self.ausente or self.fuera_de_cuadro:
            return False
        if self.visibilidad <= visibilidad_minima:
            return False
        if self.presencia is not None and self.presencia <= 0.0:
            return False
        if not (0.0 <= self.x <= 1.0 and 0.0 <= self.y <= 1.0):
            return False
        return True


class Cuadro(BaseModel):
    """Un cuadro o keyframe del pipeline visual."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    indice: int
    tiempo_ms: float
    ancho: int
    alto: int
    grupos: dict[str, list[Punto]] = Field(default_factory=dict)
    imagen: str | None = None
    renderizada: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)

    def puntos_de(self, grupo: str) -> list[Punto]:
        return self.grupos.get(grupo, [])


class Secuencia(BaseModel):
    """Secuencia de una sola seña con identidad y procedencia verificables."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    secuencia_id: str
    sample_id: str | None = None
    subset: str | None = None
    class_label: str | None = None
    variante: str | None = None
    cuadros: list[Cuadro] = Field(default_factory=list)
    materializado: bool = False
    metadata_version: str | None = None
    keypoints_version: str | None = None
    origen_id: str | None = None
    procedencia: str | None = None
    raiz_salidas: str | None = None
    imagen_renderizada: bool = False
    metadata_origen: dict[str, Any] = Field(default_factory=dict)

    @property
    def renderizada(self) -> bool:
        return self.imagen_renderizada or any(c.renderizada for c in self.cuadros)


class Muestra(BaseModel):
    """Registro de una variante de muestra en el inventario auditado."""

    model_config = ConfigDict(extra="allow")

    sample_id: str
    subset: str
    variante: str
    class_label: str
    label_raw: str | None = None
    label_clean: str | None = None
    label_source: str | None = None
    carpeta: str | None = None
    video_sha256: str | None = None
    video_path: str | None = None
    origen_id: str | None = None
    evidencia_origen: str | None = None
    grupo_id: str | None = None
    signer_id: str | None = None
    metadata_version: str | None = None
    keypoints_version: str | None = None
    keypoints_path: str | None = None
    metadata_path: str | None = None
    raiz_salidas: str | None = None
    estado: Literal["pendiente", "elegible", "excluida"] = "pendiente"
    motivos: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)


class Resultado(BaseModel):
    """Resultado de clasificación de una secuencia."""

    model_config = ConfigDict(extra="forbid")

    secuencia_id: str
    estado: EstadoResultado
    glosa: str | None = None
    confianza: float | None = None
    cobertura: float | None = None
    cobertura_por_grupo: dict[str, float] = Field(default_factory=dict)
    motivo: str | None = None
    version_modelo: str

    @model_validator(mode="after")
    def _validar_estado(self) -> "Resultado":
        if self.estado == "reconocido" and not self.glosa:
            raise ValueError("estado reconocido requiere glosa")
        if self.estado != "reconocido" and self.glosa is not None:
            raise ValueError("solo reconocido puede incluir glosa confirmada")
        if self.estado != "reconocido" and (
            self.motivo is None or not str(self.motivo).strip()
        ):
            raise ValueError(f"estado {self.estado} requiere motivo no vacío")
        return self


class Paquete(BaseModel):
    """Metadatos de un paquete de modelo exportado."""

    model_config = ConfigDict(extra="allow")

    esquema: str = "clasificacion.paquete/1.0"
    version_modelo: str
    modo: Literal["puntos", "regiones"]
    vocabulario: list[str]
    orden_puntos: dict[str, list[str]]
    contrato_version: str = "1.0"
    pasos_temporales: int = 10
    valores_por_punto: int = 5
    dimension_entrada: int | None = None
    umbral_confianza: float
    cobertura_minima: float
    cobertura_minima_grupos: dict[str, float] = Field(default_factory=dict)
    modelo: str = "modelo.tflite"
    sha256_modelo: str
    hash_paquete: str | None = None
    firma_entrada: list[dict[str, Any]] = Field(default_factory=list)
    firma_salida: list[dict[str, Any]] = Field(default_factory=list)
    multiplicadores: list[dict[str, Any]] = Field(default_factory=list)
    red: dict[str, Any] = Field(default_factory=dict)
    regiones: dict[str, Any] | None = None
    preprocesamiento_version: str = "1.0"

    @model_validator(mode="after")
    def _completar_dimension_entrada(self) -> "Paquete":
        if self.dimension_entrada is None:
            manos = self.orden_puntos.get("manos_brazos", [])
            cara = self.orden_puntos.get("cara_torso", [])
            self.dimension_entrada = (len(manos) + len(cara)) * int(
                self.valores_por_punto
            )
        return self


def cargar_configuracion(ruta: str | Path | None = None) -> dict[str, Any]:
    """Carga la configuración versionada del clasificador."""

    ruta_config = Path(ruta) if ruta is not None else RUTA_CONFIG_POR_DEFECTO
    if not ruta_config.is_file():
        raise FileNotFoundError(f"No existe la configuración: {ruta_config}")
    return json.loads(ruta_config.read_text(encoding="utf-8"))


def orden_puntos_estandar(config: dict[str, Any] | None = None) -> dict[str, list[str]]:
    """Devuelve una copia de la lista ordenada de puntos de la configuración."""

    datos = config if config is not None else cargar_configuracion()
    orden = datos.get("orden_puntos", {})
    manos = list(orden.get("manos_brazos", []))
    cara = list(orden.get("cara_torso", []))
    if not manos or not cara:
        raise ValueError(
            "orden_puntos debe contener puntos no vacíos en manos_brazos y cara_torso"
        )
    if len(set(manos)) != len(manos) or len(set(cara)) != len(cara):
        raise ValueError(
            "orden_puntos contiene nombres duplicados dentro de un grupo"
        )
    return {"manos_brazos": manos, "cara_torso": cara}


def calcular_dimension_entrada(
    orden_puntos: dict[str, list[str]],
    valores_por_punto: int = 5,
) -> int:
    """Calcula el tamaño del vector de entrada por paso temporal."""

    manos = orden_puntos.get("manos_brazos", [])
    cara = orden_puntos.get("cara_torso", [])
    return (len(manos) + len(cara)) * int(valores_por_punto)


def dimension_entrada_estandar(config: dict[str, Any] | None = None) -> int:
    """Devuelve la dimensión de entrada derivada de la configuración activa."""

    datos = config if config is not None else cargar_configuracion()
    orden = orden_puntos_estandar(datos)
    valores = int(datos.get("valores_por_punto", 5))
    return calcular_dimension_entrada(orden, valores)


def orden_puntos_plano(config: dict[str, Any] | None = None) -> list[str]:
    orden = orden_puntos_estandar(config)
    return orden["manos_brazos"] + orden["cara_torso"]


def calcular_hash_paquete(
    modelo_bytes: bytes, metadatos_sin_hash: dict[str, Any]
) -> str:
    """Calcula el hash conjunto del modelo y los metadatos del paquete."""

    metadatos = {
        clave: valor
        for clave, valor in metadatos_sin_hash.items()
        if clave != "hash_paquete"
    }
    canonical = json.dumps(
        metadatos, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(modelo_bytes)
    digest.update(canonical)
    return digest.hexdigest()


def validar_resultado(resultado: Resultado | dict[str, Any]) -> Resultado:
    """Valida un resultado contra el contrato de servicio."""

    if isinstance(resultado, Resultado):
        return resultado
    return Resultado.model_validate(resultado)
