"""Modelos y validación de la configuración versionada de ambos flujos."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..clasificacion.datos import cargar_configuracion
from ..dataset.config import DatasetConfig, load_dataset_config
from .comun import (
    ESQUEMA_FLUJO_ENTRENAMIENTO,
    VERSION_ESQUEMA_FLUJO,
    ErrorConfiguracion,
    construir_filtros,
    construir_normalizacion,
    construir_preprocesamiento,
    hash_canonico,
    resolver_ruta_config,
    validar_ruta_salida,
)

ORDEN_FILTROS_ESPERADO = ["gaussian", "saturation", "grayscale", "focus"]
SUBCONJUNTOS_PERMITIDOS = ("lexical_level", "fruits_subset")
TECNICAS_AUMENTACION = (
    "espejado_horizontal",
    "rotacion_ligera",
    "traslacion",
    "escala",
)
TECNICAS_POSPUESTAS = ("rotacion_perspectiva", "rotacion_articulaciones")
CLAVES_PROPORCIONES = ("entrenamiento", "validacion", "prueba")
ESTRATEGIAS_MUESTREO = ("uniform", "motion", "quality", "histogram")
MAX_DESVIACION_ESCALA = 0.15
TOLERANCIA_PROPORCIONES = 1e-6


def _es_entero_no_bool(valor: Any) -> bool:
    return isinstance(valor, int) and not isinstance(valor, bool)


def _es_numero_finito_no_bool(valor: Any) -> bool:
    return (
        isinstance(valor, (int, float))
        and not isinstance(valor, bool)
        and math.isfinite(float(valor))
    )


def _validar_parametros_tecnicas(
    tecnicas: list[str], parametros: dict[str, dict[str, Any]]
) -> None:
    for tecnica in tecnicas:
        if tecnica in TECNICAS_POSPUESTAS:
            raise ValueError(
                f"Técnica de aumentación pospuesta para iteraciones posteriores y no "
                f"disponible en esta versión: {tecnica!r}"
            )
        if tecnica not in TECNICAS_AUMENTACION:
            raise ValueError(
                f"Técnica de aumentación desconocida: {tecnica!r}; "
                f"admitidas: {', '.join(TECNICAS_AUMENTACION)}"
            )
    desconocidas = [clave for clave in parametros if clave not in TECNICAS_AUMENTACION]
    if desconocidas:
        raise ValueError(
            f"Parámetros de aumentación para técnicas desconocidas: {', '.join(sorted(desconocidas))}"
        )
    for tecnica, valores in parametros.items():
        if not isinstance(valores, dict):
            raise ValueError(f"aumentacion.parametros.{tecnica} debe ser un objeto")
    for tecnica in tecnicas:
        valores = dict(parametros.get(tecnica, {}))
        if tecnica == "espejado_horizontal":
            if valores:
                raise ValueError("espejado_horizontal no admite parámetros")
        elif tecnica == "rotacion_ligera":
            extras = set(valores) - {"angulo_max_grados"}
            if extras:
                raise ValueError(
                    f"Parámetros no permitidos en rotacion_ligera: {sorted(extras)}"
                )
            angulo = valores.get("angulo_max_grados", 14.0)
            if not _es_numero_finito_no_bool(angulo) or not (0 < float(angulo) < 15):
                raise ValueError(
                    "rotacion_ligera.angulo_max_grados debe ser un número finito > 0 y < 15"
                )
        elif tecnica == "traslacion":
            extras = set(valores) - {"max_px_x", "max_px_y"}
            if extras:
                raise ValueError(
                    f"Parámetros no permitidos en traslacion: {sorted(extras)}"
                )
            for clave in ("max_px_x", "max_px_y"):
                valor = valores.get(clave, 15.0)
                if not _es_numero_finito_no_bool(valor) or not (
                    0 < float(valor) <= 15
                ):
                    raise ValueError(
                        f"traslacion.{clave} debe ser un número finito > 0 y <= 15"
                    )
        elif tecnica == "escala":
            extras = set(valores) - {"factor_min", "factor_max"}
            if extras:
                raise ValueError(f"Parámetros no permitidos en escala: {sorted(extras)}")
            minimo = valores.get("factor_min", 0.85)
            maximo = valores.get("factor_max", 1.15)
            if not _es_numero_finito_no_bool(minimo) or not _es_numero_finito_no_bool(
                maximo
            ):
                raise ValueError("escala.factor_min y factor_max deben ser finitos")
            minimo_f, maximo_f = float(minimo), float(maximo)
            minimo_permitido = 1.0 - MAX_DESVIACION_ESCALA
            if not (
                minimo_permitido <= minimo_f <= 1.0 <= maximo_f <= 1.0 + MAX_DESVIACION_ESCALA
            ):
                raise ValueError(
                    "escala exige 0.85 <= factor_min <= 1 <= factor_max <= 1.15"
                )


class DatasetFlujoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config: str = "config/dataset.json"
    raiz: str = "../dataset"
    salida: str = "../out/entrenamiento/007/dataset"
    subconjuntos: list[str] = Field(
        default_factory=lambda: ["lexical_level", "fruits_subset"]
    )

    @field_validator("config", "raiz", "salida")
    @classmethod
    def _no_vacio(cls, valor: str) -> str:
        if not str(valor).strip():
            raise ValueError("La ruta no puede estar vacía")
        return str(valor)

    @field_validator("subconjuntos")
    @classmethod
    def _subconjuntos(cls, valores: list[str]) -> list[str]:
        if not valores:
            raise ValueError("dataset.subconjuntos no puede estar vacío")
        if len(set(valores)) != len(valores):
            raise ValueError("dataset.subconjuntos no puede contener duplicados")
        for valor in valores:
            if valor not in SUBCONJUNTOS_PERMITIDOS:
                raise ValueError(
                    f"Subconjunto no permitido: {valor!r}; usa "
                    f"{', '.join(SUBCONJUNTOS_PERMITIDOS)}"
                )
        return valores


class MuestreoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    estrategia: Literal["uniform", "motion", "quality", "histogram"] = "uniform"


class AumentacionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tecnicas: list[str] = Field(default_factory=list)
    parametros: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @field_validator("tecnicas")
    @classmethod
    def _tecnicas_unicas(cls, valores: list[str]) -> list[str]:
        if len(set(valores)) != len(valores):
            raise ValueError("aumentacion.tecnicas no puede contener duplicados")
        return valores

    @model_validator(mode="after")
    def _validar(self) -> "AumentacionConfig":
        _validar_parametros_tecnicas(self.tecnicas, self.parametros)
        return self

    def parametros_efectivos(self) -> dict[str, dict[str, Any]]:
        """Parámetros con valores por defecto explícitos para cada técnica."""

        efectivos: dict[str, dict[str, Any]] = {}
        for tecnica in self.tecnicas:
            datos = dict(self.parametros.get(tecnica, {}))
            if tecnica == "rotacion_ligera":
                efectivos[tecnica] = {
                    "angulo_max_grados": float(datos.get("angulo_max_grados", 14.0))
                }
            elif tecnica == "traslacion":
                efectivos[tecnica] = {
                    "max_px_x": float(datos.get("max_px_x", 15.0)),
                    "max_px_y": float(datos.get("max_px_y", 15.0)),
                }
            elif tecnica == "escala":
                efectivos[tecnica] = {
                    "factor_min": float(datos.get("factor_min", 0.85)),
                    "factor_max": float(datos.get("factor_max", 1.15)),
                }
            else:
                efectivos[tecnica] = {}
        return efectivos

    def copias_por_muestra(self) -> int:
        return (2 ** len(self.tecnicas)) - 1


class EntrenamientoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config_clasificacion: str = "config/clasificacion.json"
    epocas: int = 20
    lote: int = 8
    tasa_aprendizaje: float = 0.001
    modo: Literal["puntos", "regiones"] = "puntos"
    version_modelo: str = "glosas-1"

    @field_validator("config_clasificacion", mode="before")
    @classmethod
    def _ruta_texto(cls, valor: Any) -> Any:
        if not isinstance(valor, str) or not valor.strip():
            raise ValueError("entrenamiento.config_clasificacion debe ser una ruta no vacía")
        return valor

    @field_validator("epocas", "lote", mode="before")
    @classmethod
    def _enteros_positivos(cls, valor: Any, info: Any) -> Any:
        if not _es_entero_no_bool(valor) or int(valor) <= 0:
            raise ValueError(
                f"entrenamiento.{info.field_name} debe ser un entero positivo no booleano"
            )
        return int(valor)

    @field_validator("tasa_aprendizaje", mode="before")
    @classmethod
    def _tasa_valida(cls, valor: Any) -> Any:
        if not _es_numero_finito_no_bool(valor) or float(valor) <= 0:
            raise ValueError(
                "entrenamiento.tasa_aprendizaje debe ser un número finito > 0"
            )
        return float(valor)

    @field_validator("version_modelo")
    @classmethod
    def _version_no_vacia(cls, valor: str) -> str:
        if not str(valor).strip():
            raise ValueError("entrenamiento.version_modelo no puede estar vacío")
        return str(valor)


class ParticionesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    minimo_videos: int = 2
    semilla: int = 42
    regla: Literal["heredada", "proporciones"] = "heredada"
    proporciones: dict[str, float] | None = None
    variante_base: str = "uniform"

    @field_validator("minimo_videos", mode="before")
    @classmethod
    def _minimo(cls, valor: Any) -> Any:
        if not _es_entero_no_bool(valor) or int(valor) < 2:
            raise ValueError("particiones.minimo_videos debe ser un entero >= 2")
        return int(valor)

    @field_validator("semilla", mode="before")
    @classmethod
    def _semilla(cls, valor: Any) -> Any:
        if not _es_entero_no_bool(valor):
            raise ValueError("particiones.semilla debe ser un entero no booleano")
        return int(valor)

    @field_validator("variante_base")
    @classmethod
    def _variante(cls, valor: str) -> str:
        if valor not in ESTRATEGIAS_MUESTREO:
            raise ValueError(
                f"particiones.variante_base inválida: {valor!r}; usa "
                f"{', '.join(ESTRATEGIAS_MUESTREO)}"
            )
        return valor

    @model_validator(mode="after")
    def _validar_proporciones(self) -> "ParticionesConfig":
        if self.regla == "proporciones":
            if self.proporciones is None:
                raise ValueError(
                    "particiones.proporciones es obligatorio cuando regla='proporciones'"
                )
        if self.proporciones is not None:
            if set(self.proporciones.keys()) != set(CLAVES_PROPORCIONES):
                raise ValueError(
                    "particiones.proporciones debe tener exactamente las claves "
                    "entrenamiento, validacion y prueba"
                )
            valores: dict[str, float] = {}
            for clave in CLAVES_PROPORCIONES:
                valor = self.proporciones[clave]
                if not _es_numero_finito_no_bool(valor):
                    raise ValueError(
                        f"particiones.proporciones.{clave} debe ser un número finito"
                    )
                numero = float(valor)
                if not 0.0 <= numero <= 1.0:
                    raise ValueError(
                        f"particiones.proporciones.{clave} debe estar en [0, 1]"
                    )
                valores[clave] = numero
            if valores["entrenamiento"] <= 0:
                raise ValueError("particiones.proporciones.entrenamiento debe ser > 0")
            if valores["prueba"] <= 0:
                raise ValueError("particiones.proporciones.prueba debe ser > 0")
            if abs(sum(valores.values()) - 1.0) > TOLERANCIA_PROPORCIONES:
                raise ValueError(
                    "particiones.proporciones debe sumar 1 (tolerancia 1e-6)"
                )
            self.proporciones = valores
        return self


class SalidaEntrenamientoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directorio: str = "../out/entrenamiento/007"
    paquete: str = "../out/entrenamiento/007/paquete"

    @field_validator("directorio", "paquete")
    @classmethod
    def _ruta_no_vacia(cls, valor: str) -> str:
        if not str(valor).strip():
            raise ValueError("La ruta de salida no puede estar vacía")
        return str(valor)


class InformesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directorio: str = "../ejecuciones-modelo"
    graficos: bool = True

    @field_validator("directorio")
    @classmethod
    def _ruta_no_vacia(cls, valor: str) -> str:
        if not str(valor).strip():
            raise ValueError("informes.directorio no puede estar vacío")
        return str(valor)


class ConfiguracionFlujoEntrenamiento(BaseModel):
    """Esquema de ``config/flujo_entrenamiento.json``."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = "1.0"
    dataset: DatasetFlujoConfig = Field(default_factory=DatasetFlujoConfig)
    muestreo: MuestreoConfig = Field(default_factory=MuestreoConfig)
    aumentacion: AumentacionConfig = Field(default_factory=AumentacionConfig)
    entrenamiento: EntrenamientoConfig = Field(default_factory=EntrenamientoConfig)
    particiones: ParticionesConfig = Field(default_factory=ParticionesConfig)
    salida: SalidaEntrenamientoConfig = Field(default_factory=SalidaEntrenamientoConfig)
    informes: InformesConfig = Field(default_factory=InformesConfig)


class SalidaProcesamientoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directorio: str = "../out/procesamiento"
    formato: Literal["json", "jsonl"] = "json"

    @field_validator("directorio")
    @classmethod
    def _ruta_no_vacia(cls, valor: str) -> str:
        if not str(valor).strip():
            raise ValueError("salida.directorio no puede estar vacío")
        return str(valor)


class StreamConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ventana_s: float = 1.0
    emitir_por_ventana: bool = True

    @field_validator("ventana_s", mode="before")
    @classmethod
    def _ventana(cls, valor: Any) -> Any:
        if not _es_numero_finito_no_bool(valor) or float(valor) <= 0:
            raise ValueError("stream.ventana_s debe ser un número finito > 0")
        return float(valor)


class ConfiguracionFlujoProcesamiento(BaseModel):
    """Esquema de ``config/flujo_procesamiento.json``."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = "1.0"
    salida: SalidaProcesamientoConfig = Field(default_factory=SalidaProcesamientoConfig)
    stream: StreamConfig = Field(default_factory=StreamConfig)


@dataclass
class ConfiguracionEntrenamientoResuelta:
    """Configuración validada con rutas absolutas y configuración efectiva."""

    config: ConfiguracionFlujoEntrenamiento
    dataset_config: DatasetConfig
    clasificacion_config: dict[str, Any]
    base_dir: Path
    ruta_config: Path
    rutas: dict[str, Path]


def dependencias_graficos_disponibles() -> bool:
    """Indica si scikit-learn y matplotlib se pueden importar."""

    return (
        importlib.util.find_spec("sklearn") is not None
        and importlib.util.find_spec("matplotlib") is not None
    )


def _mensaje_validacion(error: ValidationError, contexto: str) -> str:
    partes: list[str] = []
    for item in error.errors():
        lugar = ".".join(str(p) for p in item.get("loc", ())) or contexto
        partes.append(f"{lugar}: {item.get('msg', 'valor inválido')}")
    return f"Configuración inválida ({contexto}): " + "; ".join(partes)


def cargar_config_flujo_entrenamiento(
    ruta: str | Path,
    *,
    validar_dependencias: bool = True,
) -> ConfiguracionFlujoEntrenamiento:
    """Carga y valida ``flujo_entrenamiento.json`` con errores accionables."""

    archivo = Path(ruta).expanduser()
    if not archivo.is_file():
        raise ErrorConfiguracion(f"No existe la configuración del flujo: {archivo}")
    try:
        payload = json.loads(archivo.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ErrorConfiguracion(
            f"JSON inválido en {archivo}: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise ErrorConfiguracion("La configuración del flujo debe ser un objeto JSON")
    try:
        config = ConfiguracionFlujoEntrenamiento.model_validate(payload)
    except ValidationError as error:
        raise ErrorConfiguracion(_mensaje_validacion(error, archivo.name)) from error
    if (
        validar_dependencias
        and config.informes.graficos
        and not dependencias_graficos_disponibles()
    ):
        raise ErrorConfiguracion(
            "informes.graficos=true requiere scikit-learn y matplotlib; "
            'instálalos con pip install -e ".[clasificacion]" en el entorno aislado '
            "o establece informes.graficos=false"
        )
    return config


def cargar_config_flujo_procesamiento(
    ruta: str | Path,
) -> ConfiguracionFlujoProcesamiento:
    """Carga y valida ``flujo_procesamiento.json``."""

    archivo = Path(ruta).expanduser()
    if not archivo.is_file():
        raise ErrorConfiguracion(f"No existe la configuración del flujo: {archivo}")
    try:
        payload = json.loads(archivo.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ErrorConfiguracion(
            f"JSON inválido en {archivo}: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise ErrorConfiguracion("La configuración del flujo debe ser un objeto JSON")
    try:
        return ConfiguracionFlujoProcesamiento.model_validate(payload)
    except ValidationError as error:
        raise ErrorConfiguracion(_mensaje_validacion(error, archivo.name)) from error


def construir_configuracion_efectiva_clasificacion(
    config: ConfiguracionFlujoEntrenamiento,
    base: dict[str, Any],
) -> dict[str, Any]:
    """Aplica la precedencia ``clasificacion.json`` → flujo → validación."""

    efectiva = copy.deepcopy(base)
    efectiva["semilla"] = int(config.particiones.semilla)
    efectiva.setdefault("entrenamiento", {}).update(
        {
            "epocas": int(config.entrenamiento.epocas),
            "lote": int(config.entrenamiento.lote),
            "tasa_aprendizaje": float(config.entrenamiento.tasa_aprendizaje),
        }
    )
    particiones = dict(efectiva.get("particiones", {}))
    particiones.update(
        {
            "minimo_videos": int(config.particiones.minimo_videos),
            "semilla": int(config.particiones.semilla),
            "regla": config.particiones.regla,
            "variante_base": config.particiones.variante_base,
            "variantes_entrenamiento": [config.muestreo.estrategia],
        }
    )
    if config.particiones.proporciones is not None:
        particiones["proporciones"] = dict(config.particiones.proporciones)
    efectiva["particiones"] = particiones
    return efectiva


def validar_configuracion_entrenamiento(
    config: ConfiguracionFlujoEntrenamiento,
    *,
    ruta_config: str | Path = "config/flujo_entrenamiento.json",
    base_dir: str | Path | None = None,
) -> ConfiguracionEntrenamientoResuelta:
    """Valida rutas, filtros, muestreo, clasificación y dependencias."""

    base = Path(base_dir).expanduser().resolve() if base_dir is not None else Path.cwd().resolve()
    ruta_cfg = Path(ruta_config).expanduser()
    if not ruta_cfg.is_absolute():
        ruta_cfg = (base / ruta_cfg).resolve()

    ruta_dataset_cfg = resolver_ruta_config(config.dataset.config, base)
    try:
        dataset_config = load_dataset_config(ruta_dataset_cfg)
    except Exception as error:
        raise ErrorConfiguracion(
            f"dataset.config inválido ({ruta_dataset_cfg}): {error}"
        ) from error
    if dataset_config.filter_names != ORDEN_FILTROS_ESPERADO:
        raise ErrorConfiguracion(
            "La cadena de filtros activa debe ser "
            f"{' -> '.join(ORDEN_FILTROS_ESPERADO)} "
            f"(actual: {' -> '.join(dataset_config.filter_names)})"
        )
    if config.muestreo.estrategia not in dataset_config.sampling.strategies:
        raise ErrorConfiguracion(
            f"muestreo.estrategia={config.muestreo.estrategia!r} no está permitida en "
            f"dataset.json sampling.strategies={dataset_config.sampling.strategies}"
        )
    raiz_dataset = Path(config.dataset.raiz).expanduser()
    if not raiz_dataset.is_absolute():
        raiz_dataset = (base / raiz_dataset).resolve()
    if not raiz_dataset.is_dir():
        raise ErrorConfiguracion(
            f"No existe la raíz del dataset: {raiz_dataset} (dataset.raiz)"
        )

    ruta_clasif_cfg = resolver_ruta_config(config.entrenamiento.config_clasificacion, base)
    try:
        clasificacion_base = cargar_configuracion(ruta_clasif_cfg)
    except Exception as error:
        raise ErrorConfiguracion(
            f"entrenamiento.config_clasificacion inválido ({ruta_clasif_cfg}): {error}"
        ) from error
    if config.entrenamiento.modo == "regiones" and not clasificacion_base.get("regiones"):
        raise ErrorConfiguracion(
            "entrenamiento.modo='regiones' requiere la sección regiones en clasificacion.json"
        )
    clasificacion_efectiva = construir_configuracion_efectiva_clasificacion(
        config, clasificacion_base
    )

    rutas = {
        "dataset_config": ruta_dataset_cfg,
        "clasificacion_config": ruta_clasif_cfg,
        "dataset_raiz": raiz_dataset,
    }
    salidas = {
        "dataset_salida": config.dataset.salida,
        "salida_directorio": config.salida.directorio,
        "salida_paquete": config.salida.paquete,
        "informes_directorio": config.informes.directorio,
    }
    for nombre, valor in salidas.items():
        rutas[nombre] = validar_ruta_salida(
            valor,
            base_dir=base,
            raiz_dataset=raiz_dataset,
            descripcion=nombre,
        )
    return ConfiguracionEntrenamientoResuelta(
        config=config,
        dataset_config=dataset_config,
        clasificacion_config=clasificacion_efectiva,
        base_dir=base,
        ruta_config=ruta_cfg,
        rutas=rutas,
    )


def construir_bloque_entrenamiento(
    resuelta: ConfiguracionEntrenamientoResuelta,
    *,
    vocabulario: list[str] | None = None,
    particiones_manifest: dict[str, Any] | None = None,
    paquete: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construye el bloque ``flujo_entrenamiento`` de metadata y config efectiva."""

    config = resuelta.config
    dataset_dict = resuelta.dataset_config.model_dump(mode="json")
    filtros = construir_filtros(dataset_dict)
    preprocesamiento = construir_preprocesamiento(dataset_dict)
    normalizacion = construir_normalizacion(resuelta.clasificacion_config)
    particiones_cfg = config.particiones
    manifest = particiones_manifest or {}
    particiones_bloque = {
        "regla": particiones_cfg.regla,
        "proporciones": (
            dict(particiones_cfg.proporciones)
            if particiones_cfg.regla == "proporciones"
            else None
        ),
        "minimo_videos": int(particiones_cfg.minimo_videos),
        "semilla": int(particiones_cfg.semilla),
        "hash_asignaciones": manifest.get("hash_asignaciones"),
        "clases_excluidas": list(manifest.get("clases_excluidas", [])),
        "validacion_ausente": list(manifest.get("validacion_ausente", [])),
    }
    bloque: dict[str, Any] = {
        "esquema": ESQUEMA_FLUJO_ENTRENAMIENTO,
        "version_esquema": VERSION_ESQUEMA_FLUJO,
        "version_configuracion": config.version,
        "semilla": int(particiones_cfg.semilla),
        "muestreo": {
            "estrategia": config.muestreo.estrategia,
            "target_frames": int(resuelta.dataset_config.sampling.target_frames),
            "cuadros_minimos": int(resuelta.clasificacion_config.get("cuadros_minimos", 10)),
            "cuadros_maximos": int(resuelta.clasificacion_config.get("cuadros_maximos", 15)),
        },
        "filtros": filtros,
        "preprocesamiento": preprocesamiento,
        "normalizacion": normalizacion,
        "aumentacion": {
            "tecnicas": list(config.aumentacion.tecnicas),
            "parametros": config.aumentacion.parametros_efectivos(),
            "orden": list(config.aumentacion.tecnicas),
            "copias_por_muestra": config.aumentacion.copias_por_muestra(),
            "solo_entrenamiento": True,
        },
        "entrenamiento": {
            "epocas": int(config.entrenamiento.epocas),
            "lote": int(config.entrenamiento.lote),
            "tasa_aprendizaje": float(config.entrenamiento.tasa_aprendizaje),
            "modo": config.entrenamiento.modo,
            "version_modelo": config.entrenamiento.version_modelo,
        },
        "particiones": particiones_bloque,
        "vocabulario": list(vocabulario or []),
        "paquete": dict(paquete or {}),
    }
    bloque["hash_configuracion"] = hash_canonico(
        {
            clave: valor
            for clave, valor in bloque.items()
            if clave not in {"paquete", "particiones", "vocabulario"}
        }
    )
    return bloque
