"""Validación de paquetes e inferencia local TFLite del clasificador."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .datos import (
    ErrorClasificacion,
    ErrorModoRegiones,
    ErrorPaquete,
    ErrorSecuenciaInvalida,
    Paquete,
    Resultado,
    Secuencia,
    calcular_dimension_entrada,
    calcular_hash_paquete,
    cargar_configuracion,
    orden_puntos_estandar,
)
from .importacion import resolver_ruta_segura
from .preparacion import SecuenciaPreparada, preparar_secuencia
from .regiones import (
    MODOS_COLOR_SOPORTADOS,
    REGIONES_POR_DEFECTO,
    VERSION_PREPROCESAMIENTO,
    recortar_regiones,
)

ESQUEMA_PAQUETE = "clasificacion.paquete/1.0"
CONTRATO_VERSION = "1.0"


@dataclass
class PaqueteValidado:
    """Resultado de validar un directorio de paquete antes de cargarlo."""

    paquete: Paquete
    ruta_paquete: Path
    ruta_modelo: Path
    bytes_modelo: bytes
    metadatos: dict[str, Any]


def _normalizar_detalle(detalle: dict[str, Any]) -> dict[str, Any]:
    nombre = str(detalle.get("name", ""))
    if nombre.endswith(":0"):
        nombre = nombre[:-2]
    if nombre.startswith("serving_default_"):
        nombre = nombre[len("serving_default_") :]
    return {
        "name": nombre,
        "shape": tuple(int(v) for v in detalle.get("shape", ())),
        "dtype": np.dtype(detalle.get("dtype", np.float32)),
        "index": int(detalle.get("index", 0)),
    }


def _validar_config_regiones(paquete: Paquete) -> None:
    """Valida la configuración de regiones que fija el paquete."""

    cfg = paquete.regiones
    if not isinstance(cfg, dict) or not cfg:
        raise ErrorPaquete(
            "Un paquete de regiones debe declarar la configuración regiones"
        )
    tamano = cfg.get("tamano")
    if isinstance(tamano, bool) or not isinstance(tamano, int) or tamano <= 0:
        raise ErrorPaquete("regiones.tamano debe ser un entero positivo")
    margen = cfg.get("margen")
    if (
        isinstance(margen, bool)
        or not isinstance(margen, (int, float))
        or not math.isfinite(float(margen))
        or float(margen) < 0
    ):
        raise ErrorPaquete("regiones.margen debe ser un número no negativo")
    nombres = cfg.get("nombres")
    if (
        not isinstance(nombres, list)
        or len(nombres) != 3
        or len(set(nombres)) != 3
        or set(nombres) != set(REGIONES_POR_DEFECTO)
    ):
        raise ErrorPaquete(
            "regiones.nombres debe contener exactamente left_hand, right_hand y face"
        )
    modo_color = cfg.get("modo_color")
    if modo_color not in MODOS_COLOR_SOPORTADOS:
        raise ErrorPaquete(
            f"regiones.modo_color no soportado: {modo_color!r}; "
            f"valores admitidos: {', '.join(MODOS_COLOR_SOPORTADOS)}"
        )
    version = cfg.get("version_preprocesamiento")
    if not isinstance(version, str) or not version.strip():
        raise ErrorPaquete("regiones.version_preprocesamiento es obligatoria")
    if version != VERSION_PREPROCESAMIENTO:
        raise ErrorPaquete(
            f"Preprocesamiento de regiones incompatible: {version!r}; "
            f"se espera {VERSION_PREPROCESAMIENTO!r}"
        )
    if paquete.preprocesamiento_version != version:
        raise ErrorPaquete(
            "preprocesamiento_version del paquete no coincide con "
            "regiones.version_preprocesamiento"
        )


def validar_paquete(ruta_paquete: str | Path) -> PaqueteValidado:
    """Valida metadatos, contrato, vocabulario, hash y modelo del paquete."""

    ruta = Path(ruta_paquete).expanduser().resolve()
    if not ruta.is_dir():
        raise ErrorPaquete(f"El paquete no existe o no es un directorio: {ruta}")
    ruta_metadata = ruta / "metadata.json"
    if not ruta_metadata.is_file():
        raise ErrorPaquete(f"Paquete incompleto: falta {ruta_metadata.name}")
    try:
        metadatos = json.loads(ruta_metadata.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ErrorPaquete(f"metadata.json inválido: {error}") from error
    if not isinstance(metadatos, dict):
        raise ErrorPaquete("metadata.json debe contener un objeto")
    try:
        paquete = Paquete.model_validate(metadatos)
    except Exception as error:  # Pydantic ValidationError y errores de tipo
        raise ErrorPaquete(f"Metadatos de paquete inválidos: {error}") from error
    if paquete.esquema != ESQUEMA_PAQUETE:
        raise ErrorPaquete(
            f"Esquema de paquete incompatible: {paquete.esquema!r}; se espera {ESQUEMA_PAQUETE!r}"
        )
    if paquete.contrato_version != CONTRATO_VERSION:
        raise ErrorPaquete(
            f"Contrato incompatible: {paquete.contrato_version!r}; se espera {CONTRATO_VERSION!r}"
        )
    if not paquete.version_modelo.strip():
        raise ErrorPaquete("El paquete requiere version_modelo")
    if paquete.pasos_temporales != 10 or paquete.valores_por_punto != 5:
        raise ErrorPaquete("El contrato exige 10 pasos y 5 valores por punto")
    if not paquete.vocabulario:
        raise ErrorPaquete("El vocabulario del paquete está vacío")
    if any(not isinstance(g, str) or not g.strip() for g in paquete.vocabulario):
        raise ErrorPaquete("El vocabulario contiene glosas vacías o inválidas")
    if len(set(paquete.vocabulario)) != len(paquete.vocabulario):
        raise ErrorPaquete("El vocabulario contiene glosas duplicadas")
    orden = paquete.orden_puntos
    if set(orden.keys()) != {"manos_brazos", "cara_torso"}:
        raise ErrorPaquete(
            "orden_puntos debe tener exactamente las claves manos_brazos y cara_torso"
        )
    manos = list(orden.get("manos_brazos", []))
    cara = list(orden.get("cara_torso", []))
    if not manos or not cara:
        raise ErrorPaquete(
            "orden_puntos debe contener puntos no vacíos en manos_brazos y cara_torso"
        )
    if len(set(manos)) != len(manos) or len(set(cara)) != len(cara):
        raise ErrorPaquete("orden_puntos contiene nombres duplicados dentro de un grupo")
    dimension_esperada = calcular_dimension_entrada(orden, paquete.valores_por_punto)
    if paquete.dimension_entrada != dimension_esperada:
        raise ErrorPaquete(
            f"dimension_entrada ({paquete.dimension_entrada}) no coincide con orden_puntos ({dimension_esperada})"
        )
    if not 0.0 < paquete.umbral_confianza <= 1.0:
        raise ErrorPaquete("umbral_confianza debe estar en (0, 1]")
    if not 0.0 <= paquete.cobertura_minima <= 1.0:
        raise ErrorPaquete("cobertura_minima debe estar en [0, 1]")
    for grupo, valor in paquete.cobertura_minima_grupos.items():
        if not 0.0 <= float(valor) <= 1.0:
            raise ErrorPaquete(f"cobertura_minima_grupos.{grupo} debe estar en [0, 1]")
    if paquete.modo == "regiones":
        _validar_config_regiones(paquete)
    try:
        ruta_modelo = resolver_ruta_segura(
            paquete.modelo,
            ruta,
            debe_existir=True,
            descripcion="modelo del paquete",
        )
    except (ErrorClasificacion, FileNotFoundError) as error:
        raise ErrorPaquete(f"Modelo del paquete inválido: {error}") from error
    if not ruta_modelo.is_file():
        raise ErrorPaquete(f"No existe el modelo del paquete: {ruta_modelo}")
    bytes_modelo = ruta_modelo.read_bytes()
    if not bytes_modelo:
        raise ErrorPaquete("El archivo de modelo del paquete está vacío")
    sha_real = hashlib.sha256(bytes_modelo).hexdigest()
    if sha_real != paquete.sha256_modelo:
        raise ErrorPaquete(
            "Hash del modelo no coincide con sha256_modelo del paquete"
        )
    if paquete.hash_paquete:
        esperado = calcular_hash_paquete(bytes_modelo, metadatos)
        if paquete.hash_paquete != esperado:
            raise ErrorPaquete("Hash del paquete no coincide con su contenido")
    else:
        raise ErrorPaquete("El paquete requiere hash_paquete")
    # Validar firmas declaradas contra el contrato esperado.
    entradas_esperadas = _entradas_esperadas(paquete)
    salidas_esperadas = {
        "probabilidades": ((1, len(paquete.vocabulario)), np.dtype(np.float32))
    }
    _validar_firmas_declaradas(
        paquete.firma_entrada, entradas_esperadas, "entrada"
    )
    _validar_firmas_declaradas(paquete.firma_salida, salidas_esperadas, "salida")
    return PaqueteValidado(
        paquete=paquete,
        ruta_paquete=ruta,
        ruta_modelo=ruta_modelo,
        bytes_modelo=bytes_modelo,
        metadatos=metadatos,
    )


def _entradas_esperadas(paquete: Paquete) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    pasos = int(paquete.pasos_temporales)
    dimension = int(
        paquete.dimension_entrada
        if paquete.dimension_entrada is not None
        else calcular_dimension_entrada(paquete.orden_puntos, paquete.valores_por_punto)
    )
    esperadas: dict[str, tuple[tuple[int, ...], np.dtype]] = {
        "puntos": ((1, pasos, dimension), np.dtype(np.float32))
    }
    if paquete.modo == "regiones":
        tamano = int((paquete.regiones or {}).get("tamano", 32))
        esperadas["regiones"] = ((1, pasos, 3, tamano, tamano, 1), np.dtype(np.float32))
        esperadas["mascara_regiones"] = ((1, pasos, 3), np.dtype(np.float32))
    return esperadas


def _validar_firmas_declaradas(
    firmas: list[dict[str, Any]],
    esperadas: dict[str, tuple[tuple[int, ...], np.dtype]],
    tipo: str,
) -> None:
    if not firmas:
        raise ErrorPaquete(f"El paquete no declara firmas de {tipo}")
    declaradas: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    for firma in firmas:
        nombre = str(firma.get("nombre", ""))
        try:
            forma = tuple(int(v) for v in firma.get("forma", []))
            dtype = np.dtype(firma.get("tipo", "float32"))
        except Exception as error:
            raise ErrorPaquete(f"Firma de {tipo} inválida para {nombre!r}: {error}") from error
        declaradas[nombre] = (forma, dtype)
    if set(declaradas) != set(esperadas):
        raise ErrorPaquete(
            f"Firmas de {tipo} incompatibles: {sorted(declaradas)} != {sorted(esperadas)}"
        )
    for nombre, (forma, dtype) in esperadas.items():
        if declaradas[nombre] != (forma, dtype):
            raise ErrorPaquete(
                f"Firma de {tipo} {nombre!r} incompatible con el contrato"
            )


class InterpreteTFLite:
    """Envoltorio mínimo del intérprete local de TensorFlow Lite."""

    def __init__(self, ruta_modelo: str | Path) -> None:
        self._runtime: str = ""
        interprete = None
        errores: list[str] = []
        # Primero el runtime TFLite ligero (entorno de inferencia sin
        # TensorFlow); se conserva ``tensorflow.lite`` como último recurso
        # para entornos de desarrollo que solo tengan TensorFlow instalado.
        for modulo, nombre in (
            ("ai_edge_litert.interpreter", "ai-edge-litert"),
            ("tflite_runtime.interpreter", "tflite-runtime"),
            ("tensorflow.lite", "tensorflow"),
        ):
            try:
                import importlib

                cargado = importlib.import_module(modulo)
                clase = getattr(cargado, "Interpreter", None)
                if clase is None:
                    errores.append(f"{nombre}: sin Interpreter")
                    continue
                interprete = clase(model_path=str(ruta_modelo))
                self._runtime = nombre
                break
            except Exception as error:  # noqa: BLE001 - se prueban alternativas
                errores.append(f"{nombre}: {error}")
        if interprete is None:
            raise ErrorPaquete(
                "No hay un intérprete TFLite disponible; instala el runtime "
                "ligero con 'pip install -e \".[inferencia]\"' (ai-edge-litert). "
                "Detalle: " + "; ".join(errores)
            )
        self._interprete = interprete
        self._interprete.allocate_tensors()

    @property
    def runtime(self) -> str:
        """Nombre del runtime TFLite efectivamente usado."""

        return self._runtime

    def get_input_details(self) -> list[dict[str, Any]]:
        return list(self._interprete.get_input_details())

    def get_output_details(self) -> list[dict[str, Any]]:
        return list(self._interprete.get_output_details())

    def set_tensor(self, indice: int, valor: np.ndarray) -> None:
        self._interprete.set_tensor(indice, valor)

    def invoke(self) -> None:
        self._interprete.invoke()

    def get_tensor(self, indice: int) -> np.ndarray:
        return self._interprete.get_tensor(indice)


FabricaInterprete = Callable[[Path], Any]


class ClasificadorLocal:
    """Clasificador local que valida el paquete antes de cargar TFLite."""

    def __init__(
        self,
        ruta_paquete: str | Path,
        *,
        fabrica_interprete: FabricaInterprete | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.validado = validar_paquete(ruta_paquete)
        self.paquete = self.validado.paquete
        self.config = config if config is not None else cargar_configuracion()
        self._frontera = self.paquete.orden_puntos
        self._orden_estandar = orden_puntos_estandar(self.config)
        # El paquete manda sobre el orden y el vocabulario.
        if fabrica_interprete is None:
            fabrica = lambda ruta: InterpreteTFLite(ruta)  # noqa: E731
        else:
            fabrica = fabrica_interprete
        self.interprete = fabrica(self.validado.ruta_modelo)

    def _ejecutar_modelo(
        self,
        puntos: np.ndarray,
        regiones: np.ndarray | None = None,
        mascara_regiones: np.ndarray | None = None,
    ) -> np.ndarray:
        detalles_entrada = [
            _normalizar_detalle(d) for d in self.interprete.get_input_details()
        ]
        detalles_salida = [
            _normalizar_detalle(d) for d in self.interprete.get_output_details()
        ]
        esperadas = _entradas_esperadas(self.paquete)
        reales = {d["name"]: d for d in detalles_entrada}
        if set(reales) != set(esperadas):
            raise ErrorPaquete(
                f"El intérprete expone entradas {sorted(reales)}; se esperaban {sorted(esperadas)}"
            )
        for nombre, (forma, dtype) in esperadas.items():
            detalle = reales[nombre]
            if detalle["shape"] != forma:
                raise ErrorPaquete(
                    f"Forma de entrada {nombre!r} inválida: {detalle['shape']} != {forma}"
                )
            if detalle["dtype"] != dtype:
                raise ErrorPaquete(
                    f"Tipo de entrada {nombre!r} inválido: {detalle['dtype']} != {dtype}"
                )
        if len(detalles_salida) != 1:
            raise ErrorPaquete(
                f"El intérprete debe exponer una salida; expone {len(detalles_salida)}"
            )
        salida = detalles_salida[0]
        forma_salida_esperada = (1, len(self.paquete.vocabulario))
        nombre_salida = salida["name"]
        es_salida_tflite_anonima = nombre_salida.startswith("StatefulPartitionedCall")
        if nombre_salida != "probabilidades" and not es_salida_tflite_anonima:
            raise ErrorPaquete(
                f"Nombre de salida inválido: {salida['name']!r}; se espera 'probabilidades'"
            )
        salida["name"] = "probabilidades"
        if salida["shape"] != forma_salida_esperada:
            raise ErrorPaquete(
                f"Forma de salida inválida: {salida['shape']} != {forma_salida_esperada}"
            )
        if salida["dtype"] != np.dtype(np.float32):
            raise ErrorPaquete(
                f"Tipo de salida inválido: {salida['dtype']}; se espera float32"
            )
        valores: dict[str, np.ndarray] = {
            "puntos": np.ascontiguousarray(puntos, dtype=np.float32)
        }
        if self.paquete.modo == "regiones":
            if regiones is None or mascara_regiones is None:
                raise ErrorPaquete("El paquete de regiones requiere regiones y máscara")
            arreglo_regiones = np.asarray(regiones, dtype=np.float32)
            if arreglo_regiones.ndim == 5:
                arreglo_regiones = arreglo_regiones[np.newaxis, ...]
            arreglo_mascara = np.asarray(mascara_regiones, dtype=np.float32)
            if arreglo_mascara.ndim == 2:
                arreglo_mascara = arreglo_mascara[np.newaxis, ...]
            valores["regiones"] = np.ascontiguousarray(
                arreglo_regiones, dtype=np.float32
            )
            valores["mascara_regiones"] = np.ascontiguousarray(
                arreglo_mascara, dtype=np.float32
            )
        for nombre, detalle in reales.items():
            valor = valores[nombre]
            if tuple(valor.shape) != detalle["shape"]:
                raise ErrorPaquete(f"Tensor {nombre!r} con forma inesperada")
            self.interprete.set_tensor(detalle["index"], valor)
        self.interprete.invoke()
        probabilidades = np.asarray(
            self.interprete.get_tensor(salida["index"]), dtype=np.float32
        )
        if probabilidades.shape != forma_salida_esperada:
            raise ErrorPaquete(
                f"Forma de salida inválida: {probabilidades.shape}; se esperaba {forma_salida_esperada}"
            )
        if probabilidades.dtype != np.float32:
            raise ErrorPaquete("Tipo de salida inválido: se espera float32")
        if not np.all(np.isfinite(probabilidades)):
            raise ErrorPaquete("El intérprete devolvió probabilidades no finitas")
        if np.any(probabilidades < -1e-5) or np.any(probabilidades > 1.0 + 1e-5):
            raise ErrorPaquete("El intérprete devolvió probabilidades fuera de [0, 1]")
        suma = float(np.sum(probabilidades))
        if abs(suma - 1.0) > 0.05:
            raise ErrorPaquete(
                f"Las probabilidades no suman aproximadamente 1 (suma={suma:.4f})"
            )
        return probabilidades

    def _motivo_cobertura(self, preparada: SecuenciaPreparada) -> str | None:
        fallos: list[str] = []
        if preparada.cobertura < self.paquete.cobertura_minima:
            fallos.append(
                f"global={preparada.cobertura:.3f}<{self.paquete.cobertura_minima:.3f}"
            )
        for grupo, minimo in self.paquete.cobertura_minima_grupos.items():
            valor = preparada.cobertura_por_grupo.get(grupo, 0.0)
            if valor < float(minimo):
                fallos.append(f"{grupo}={valor:.3f}<{float(minimo):.3f}")
        if not fallos:
            return None
        return "cobertura_insuficiente: " + ", ".join(fallos)

    def clasificar_detallado(
        self, secuencia: Secuencia
    ) -> tuple[Resultado, dict[str, float] | None]:
        """Clasifica y devuelve el resultado junto a probabilidades completas.

        Las probabilidades solo están presentes cuando el modelo se ejecutó
        (estado ``reconocido`` o ``indeterminado`` por confianza baja).
        """

        secuencia_id = getattr(secuencia, "secuencia_id", "") or "desconocida"
        version = self.paquete.version_modelo
        try:
            preparada = preparar_secuencia(
                secuencia,
                config=self.config,
                orden_puntos=self._frontera,
            )
        except (ErrorClasificacion, ValueError) as error:
            return (
                Resultado(
                    secuencia_id=secuencia_id,
                    estado="invalido",
                    glosa=None,
                    confianza=None,
                    cobertura=None,
                    cobertura_por_grupo={},
                    motivo=str(error),
                    version_modelo=version,
                ),
                None,
            )
        regiones = mascara_regiones = None
        if self.paquete.modo == "regiones":
            try:
                config_regiones = {
                    **self.config,
                    "pasos_temporales": self.paquete.pasos_temporales,
                    "regiones": dict(self.paquete.regiones or {}),
                }
                regiones, mascara_regiones = recortar_regiones(
                    secuencia, config=config_regiones
                )
            except (ErrorClasificacion, ValueError) as error:
                return (
                    Resultado(
                        secuencia_id=secuencia_id,
                        estado="invalido",
                        glosa=None,
                        confianza=None,
                        cobertura=float(preparada.cobertura),
                        cobertura_por_grupo=dict(preparada.cobertura_por_grupo),
                        motivo=str(error),
                        version_modelo=version,
                    ),
                    None,
                )
        motivo_cobertura = self._motivo_cobertura(preparada)
        if motivo_cobertura is not None:
            return (
                Resultado(
                    secuencia_id=secuencia_id,
                    estado="indeterminado",
                    glosa=None,
                    confianza=None,
                    cobertura=float(preparada.cobertura),
                    cobertura_por_grupo=dict(preparada.cobertura_por_grupo),
                    motivo=motivo_cobertura,
                    version_modelo=version,
                ),
                None,
            )
        probabilidades = self._ejecutar_modelo(
            preparada.tensor_lote(), regiones, mascara_regiones
        )
        fila = probabilidades[0]
        indice = int(np.argmax(fila))
        confianza = float(fila[indice])
        mapa = {
            glosa: float(fila[i]) for i, glosa in enumerate(self.paquete.vocabulario)
        }
        if confianza < self.paquete.umbral_confianza:
            return (
                Resultado(
                    secuencia_id=secuencia_id,
                    estado="indeterminado",
                    glosa=None,
                    confianza=confianza,
                    cobertura=float(preparada.cobertura),
                    cobertura_por_grupo=dict(preparada.cobertura_por_grupo),
                    motivo=(
                        f"confianza_baja: {confianza:.4f} < {self.paquete.umbral_confianza:.4f}"
                    ),
                    version_modelo=version,
                ),
                mapa,
            )
        return (
            Resultado(
                secuencia_id=secuencia_id,
                estado="reconocido",
                glosa=self.paquete.vocabulario[indice],
                confianza=confianza,
                cobertura=float(preparada.cobertura),
                cobertura_por_grupo=dict(preparada.cobertura_por_grupo),
                motivo=None,
                version_modelo=version,
            ),
            mapa,
        )

    def clasificar(self, secuencia: Secuencia) -> Resultado:
        """Clasifica una secuencia y devuelve un resultado trazable."""

        resultado, _ = self.clasificar_detallado(secuencia)
        return resultado

    def clasificar_muchas(self, secuencias: list[Secuencia]) -> list[Resultado]:
        return [self.clasificar(secuencia) for secuencia in secuencias]


def clasificar_secuencia(
    ruta_paquete: str | Path,
    secuencia: Secuencia,
    *,
    config: dict[str, Any] | None = None,
) -> Resultado:
    """Atajo para cargar un paquete y clasificar una secuencia."""

    clasificador = ClasificadorLocal(ruta_paquete, config=config)
    return clasificador.clasificar(secuencia)
