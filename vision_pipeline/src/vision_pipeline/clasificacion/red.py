"""Red recurrente LSTM ReLU de diez unidades con ramas 7/3 y multiplicadores."""

from __future__ import annotations

from typing import Any

import numpy as np
import tensorflow as tf

from .datos import cargar_configuracion, orden_puntos_estandar

UNIDADES_MANOS_BRAZOS = 7
UNIDADES_CARA_TORSO = 3


@tf.keras.utils.register_keras_serializable(package="vision_pipeline")
class MultiplicadorUnidades(tf.keras.layers.Layer):
    """Escala entrenable por unidad, inicializada en cero (factor 1)."""

    def __init__(
        self,
        unidades: int,
        identificadores: list[str],
        seccion: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.unidades = int(unidades)
        self.identificadores = list(identificadores)
        self.seccion = seccion
        if len(self.identificadores) != self.unidades:
            raise ValueError("Se requiere un identificador por unidad")
        self.multiplicador = self.add_weight(
            name="multiplicador",
            shape=(self.unidades,),
            initializer="zeros",
            trainable=True,
        )

    def call(self, entradas: tf.Tensor) -> tf.Tensor:
        return entradas * (1.0 + self.multiplicador)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "unidades": self.unidades,
                "identificadores": self.identificadores,
                "seccion": self.seccion,
            }
        )
        return config

    def valores(self) -> list[float]:
        return [float(v) for v in np.asarray(self.multiplicador)]


@tf.keras.utils.register_keras_serializable(package="vision_pipeline")
class CodificadorRegiones(tf.keras.layers.Layer):
    """Codificador convolucional compartido para mano izquierda, derecha y cara."""

    def __init__(
        self,
        *,
        unidades_conv: int = 4,
        caracteristicas: int = 8,
        unidades_manos: int = UNIDADES_MANOS_BRAZOS,
        unidades_cara: int = UNIDADES_CARA_TORSO,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.unidades_conv = int(unidades_conv)
        self.caracteristicas = int(caracteristicas)
        self.unidades_manos = int(unidades_manos)
        self.unidades_cara = int(unidades_cara)
        self.conv1 = tf.keras.layers.Conv2D(
            self.unidades_conv,
            3,
            padding="same",
            activation="relu",
            name="conv_region_1",
        )
        self.pool = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool_region")
        self.conv2 = tf.keras.layers.Conv2D(
            self.caracteristicas,
            3,
            padding="same",
            activation="relu",
            name="conv_region_2",
        )
        self.pool_global = tf.keras.layers.GlobalAveragePooling2D(name="pool_global_region")
        self.proyeccion_mano = tf.keras.layers.Dense(
            self.unidades_manos, activation="relu", name="proyeccion_mano"
        )
        self.proyeccion_cara = tf.keras.layers.Dense(
            self.unidades_cara, activation="relu", name="proyeccion_cara"
        )

    def call(
        self,
        regiones: tf.Tensor,
        mascara_regiones: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        # regiones: [B, 10, 3, H, W, 1]; se procesan todas las regiones y pasos
        # con el mismo codificador convolucional.
        forma = tf.shape(regiones)
        lote, pasos, num_regiones = forma[0], forma[1], forma[2]
        alto, ancho = forma[3], forma[4]
        x = tf.reshape(regiones, [-1, alto, ancho, 1])
        x = self.conv1(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.pool_global(x)
        x = tf.reshape(x, [-1, pasos, num_regiones, self.caracteristicas])
        mascara = tf.expand_dims(tf.cast(mascara_regiones, tf.float32), -1)
        enmascarado = x * mascara
        suma = tf.reduce_sum(enmascarado, axis=1)
        cuenta = tf.maximum(tf.reduce_sum(mascara, axis=1), 1.0)
        promedio = suma / cuenta
        izquierda = promedio[:, 0, :]
        derecha = promedio[:, 1, :]
        cara = promedio[:, 2, :]
        extra_manos = self.proyeccion_mano(izquierda) + self.proyeccion_mano(derecha)
        extra_cara = self.proyeccion_cara(cara)
        return extra_manos, extra_cara

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "unidades_conv": self.unidades_conv,
                "caracteristicas": self.caracteristicas,
                "unidades_manos": self.unidades_manos,
                "unidades_cara": self.unidades_cara,
            }
        )
        return config


def _unidades_info(red_cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    unidades_manos = int(red_cfg.get("unidades_manos_brazos", UNIDADES_MANOS_BRAZOS))
    unidades_cara = int(red_cfg.get("unidades_cara_torso", UNIDADES_CARA_TORSO))
    ids_manos = [f"manos_brazos_{i}" for i in range(unidades_manos)]
    ids_cara = [f"cara_torso_{i}" for i in range(unidades_cara)]
    return ids_manos, ids_cara


def crear_modelo(
    num_clases: int,
    config: dict[str, Any] | None = None,
    *,
    modo: str = "puntos",
    nombre: str = "clasificador_glosas",
) -> tf.keras.Model:
    """Crea la red LSTM ReLU con ramas 7 (manos/brazos) y 3 (cara/torso)."""

    if num_clases < 2:
        raise ValueError("num_clases debe ser al menos 2")
    if modo not in ("puntos", "regiones"):
        raise ValueError("modo debe ser 'puntos' o 'regiones'")
    datos = config if config is not None else cargar_configuracion()
    red_cfg = datos.get("red", {})
    unidades_manos = int(red_cfg.get("unidades_manos_brazos", UNIDADES_MANOS_BRAZOS))
    unidades_cara = int(red_cfg.get("unidades_cara_torso", UNIDADES_CARA_TORSO))
    densa = int(red_cfg.get("densa", 16))
    dropout = float(red_cfg.get("dropout", 0.2))
    if unidades_manos != 7 or unidades_cara != 3:
        raise ValueError("La configuración base exige 7 y 3 unidades LSTM")
    ids_manos, ids_cara = _unidades_info(red_cfg)
    orden = orden_puntos_estandar(datos)
    pasos = int(datos.get("pasos_temporales", 10))
    valores_por_punto = int(datos.get("valores_por_punto", 5))
    dim_manos = len(orden["manos_brazos"]) * valores_por_punto
    dim_total = dim_manos + len(orden["cara_torso"]) * valores_por_punto

    puntos = tf.keras.Input(shape=(pasos, dim_total), dtype="float32", name="puntos")
    rama_manos = puntos[:, :, :dim_manos]
    rama_cara = puntos[:, :, dim_manos:]

    lstm_manos = tf.keras.layers.LSTM(
        unidades_manos,
        activation="relu",
        recurrent_activation="sigmoid",
        return_sequences=False,
        unroll=True,
        name="lstm_manos_brazos",
    )(rama_manos)
    lstm_cara = tf.keras.layers.LSTM(
        unidades_cara,
        activation="relu",
        recurrent_activation="sigmoid",
        return_sequences=False,
        unroll=True,
        name="lstm_cara_torso",
    )(rama_cara)

    if modo == "regiones":
        regiones = tf.keras.Input(
            shape=(10, 3, 32, 32, 1), dtype="float32", name="regiones"
        )
        mascara_regiones = tf.keras.Input(
            shape=(10, 3), dtype="float32", name="mascara_regiones"
        )
        codificador = CodificadorRegiones(
            unidades_conv=int(red_cfg.get("unidades_conv", 4)),
            caracteristicas=int(red_cfg.get("caracteristicas_region", 8)),
            unidades_manos=unidades_manos,
            unidades_cara=unidades_cara,
            name="codificador_regiones",
        )
        extra_manos, extra_cara = codificador(regiones, mascara_regiones)
        lstm_manos = lstm_manos + extra_manos
        lstm_cara = lstm_cara + extra_cara

    manos_escalado = MultiplicadorUnidades(
        unidades_manos, ids_manos, "manos_brazos", name="multiplicador_manos_brazos"
    )(lstm_manos)
    cara_escalado = MultiplicadorUnidades(
        unidades_cara, ids_cara, "cara_torso", name="multiplicador_cara_torso"
    )(lstm_cara)
    combinado = tf.keras.layers.Concatenate(name="concatenacion_ramas")(
        [manos_escalado, cara_escalado]
    )
    oculto = tf.keras.layers.Dense(
        densa, activation="relu", name="densa_oculta"
    )(combinado)
    oculto = tf.keras.layers.Dropout(dropout, name="dropout_entrenamiento")(oculto)
    salida = tf.keras.layers.Dense(
        num_clases, activation="softmax", name="probabilidades"
    )(oculto)
    entradas: Any = [puntos]
    if modo == "regiones":
        entradas = [puntos, regiones, mascara_regiones]
    modelo = tf.keras.Model(inputs=entradas, outputs=salida, name=nombre)
    modelo.modo_entrada = modo
    return modelo


def obtener_unidades(modelo: tf.keras.Model) -> list[dict[str, Any]]:
    """Devuelve identificadores, sección y multiplicador aprendido por unidad."""

    unidades: list[dict[str, Any]] = []
    for capa in modelo.layers:
        if isinstance(capa, MultiplicadorUnidades):
            valores = capa.valores()
            for identificador, valor in zip(capa.identificadores, valores):
                unidades.append(
                    {
                        "id": identificador,
                        "seccion": capa.seccion,
                        "multiplicador": valor,
                        "entrenable": bool(capa.multiplicador.trainable),
                    }
                )
    return unidades


def resumen_multiplicadores(modelo: tf.keras.Model) -> list[dict[str, Any]]:
    return obtener_unidades(modelo)
