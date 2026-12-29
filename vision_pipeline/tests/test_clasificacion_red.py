"""Pruebas de la red LSTM 7/3, activaciones ReLU y multiplicadores entrenables."""

from __future__ import annotations

import copy

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from clasificacion_helpers import CONFIG, DIMENSION  # noqa: E402
from vision_pipeline.clasificacion.red import (  # noqa: E402
    MultiplicadorUnidades,
    crear_modelo,
    obtener_unidades,
    resumen_multiplicadores,
)


def _config() -> dict:
    return copy.deepcopy(CONFIG)


def test_ramas_lstm_7_3_relu_y_salida_softmax():
    modelo = crear_modelo(3, CONFIG, modo="puntos")
    assert tuple(modelo.inputs[0].shape) == (None, 10, DIMENSION)
    assert tuple(modelo.outputs[0].shape) == (None, 3)

    manos = modelo.get_layer("lstm_manos_brazos")
    cara = modelo.get_layer("lstm_cara_torso")
    assert manos.units == 7
    assert cara.units == 3
    for capa in (manos, cara):
        assert capa.activation.__name__ == "relu"
        assert capa.recurrent_activation.__name__ == "sigmoid"
        assert capa.return_sequences is False
        assert capa.unroll is True
    assert manos.activation is tf.keras.activations.relu
    assert cara.activation is tf.keras.activations.relu
    assert manos.recurrent_activation is tf.keras.activations.sigmoid
    assert cara.recurrent_activation is tf.keras.activations.sigmoid

    assert modelo.get_layer("densa_oculta").units == 16
    assert modelo.get_layer("densa_oculta").activation.__name__ == "relu"
    assert modelo.get_layer("dropout_entrenamiento").rate == pytest.approx(0.2)
    assert modelo.get_layer("probabilidades").activation.__name__ == "softmax"

    # Salida softmax sobre lotes variables.
    rng = np.random.default_rng(0)
    for lote in (1, 3):
        x = rng.normal(size=(lote, 10, DIMENSION)).astype(np.float32)
        y = modelo.predict(x, verbose=0)
        assert y.shape == (lote, 3)
        assert np.all(y >= 0.0)
        np.testing.assert_allclose(y.sum(axis=1), np.ones(lote), atol=1e-5)


def test_multiplicadores_iniciales_en_cero_y_consulta_de_unidades():
    modelo = crear_modelo(2, CONFIG, modo="puntos")
    capas = [
        capa for capa in modelo.layers if isinstance(capa, MultiplicadorUnidades)
    ]
    assert [capa.units if hasattr(capa, "units") else capa.unidades for capa in capas] == [7, 3]
    for capa in capas:
        assert capa.identificadores
        assert capa.valores() == [0.0] * capa.unidades
        assert capa.multiplicador.trainable is True
        assert tuple(capa.multiplicador.shape) == (capa.unidades,)
    # En inferencia el factor es 1 + 0 = 1 y no deforma la activación.
    x = tf.constant([[1.0, 2.0, 3.0]])
    assert capas[0].identificadores == [f"manos_brazos_{i}" for i in range(7)]
    assert capas[1].identificadores == [f"cara_torso_{i}" for i in range(3)]
    np.testing.assert_allclose(capas[1](x[:, :3]).numpy(), x.numpy())

    unidades = obtener_unidades(modelo)
    assert resumen_multiplicadores(modelo) == unidades
    assert len(unidades) == 10
    assert [u["id"] for u in unidades] == [
        *(f"manos_brazos_{i}" for i in range(7)),
        *(f"cara_torso_{i}" for i in range(3)),
    ]
    assert [u["seccion"] for u in unidades] == ["manos_brazos"] * 7 + ["cara_torso"] * 3
    assert all(u["multiplicador"] == 0.0 for u in unidades)
    assert all(u["entrenable"] is True for u in unidades)


def test_multiplicadores_son_entrenables_y_se_consultan_tras_entrenar():
    tf.keras.utils.set_random_seed(7)
    modelo = crear_modelo(2, CONFIG, modo="puntos")
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 10, DIMENSION)).astype(np.float32)
    # Señal determinista en la primera coordenada para que las ramas no sean nulas.
    x[:, :, 0] = np.arange(8, dtype=np.float32)[:, np.newaxis]
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    modelo.fit(x, y, epochs=3, batch_size=4, verbose=0, shuffle=False)

    unidades = obtener_unidades(modelo)
    valores = [u["multiplicador"] for u in unidades]
    assert len(valores) == 10
    assert all(np.isfinite(valores))
    assert any(abs(v) > 1e-8 for v in valores)
    assert all(u["entrenable"] for u in unidades)
    # Las capas LSTM y densas también actualizaron sus pesos.
    assert np.any(modelo.get_layer("lstm_manos_brazos").get_weights()[0] != 0)


def test_configuracion_invalida_se_rechaza():
    with pytest.raises(ValueError, match="num_clases"):
        crear_modelo(1, CONFIG)
    with pytest.raises(ValueError, match="modo"):
        crear_modelo(2, CONFIG, modo="desconocido")
    config = _config()
    config["red"]["unidades_manos_brazos"] = 6
    with pytest.raises(ValueError, match="7 y 3"):
        crear_modelo(2, config)
    config = _config()
    config["red"]["unidades_cara_torso"] = 4
    with pytest.raises(ValueError, match="7 y 3"):
        crear_modelo(2, config)


def test_multiplicador_serializa_y_reconstruye_configuracion():
    capa = MultiplicadorUnidades(
        3,
        ["u0", "u1", "u2"],
        "manos_brazos",
        name="multiplicador_prueba",
    )
    config = capa.get_config()
    assert config["unidades"] == 3
    assert config["identificadores"] == ["u0", "u1", "u2"]
    assert config["seccion"] == "manos_brazos"
    with pytest.raises(ValueError):
        MultiplicadorUnidades(3, ["u0"], "manos_brazos")
    reconstruida = MultiplicadorUnidades.from_config(config)
    assert reconstruida.unidades == 3
    assert reconstruida.identificadores == config["identificadores"]
    assert reconstruida.seccion == "manos_brazos"
