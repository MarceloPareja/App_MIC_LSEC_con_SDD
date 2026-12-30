"""Pruebas de la arquitectura (requieren TensorFlow)."""

from __future__ import annotations

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from modelo_lstm.model import build_model, model_output_dim  # noqa: E402


def test_model_shapes_and_softmax() -> None:
    model = build_model(n_classes=3, max_frames=10, image_size=(64, 64))
    assert model.input_shape == (None, 10, 64, 64, 4)
    assert model.output_shape == (None, 3)
    assert model_output_dim(model) == 3

    sample = np.random.default_rng(0).random((2, 10, 64, 64, 4), dtype=np.float32)
    probabilities = model.predict(sample, verbose=0)
    assert probabilities.shape == (2, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert (probabilities >= 0).all()


def test_model_rejects_invalid_classes() -> None:
    with pytest.raises(ValueError):
        build_model(n_classes=0)


def test_model_applies_learning_rate() -> None:
    model = build_model(n_classes=3, max_frames=10, image_size=(64, 64), learning_rate=2.5e-4)
    lr_value = float(model.optimizer.learning_rate.numpy())
    assert np.isclose(lr_value, 2.5e-4, rtol=1e-5)


def test_convlstm_uses_tanh_and_softmax_float32() -> None:
    model = build_model(n_classes=3, max_frames=10, image_size=(64, 64))
    convlstm_layers = [
        layer for layer in model.layers if layer.__class__.__name__ == "ConvLSTM2D"
    ]
    assert len(convlstm_layers) == 4
    for layer in convlstm_layers:
        assert layer.activation.__name__ == "tanh"
        assert layer.recurrent_activation.__name__ == "sigmoid"
    assert model.get_layer("softmax").dtype == "float32"
