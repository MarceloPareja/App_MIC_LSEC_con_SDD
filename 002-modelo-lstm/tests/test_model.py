"""Pruebas de la arquitectura bi-stream MobileNetV3Small + Keypoints + LSTM."""

from __future__ import annotations

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from modelo_lstm.config import ConfiguracionModelo  # noqa: E402
from modelo_lstm.glossary import build_glossary, update_values, values_from_model  # noqa: E402
from modelo_lstm.model import build_model, model_output_dim  # noqa: E402
from modelo_lstm.preprocessing import DIM_VECTOR_KEYPOINTS  # noqa: E402


def test_bistream_model_shapes_and_softmax() -> None:
    cfg = ConfiguracionModelo(backbone_weights=None)
    model = build_model(n_classes=3, max_frames=10, image_size=(96, 96), modelo_config=cfg)

    assert {inp.name for inp in model.inputs} == {"frames", "keypoints"}
    assert model.output_shape == (None, 3)
    assert model_output_dim(model) == 3

    rng = np.random.default_rng(0)
    frames = rng.random((2, 10, 96, 96, 3), dtype=np.float32)
    keypoints = rng.random((2, 10, DIM_VECTOR_KEYPOINTS), dtype=np.float32)
    probabilities = model.predict({"frames": frames, "keypoints": keypoints}, verbose=0)

    assert probabilities.shape == (2, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert (probabilities >= 0).all()


def test_model_rejects_invalid_classes() -> None:
    with pytest.raises(ValueError):
        build_model(n_classes=0, modelo_config=ConfiguracionModelo(backbone_weights=None))


def test_model_applies_learning_rate() -> None:
    model = build_model(
        n_classes=3,
        max_frames=10,
        image_size=(96, 96),
        learning_rate=2.5e-4,
        modelo_config=ConfiguracionModelo(backbone_weights=None),
    )
    lr_value = float(model.optimizer.learning_rate.numpy())
    assert np.isclose(lr_value, 2.5e-4, rtol=1e-5)


def test_bistream_preserves_classifier_head_and_glossary_biases() -> None:
    cfg = ConfiguracionModelo(backbone_weights=None)
    model = build_model(n_classes=4, max_frames=10, image_size=(96, 96), modelo_config=cfg)

    # Capas requeridas: rama visual MobileNetV3 + LSTM, rama keypoints, fusión LSTM+BN+Dropout, cabeza conservada
    for layer_name in (
        "mobilenetv3_frames",
        "visual_lstm",
        "keypoints_compact",
        "fusion_bistream",
        "fusion_lstm_1",
        "fusion_bn_1",
        "fusion_drop_1",
        "fusion_lstm_2",
        "fusion_bn_2",
        "fusion_drop_2",
        "dense_features",
        "dropout",
        "softmax",
    ):
        assert model.get_layer(layer_name) is not None

    softmax = model.get_layer("softmax")
    assert softmax.dtype == "float32"
    assert softmax.use_bias is True

    glossary = build_glossary(["a", "b", "c", "d"])
    updated = update_values(glossary, values_from_model(model), "best_model.keras")
    assert len(updated.words) == 4


def test_backbone_congelado_y_fine_tuning_parcial() -> None:
    m_frozen = build_model(
        n_classes=3,
        max_frames=10,
        image_size=(96, 96),
        modelo_config=ConfiguracionModelo(backbone_weights=None, backbone_trainable_layers=0),
    )
    backbone_frozen = m_frozen.get_layer("mobilenetv3_frames").layer
    assert backbone_frozen.trainable is False

    m_ft = build_model(
        n_classes=3,
        max_frames=10,
        image_size=(96, 96),
        modelo_config=ConfiguracionModelo(backbone_weights=None, backbone_trainable_layers=10),
    )
    backbone_ft = m_ft.get_layer("mobilenetv3_frames").layer
    assert backbone_ft.trainable is True
    assert any(layer.trainable for layer in backbone_ft.layers)
    # Las capas BatchNormalization del backbone permanecen congeladas para estabilidad con batch_size=4
    for layer in backbone_ft.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            assert layer.trainable is False
