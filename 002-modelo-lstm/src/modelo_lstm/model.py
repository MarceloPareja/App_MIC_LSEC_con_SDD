"""Arquitectura ConvLSTM2D -> CNN refinadora -> softmax."""

from __future__ import annotations

from typing import Any
import matlabsaver

def build_model(
    n_classes: int,
    max_frames: int = 15,
    image_size: tuple[int, int] = (128, 128),
    learning_rate: float = 1e-3,
) -> Any:
    """Construye el modelo híbrido. Importa TensorFlow de forma diferida."""

    if n_classes < 1:
        raise ValueError("n_classes debe ser >= 1")

    import tensorflow as tf
    from tensorflow.keras import layers

    height, width = int(image_size[0]), int(image_size[1])
    tiene_gpu = bool(tf.config.list_physical_devices("GPU"))
    if tiene_gpu:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    inputs = layers.Input(shape=(max_frames, height, width, 4), name="frames")
    usar_unroll = not tiene_gpu

    def conv_lstm_branch(filters_a: int, filters_b: int, name: str):
        x = layers.ConvLSTM2D(
            filters_a,
            kernel_size=3,
            padding="same",
            return_sequences=True,
            activation="tanh",
            recurrent_activation="sigmoid",
            unroll=usar_unroll,
            name=f"{name}_convlstm_1",
        )(inputs)
        x = layers.TimeDistributed(layers.BatchNormalization(), name=f"{name}_bn_1")(x)
        x = layers.Dropout(0.2, name=f"{name}_drop_1")(x)
        x = layers.ConvLSTM2D(
            filters_b,
            kernel_size=3,
            padding="same",
            return_sequences=False,
            activation="tanh",
            recurrent_activation="sigmoid",
            unroll=usar_unroll,
            name=f"{name}_convlstm_2",
        )(x)
        return layers.BatchNormalization(name=f"{name}_bn_2")(x)

    branch_a = conv_lstm_branch(32, 64, "branch_a")
    branch_b = conv_lstm_branch(16, 32, "branch_b")
    x = layers.Concatenate(name="branches")([branch_a, branch_b])

    x = layers.Conv2D(64, 3, padding="same", activation="relu", name="cnn_refine_1")(x)
    x = layers.BatchNormalization(name="cnn_bn_1")(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="cnn_refine_2")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.4, name="dropout")(x)
    outputs = layers.Dense(
        n_classes,
        activation="softmax",
        use_bias=True,
        dtype="float32",
        name="softmax",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="lstm_cnn_lsec")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=float(learning_rate), clipnorm=1.0
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def model_output_dim(model: object) -> int:
    shape = getattr(model, "output_shape", None)
    if not shape:
        raise ValueError("el modelo no expone output_shape")
    return int(shape[-1])
