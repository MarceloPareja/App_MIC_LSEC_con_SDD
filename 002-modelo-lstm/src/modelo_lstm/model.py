"""Arquitectura bi-stream: MobileNetV3Small + LSTM (visual) y Keypoints -> LSTM + BN + Dropout -> softmax."""

from __future__ import annotations

from typing import Any

from .config import ConfiguracionModelo
from .preprocessing import DIM_VECTOR_KEYPOINTS


def _configurar_entrenabilidad_backbone(backbone: Any, trainable_layers: int) -> None:
    """Congela el backbone por defecto o habilita fine-tuning parcial preservando BatchNorm."""

    import tensorflow as tf

    if trainable_layers <= 0:
        backbone.trainable = False
        return

    backbone.trainable = True
    total = len(backbone.layers)
    corte = max(0, total - int(trainable_layers))
    for idx, layer in enumerate(backbone.layers):
        if idx < corte or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


def build_model(
    n_classes: int,
    max_frames: int = 15,
    image_size: tuple[int, int] = (224, 224),
    learning_rate: float = 1e-3,
    *,
    keypoints_dim: int = DIM_VECTOR_KEYPOINTS,
    modelo_config: ConfiguracionModelo | None = None,
    unroll_lstm: bool | None = None,
    visual_lstm_dropout: float = 0.2,
) -> Any:
    """Construye el modelo bi-stream MobileNetV3Small + Keypoints + LSTM.

    Importa TensorFlow de forma diferida para mantener el paquete importable sin TF.
    """

    if n_classes < 1:
        raise ValueError("n_classes debe ser >= 1")

    import tensorflow as tf
    from tensorflow.keras import layers

    cfg = modelo_config or ConfiguracionModelo()
    height, width = int(image_size[0]), int(image_size[1])
    tiene_gpu = bool(tf.config.list_physical_devices("GPU"))
    if tiene_gpu:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    usar_unroll = False if unroll_lstm is None else bool(unroll_lstm)

    # Entrada 1: secuencia de frames RGB [0, 1] -> MobileNetV3Small preentrenado -> LSTM
    frames_input = layers.Input(shape=(max_frames, height, width, 3), name="frames")
    frames_scaled = layers.Rescaling(2.0, offset=-1.0, name="frames_rescaling")(frames_input)

    try:
        backbone = tf.keras.applications.MobileNetV3Small(
            input_shape=(height, width, 3),
            include_top=False,
            weights=cfg.backbone_weights,
            pooling="avg",
            include_preprocessing=False,
        )
    except Exception as exc:
        if cfg.backbone_weights == "imagenet":
            raise RuntimeError(
                "No se pudieron cargar los pesos preentrenados 'imagenet' de MobileNetV3Small. "
                "Verifica la conexión a internet o configura modelo.backbone_weights=null para pruebas "
                f"offline: {exc}"
            ) from exc
        raise

    _configurar_entrenabilidad_backbone(backbone, cfg.backbone_trainable_layers)

    visual_seq = layers.TimeDistributed(backbone, name="mobilenetv3_frames")(frames_scaled)
    visual_features = layers.LSTM(
        cfg.visual_lstm_units,
        return_sequences=True,
        dropout=float(visual_lstm_dropout),
        unroll=usar_unroll,
        name="visual_lstm",
    )(visual_seq)

    # Entrada 2: secuencia de keypoints compactados (T, 285) -> vector de características por paso
    keypoints_input = layers.Input(shape=(max_frames, int(keypoints_dim)), name="keypoints")
    keypoints_features = layers.TimeDistributed(
        layers.Dense(cfg.keypoints_projection_units, activation="relu"),
        name="keypoints_compact",
    )(keypoints_input)

    # Fusión temporal -> conjunto de capas LSTM, BatchNormalization y Dropout
    fused = layers.Concatenate(axis=-1, name="fusion_bistream")(
        [visual_features, keypoints_features]
    )
    x = layers.LSTM(
        cfg.fusion_lstm_units[0],
        return_sequences=True,
        unroll=usar_unroll,
        name="fusion_lstm_1",
    )(fused)
    x = layers.BatchNormalization(name="fusion_bn_1")(x)
    x = layers.Dropout(cfg.fusion_dropout, name="fusion_drop_1")(x)

    x = layers.LSTM(
        cfg.fusion_lstm_units[1],
        return_sequences=False,
        unroll=usar_unroll,
        name="fusion_lstm_2",
    )(x)
    x = layers.BatchNormalization(name="fusion_bn_2")(x)
    x = layers.Dropout(cfg.fusion_dropout, name="fusion_drop_2")(x)

    # Cabeza clasificadora conservada de 002-modelo-lstm (compatible con glosario.json)
    x = layers.Dense(cfg.classifier_units, activation="relu", name="dense_features")(x)
    x = layers.Dropout(cfg.classifier_dropout, name="dropout")(x)
    outputs = layers.Dense(
        n_classes,
        activation="softmax",
        use_bias=True,
        dtype="float32",
        name="softmax",
    )(x)

    model = tf.keras.Model(
        inputs={"frames": frames_input, "keypoints": keypoints_input},
        outputs=outputs,
        name="bistream_mobilenetv3_lstm_lsec",
    )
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
