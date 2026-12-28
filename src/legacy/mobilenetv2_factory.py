"""
Model Development using MobileNetV2 Transfer Learning.

This module provides a reusable architecture for:
1. Category detection (Roads, Crops, Fruits, Animals).
2. Specialised classification within each category.
"""

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dropout,
    Dense
)
from tensorflow.keras.models import Model


def create_mobilenetv2_model(
    num_classes,
    input_shape=(224, 224, 3),
    dropout_rate=0.3,
    freeze_base=True
):
    """
    Create a classification model using MobileNetV2.

    Args:
        num_classes: Number of output classes.
        input_shape: Input image dimensions.
        dropout_rate: Dropout rate to reduce overfitting.
        freeze_base: Whether to freeze pretrained layers initially.

    Returns:
        Compiled Keras classification model.
    """

    # Load pretrained MobileNetV2
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    # Freeze or unfreeze the pretrained layers
    base_model.trainable = not freeze_base

    # Build classification model
    inputs = Input(shape=input_shape)

    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(dropout_rate)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

# Number of classes in each specialised classifier

SPECIALIZED_CLASS_COUNTS = {
    "roads": 3,
    "crops": 2,
    "fruits": 4,
    "animals": 10
}


def create_specialized_classifier(
    category,
    input_shape=(224, 224, 3),
    dropout_rate=0.3,
    freeze_base=True
):
    """
    Create a specialised classifier for a given category.
    """

    category = category.lower()

    if category not in SPECIALIZED_CLASS_COUNTS:
        raise ValueError(
            f"Unknown category: {category}"
        )

    num_classes = SPECIALIZED_CLASS_COUNTS[category]

    model = create_mobilenetv2_model(
        num_classes=num_classes,
        input_shape=input_shape,
        dropout_rate=dropout_rate,
        freeze_base=freeze_base
    )

    return model
