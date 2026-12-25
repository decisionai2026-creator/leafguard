"""Model definition: EfficientNetB0 pretrained on ImageNet + new classification head."""
import tensorflow as tf
from tensorflow.keras import layers

BACKBONE_NAME = "efficientnetb0"


def augmentation():
    """Random flips/rotations/zoom/contrast. Active only during training."""
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15),
        ],
        name="augmentation",
    )


def build_model(num_classes, img_size=(224, 224)):
    """Transfer learning: frozen pretrained feature extractor + trainable head.

    EfficientNet includes its own input rescaling, so images go in as 0-255.
    """
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=img_size + (3,), name=BACKBONE_NAME
    )
    backbone.trainable = False

    inputs = layers.Input(shape=img_size + (3,), name="image")
    x = augmentation()(inputs)
    x = backbone(x, training=False)  # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="leafguard")


def unfreeze_top(model, last_n):
    """Unfreeze the last `last_n` backbone layers for fine-tuning (BatchNorm stays frozen)."""
    backbone = model.get_layer(BACKBONE_NAME)
    backbone.trainable = True
    for layer in backbone.layers[:-last_n]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
