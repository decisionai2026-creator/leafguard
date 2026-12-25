"""Grad-CAM: shows which parts of the leaf drove the model's prediction."""
import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")
from matplotlib import cm

from model import BACKBONE_NAME

LAST_CONV = "top_activation"  # last conv activation inside EfficientNetB0


def _split_model(model):
    """Build (image -> conv feature map) and (feature map -> class probs) sub-models."""
    backbone = model.get_layer(BACKBONE_NAME)
    feature_model = tf.keras.Model(backbone.inputs, backbone.get_layer(LAST_CONV).output)

    head_in = tf.keras.Input(shape=feature_model.output.shape[1:])
    x = head_in
    # remaining backbone layers after LAST_CONV (none for B0), then the head
    for name in ["gap", "dropout", "predictions"]:
        x = model.get_layer(name)(x)
    head_model = tf.keras.Model(head_in, x)
    return feature_model, head_model


def make_heatmap(model, image, class_index=None):
    """image: float array (H, W, 3) in 0-255. Returns heatmap (h, w) in 0-1 and class index."""
    feature_model, head_model = _split_model(model)
    batch = tf.convert_to_tensor(image[None, ...], dtype=tf.float32)

    with tf.GradientTape() as tape:
        features = feature_model(batch, training=False)
        tape.watch(features)
        preds = head_model(features, training=False)
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        score = preds[:, class_index]

    grads = tape.gradient(score, features)[0]          # (h, w, channels)
    weights = tf.reduce_mean(grads, axis=(0, 1))       # importance of each channel
    heatmap = tf.reduce_sum(features[0] * weights, axis=-1)
    heatmap = tf.nn.relu(heatmap)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), class_index


def overlay(image, heatmap, alpha=0.4):
    """Blend a 0-1 heatmap onto a 0-255 image. Returns uint8 RGB."""
    h, w = image.shape[:2]
    heat = tf.image.resize(heatmap[..., None], (h, w)).numpy()[..., 0]
    colored = cm.jet(heat)[..., :3] * 255
    out = (1 - alpha) * image.astype(np.float32) + alpha * colored
    return np.clip(out, 0, 255).astype(np.uint8)
