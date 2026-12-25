"""Predict the disease of one leaf image from the command line.

Usage:  python predict.py path/to/leaf.jpg
"""
import json
import sys

import numpy as np
import tensorflow as tf
from PIL import Image

import config
from treatments import get_treatment, pretty_name


def load():
    model = tf.keras.models.load_model(config.MODEL_PATH)
    class_names = json.loads(config.CLASSES_PATH.read_text())
    return model, class_names


def prepare(image):
    """PIL image -> float32 array (224, 224, 3) in 0-255, as the model expects."""
    image = image.convert("RGB").resize(config.IMG_SIZE)
    return np.asarray(image, dtype=np.float32)


def predict(model, class_names, array, top_k=3):
    probs = model.predict(array[None, ...], verbose=0)[0]
    order = np.argsort(probs)[::-1][:top_k]
    return [(class_names[i], float(probs[i])) for i in order]


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python predict.py path/to/leaf.jpg")
    model, class_names = load()
    results = predict(model, class_names, prepare(Image.open(sys.argv[1])))

    best, conf = results[0]
    print(f"\nPrediction: {pretty_name(best)}  ({conf:.1%} confidence)")
    print(f"Advice:     {get_treatment(best)}\n")
    print("Top 3:")
    for name, p in results:
        print(f"  {pretty_name(name):45s} {p:.1%}")


if __name__ == "__main__":
    main()
