"""Evaluate the trained model on the held-out test set.

Usage:  python evaluate.py
Writes: reports/classification_report.txt, reports/confusion_matrix.png
"""
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

import config
from data import load_datasets


def main():
    config.REPORTS_DIR.mkdir(exist_ok=True)
    _, _, test_ds, _ = load_datasets()
    class_names = json.loads(config.CLASSES_PATH.read_text())
    model = tf.keras.models.load_model(config.MODEL_PATH)

    y_true, y_pred = [], []
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(probs, axis=1))
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    acc = (y_true == y_pred).mean()
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    text = f"Test accuracy: {acc:.4f}  ({len(y_true)} images)\n\n{report}"
    print(text)
    (config.REPORTS_DIR / "classification_report.txt").write_text(text)

    cm = confusion_matrix(y_true, y_pred)
    size = max(8, len(class_names) * 0.6)
    fig, ax = plt.subplots(figsize=(size, size))
    short = [c.replace("___", " ").replace("_", " ") for c in class_names]
    ConfusionMatrixDisplay(cm, display_labels=short).plot(ax=ax, xticks_rotation=90, cmap="Greens", colorbar=False)
    ax.set_title(f"Confusion matrix (test accuracy {acc:.2%})")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "confusion_matrix.png", dpi=150)
    print(f"Saved reports to {config.REPORTS_DIR}/")


if __name__ == "__main__":
    main()
