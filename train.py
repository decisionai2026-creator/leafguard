"""Train LeafGuard in two stages and save the model.

Usage:  python train.py
"""
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

import config
from data import load_datasets
from model import build_model, unfreeze_top


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
        tf.keras.callbacks.ModelCheckpoint(config.MODEL_PATH, monitor="val_accuracy", save_best_only=True),
    ]


def plot_history(histories, path):
    acc, val_acc, loss, val_loss = [], [], [], []
    for h in histories:
        acc += h.history["accuracy"]
        val_acc += h.history["val_accuracy"]
        loss += h.history["loss"]
        val_loss += h.history["val_loss"]
    split = len(histories[0].history["accuracy"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (tr, va, name) in zip(axes, [(acc, val_acc, "Accuracy"), (loss, val_loss, "Loss")]):
        ax.plot(tr, label="train")
        ax.plot(va, label="validation")
        ax.axvline(split - 0.5, color="gray", linestyle="--", label="fine-tuning starts")
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved training curves to {path}")


def main():
    config.MODEL_DIR.mkdir(exist_ok=True)
    config.REPORTS_DIR.mkdir(exist_ok=True)

    train_ds, val_ds, _, class_names = load_datasets()
    print(f"Found {len(class_names)} classes: {class_names}")
    config.CLASSES_PATH.write_text(json.dumps(class_names, indent=2))

    model = build_model(len(class_names), config.IMG_SIZE)

    print("\n=== Stage 1: training the new head (backbone frozen) ===")
    compile_model(model, config.HEAD_LR)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=config.HEAD_EPOCHS, callbacks=callbacks())

    print(f"\n=== Stage 2: fine-tuning the last {config.UNFREEZE_LAST_N} backbone layers ===")
    unfreeze_top(model, config.UNFREEZE_LAST_N)
    compile_model(model, config.FINE_TUNE_LR)  # recompile after changing trainable flags
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=config.FINE_TUNE_EPOCHS, callbacks=callbacks())

    model.save(config.MODEL_PATH)
    print(f"\nModel saved to {config.MODEL_PATH}")
    plot_history([h1, h2], config.REPORTS_DIR / "training_curves.png")


if __name__ == "__main__":
    main()
