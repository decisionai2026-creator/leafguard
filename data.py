"""Dataset loading: train / validation / test splits from a class-per-folder directory."""
import tensorflow as tf
import config


def load_datasets():
    """Returns (train_ds, val_ds, test_ds, class_names).

    Splits the data once into train and a holdout; the holdout is then halved
    into validation and test, so the test set is never seen during training.
    """
    holdout = config.VAL_SPLIT + config.TEST_SPLIT
    common = dict(
        directory=config.DATA_DIR,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        seed=config.SEED,
        validation_split=holdout,
        label_mode="int",
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(subset="training", shuffle=True, **common)
    hold_ds = tf.keras.utils.image_dataset_from_directory(subset="validation", shuffle=True, **common)
    class_names = train_ds.class_names

    n = hold_ds.cardinality().numpy()
    n_val = max(1, int(n * config.VAL_SPLIT / holdout))
    val_ds = hold_ds.take(n_val)
    test_ds = hold_ds.skip(n_val)

    auto = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(auto)
    val_ds = val_ds.cache().prefetch(auto)
    test_ds = test_ds.cache().prefetch(auto)
    return train_ds, val_ds, test_ds, class_names
