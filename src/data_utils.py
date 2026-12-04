from pathlib import Path
import tensorflow as tf
from .config import CLASSIFICATION_DIR, IMAGE_SIZE, CLASS_NAMES, SEED

def find_split_dir(split):
    """Find TRAIN/VALID/TEST directories, allowing common case variations."""
    if not CLASSIFICATION_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {CLASSIFICATION_DIR}\n"
            "Create data/classification_dataset/{TRAIN,VALID,TEST}/{bird,drone}/."
        )
    candidates = {p.name.lower(): p for p in CLASSIFICATION_DIR.iterdir() if p.is_dir()}
    key = split.lower()
    if key not in candidates:
        raise FileNotFoundError(f"Missing {split} folder inside {CLASSIFICATION_DIR}")
    return candidates[key]

def make_dataset(split, batch_size=32, training=False):
    folder = find_split_dir(split)
    ds = tf.keras.utils.image_dataset_from_directory(
        folder,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=training,
        seed=SEED,
    )
    if training:
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomContrast(0.10),
        ], name="augmentation")
        ds = ds.map(lambda x, y: (aug(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)
