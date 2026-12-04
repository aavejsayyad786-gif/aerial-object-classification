import argparse, json
import matplotlib.pyplot as plt
import tensorflow as tf
from .config import MODEL_DIR, REPORT_DIR, IMAGE_SIZE, CLASS_NAMES
from .data_utils import make_dataset

def build_cnn():
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = tf.keras.layers.Rescaling(1./255)(inputs)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(0.20)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.40)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs, name="custom_cnn")

def build_efficientnet():
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=(*IMAGE_SIZE, 3)
    )
    base.trainable = False
    x = base(inputs, training=False)  # EfficientNet includes input rescaling.
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs, name="efficientnet_b0")

def train_one(kind, epochs, batch_size):
    train_ds = make_dataset("TRAIN", batch_size, training=True)
    val_ds = make_dataset("VALID", batch_size, training=False)
    model = build_cnn() if kind == "cnn" else build_efficientnet()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy", metrics=["accuracy"])
    model_path = MODEL_DIR / f"{kind}_best.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                         restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss",
                                           save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2,
                                             factor=0.3, min_lr=1e-6),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                        callbacks=callbacks)
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    (REPORT_DIR / f"{kind}_history.json").write_text(json.dumps(hist, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(hist["accuracy"], label="train")
    axes[0].plot(hist["val_accuracy"], label="validation")
    axes[0].set_title("Accuracy"); axes[0].legend()
    axes[1].plot(hist["loss"], label="train")
    axes[1].plot(hist["val_loss"], label="validation")
    axes[1].set_title("Loss"); axes[1].legend()
    fig.tight_layout(); fig.savefig(REPORT_DIR / f"{kind}_training_curves.png")
    plt.close(fig)
    print(f"Saved best model: {model_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "efficientnet", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    kinds = ["cnn", "efficientnet"] if args.model == "both" else [args.model]
    for kind in kinds:
        print(f"\nTraining {kind}...")
        train_one(kind, args.epochs, args.batch_size)

if __name__ == "__main__":
    main()
