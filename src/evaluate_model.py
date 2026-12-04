import argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)
from .config import MODEL_DIR, REPORT_DIR, CLASS_NAMES
from .data_utils import make_dataset

def evaluate(kind, batch_size):
    path = MODEL_DIR / f"{kind}_best.keras"
    if not path.exists():
        print(f"Skipping {kind}: {path.name} not found. Train it first.")
        return None
    ds = make_dataset("TEST", batch_size, training=False)
    model = tf.keras.models.load_model(path)
    y_true = np.concatenate([y.numpy().ravel() for _, y in ds]).astype(int)
    probs = model.predict(ds, verbose=0).ravel()
    y_pred = (probs >= 0.5).astype(int)
    metrics = {
        "model": kind,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    (REPORT_DIR / f"{kind}_metrics.json").write_text(json.dumps(metrics, indent=2))
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                   zero_division=0)
    (REPORT_DIR / f"{kind}_classification_report.txt").write_text(report)
    disp = ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred),
                                  display_labels=CLASS_NAMES)
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"{kind} - Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / f"{kind}_confusion_matrix.png")
    plt.close()
    print(json.dumps(metrics, indent=2))
    print(report)
    return metrics

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["cnn", "efficientnet", "all"], default="all")
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args()
    kinds = ["cnn", "efficientnet"] if a.model == "all" else [a.model]
    rows = [r for k in kinds if (r := evaluate(k, a.batch_size)) is not None]
    if rows:
        pd.DataFrame(rows).to_csv(REPORT_DIR / "evaluation_metrics.csv", index=False)

if __name__ == "__main__":
    main()
