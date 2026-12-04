import json
from pathlib import Path
import pandas as pd
from .config import REPORT_DIR, MODEL_DIR

def main():
    rows = []
    for kind in ("cnn", "efficientnet"):
        p = REPORT_DIR / f"{kind}_metrics.json"
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf-8")))
    if not rows:
        raise SystemExit("No evaluation metrics found. Run: python src/evaluate_model.py --model all")
    df = pd.DataFrame(rows).sort_values(["f1_score", "accuracy"], ascending=False)
    df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    best = df.iloc[0]["model"]
    (REPORT_DIR / "best_model.txt").write_text(
        f"Best model by test F1-score (tie-break: accuracy): {best}\n"
        "This selection is based on the recorded test metrics. For rigorous model selection, "
        "choose using validation metrics and reserve test data for one final evaluation.\n",
        encoding="utf-8")
    print(df.to_string(index=False))
    print(f"\nBest model: {best}")
if __name__ == "__main__":
    main()
