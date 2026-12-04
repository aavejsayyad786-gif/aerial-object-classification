import json
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
from .config import CLASSIFICATION_DIR, REPORT_DIR, CLASS_NAMES

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

def main():
    summary = {}
    if not CLASSIFICATION_DIR.exists():
        raise SystemExit(f"Dataset not found: {CLASSIFICATION_DIR}. See README.md.")
    for split in ("TRAIN", "VALID", "TEST"):
        dirs = [p for p in CLASSIFICATION_DIR.iterdir()
                if p.is_dir() and p.name.lower() == split.lower()]
        if not dirs:
            print(f"WARNING: {split} folder missing")
            continue
        counts = {}
        for cls in CLASS_NAMES:
            cls_dir = next((p for p in dirs[0].iterdir()
                            if p.is_dir() and p.name.lower() == cls), None)
            counts[cls] = sum(1 for p in cls_dir.rglob("*")
                              if p.suffix.lower() in EXTS) if cls_dir else 0
        summary[split] = counts
    REPORT_DIR.mkdir(exist_ok=True)
    out = REPORT_DIR / "dataset_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    # Save a small sample grid for visual inspection.
    samples = []
    for cls in CLASS_NAMES:
        cls_dirs = list(CLASSIFICATION_DIR.glob(f"TRAIN/{cls}")) + list(CLASSIFICATION_DIR.glob(f"TRAIN/{cls.title()}"))
        if cls_dirs:
            samples.extend([(p, cls) for p in list(cls_dirs[0].glob("*")) if p.suffix.lower() in EXTS][:4])
    if samples:
        fig, axes = plt.subplots(1, len(samples), figsize=(4*len(samples), 4))
        if len(samples) == 1: axes = [axes]
        for ax, (path, label) in zip(axes, samples):
            ax.imshow(Image.open(path).convert("RGB"))
            ax.set_title(label); ax.axis("off")
        fig.tight_layout()
        fig.savefig(REPORT_DIR / "sample_images.png", dpi=150)
        plt.close(fig)
    print(f"Saved: {out}")

if __name__ == "__main__":
    main()
