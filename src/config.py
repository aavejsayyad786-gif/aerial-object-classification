from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
CLASSIFICATION_DIR = DATA_DIR / "classification_dataset"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
IMAGE_SIZE = (224, 224)
CLASS_NAMES = ["bird", "drone"]
SEED = 42

for folder in (MODEL_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)
