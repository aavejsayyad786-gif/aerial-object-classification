# Aerial Object Classification & Detection

A complete starter implementation for the project described in the supplied project brief.

## What is included
- Binary image classification: **Bird** vs **Drone**
- Custom CNN training
- EfficientNetB0 transfer-learning training
- Evaluation: accuracy, precision, recall, F1-score, confusion matrix, classification report
- Model comparison and best-model selection
- Streamlit image-upload application
- Optional YOLOv8 object-detection training and inference
- Dataset inspection utility
- Reproducible scripts and documentation

> **Important:** The supplied brief describes datasets but does not include the actual image files or trained weights. This package therefore contains the code and expected folder structure, not fabricated datasets, model weights, or performance results. Add your dataset and run training before claiming results or submitting predictions.

## 1. Requirements
Recommended: Windows 10/11 or Linux, Python 3.10 or 3.11, and (for training) a machine with sufficient RAM/storage. A CUDA-compatible GPU is helpful but not mandatory.

## 2. Install
```bash
py -3.11 -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

TensorFlow installation can vary by operating system and hardware. If TensorFlow fails to install, consult the official TensorFlow installation guide and install a compatible version for your Python/OS.

## 3. Add classification dataset
Arrange images exactly like this (folder names are case-insensitive in the loader):

```text
data/
  classification_dataset/
    TRAIN/
      bird/
      drone/
    VALID/
      bird/
      drone/
    TEST/
      bird/
      drone/
```

The project brief lists:
- TRAIN: bird 1,414; drone 1,248
- VALID: bird 217; drone 225
- TEST: bird 121; drone 94

The scripts use the images you actually provide; they do not generate these counts.

## 4. Inspect dataset
```bash
python src/inspect_dataset.py
```
Writes `reports/dataset_summary.json` and sample image grids under `reports/`.

## 5. Train classification models
Train the custom CNN:
```bash
python src/train_model.py --model cnn --epochs 20 --batch-size 32
```

Train EfficientNetB0 transfer learning:
```bash
python src/train_model.py --model efficientnet --epochs 15 --batch-size 32
```

You can also use `--model both` to train both sequentially. Example:
```bash
python src/train_model.py --model both --epochs 20
```

Models and training histories are saved in `models/`. Training curves are saved in `reports/`.

## 6. Evaluate and compare
```bash
python src/evaluate_model.py --model all
python src/compare_models.py
```
Evaluation outputs include confusion matrices, classification reports, and metrics JSON/CSV. The comparison script selects the best model by test F1-score (then accuracy) when both evaluated results exist. Use the test set only for final evaluation, not iterative tuning.

## 7. Run Streamlit app
After training at least one classifier:
```bash
streamlit run app.py
```
Upload a JPG/PNG image. The app displays Bird/Drone prediction and confidence. If both models exist, choose which model to use.

## 8. Optional YOLOv8 object detection
Expected dataset:
```text
data/object_detection_Dataset/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
```
Each label `.txt` row must follow YOLO format:
`class_id x_center y_center width height` (normalized 0–1).

Create `data/object_detection.yaml` (template is included at `configs/object_detection.yaml`; update paths and class names to match your labels). Then:
```bash
pip install ultralytics
python src/train_yolo.py --data configs/object_detection.yaml --epochs 50
python src/predict_yolo.py --weights runs/detect/aerial_yolo/weights/best.pt --source data/object_detection_Dataset/images/test
```

**YOLO class names:** The brief says bird/drone classification, but does not specify the detection class-ID mapping or exact detection class names. Confirm the mapping from your annotation files before editing `configs/object_detection.yaml`. The included default is `bird, drone`; change it if your labels use a different mapping.

## 9. Project structure
```text
aerial_object_classification_detection/
├── app.py
├── requirements.txt
├── .env.example
├── README.md
├── configs/
│   └── object_detection.yaml
├── data/
│   ├── classification_dataset/{TRAIN,VALID,TEST}/...
│   └── object_detection_Dataset/{images,labels}/...
├── models/
├── notebooks/
│   └── project_workflow.ipynb
├── reports/
├── src/
│   ├── config.py
│   ├── data_utils.py
│   ├── inspect_dataset.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── compare_models.py
│   ├── train_yolo.py
│   └── predict_yolo.py
└── tests/
    └── test_data_utils.py
```

## 10. Deliverables checklist
- [ ] Add the real classification dataset.
- [ ] Train and save Custom CNN.
- [ ] Train and save EfficientNetB0 transfer-learning model.
- [ ] Evaluate both models and save test metrics.
- [ ] Review comparison report and record actual results.
- [ ] Run Streamlit and test several unseen images.
- [ ] (Optional) Confirm detection label mapping, train YOLOv8, and test bounding boxes.
- [ ] Add screenshots/video of your own running application.
- [ ] Add your GitHub repository URL and project-specific details before submission.

## Notes
- Image input is resized to 224×224 and scaled to [0, 1] for the custom CNN.
- EfficientNetB0 uses its built-in preprocessing layer and ImageNet weights.
- Training uses early stopping and best-validation-loss checkpointing.
- A prediction is not proof of real-world reliability; test on representative images.
