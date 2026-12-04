import argparse
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="configs/object_detection.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--model", default="yolov8n.pt")
    a = p.parse_args()
    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz,
                project="runs/detect", name="aerial_yolo", patience=10)
    model.val(data=a.data, imgsz=a.imgsz)
if __name__ == "__main__":
    main()
