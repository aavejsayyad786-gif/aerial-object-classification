import argparse
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True, help="Image, folder, video, or webcam index")
    p.add_argument("--conf", type=float, default=0.25)
    a = p.parse_args()
    model = YOLO(a.weights)
    model.predict(source=a.source, conf=a.conf, save=True,
                  project="runs/predict", name="aerial_results")
if __name__ == "__main__":
    main()
