# data/chess_dataset/tools/predict_v8.py
from ultralytics import YOLO
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
RUNS = ROOT / "runs" / "detect"
WEIGHTS = RUNS / "chess_v8_kaggle" / "weights" / "best.pt"  # after training

def main():
    source = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parents[1] / "valid" / "images")
    print(f"[predict] MODEL  = {WEIGHTS}")
    print(f"[predict] SOURCE = {source}")
    model = YOLO(str(WEIGHTS))
    model.predict(source=source, imgsz=640, conf=0.35, device="mps", save=True, name="chess_v8_pred")

if __name__ == "__main__":
    main()
