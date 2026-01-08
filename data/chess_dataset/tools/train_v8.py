from ultralytics import YOLO
from pathlib import Path

HERE = Path(__file__).resolve()
DS_DIR = HERE.parents[1]                 # data/chess_dataset
ROOT   = HERE.parents[3]                 # repo root

DATA    = DS_DIR / "data.yaml"
MODEL   = ROOT / "yolov8n.pt"            # base weights
PROJECT = ROOT / "runs" / "detect"
NAME    = "chess_v8_ft"

if __name__ == "__main__":
    model = YOLO(str(MODEL))
    model.train(
        data=str(DATA),
        epochs=50,
        imgsz=640,
        batch=16,
        device="mps",     # "cuda:0" on NVIDIA; "cpu" if needed
        workers=0,
        amp=False,        # keep False on MPS; True is ok on CUDA
        project=str(PROJECT),
        name=NAME,
        patience=25,
    )
