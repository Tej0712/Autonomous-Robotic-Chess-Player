import sys, cv2, numpy as np
from ultralytics import YOLO

# --- import your local utilities ---
# If your files are elsewhere, adjust the imports/paths accordingly.
from warp_board import warp_to_topdown        # expects TL=0, TR=1, BR=2, BL=3
from image_to_fen import boxes_to_grid, grid_to_fen

def run(image_path, weights, conf=0.35, iou=0.6, board_px=800):
    bgr = cv2.imread(image_path)
    top, _ = warp_to_topdown(bgr, dest=board_px)   # ArUco → homography
    model = YOLO(weights)
    r = model.predict(source=top, imgsz=board_px, conf=conf, iou=iou, verbose=False)[0]
    boxes = r.boxes.data.cpu().numpy()  # [x1,y1,x2,y2,conf,cls]
    grid = boxes_to_grid(boxes, board_size=board_px)
    fen = grid_to_fen(grid)
    print(fen)
    return fen

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python fen_from_image.py <image> <weights> [conf] [iou]")
        sys.exit(1)
    img = sys.argv[1]
    wts = sys.argv[2]
    conf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.35
    iou  = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
    run(img, wts, conf, iou)
