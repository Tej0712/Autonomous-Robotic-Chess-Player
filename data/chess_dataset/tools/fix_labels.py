import shutil, math
from pathlib import Path

# UPDATE THIS to your dataset root that contains train/valid/test folders
DATA_ROOT = Path("/Users/umeshsaitejapoola/Documents/Fall2025/Coms4020/sd07_joseph_hoane_1/data/chess_dataset/roboflow")
NC = 12  # classes 0..11

def is_valid_box(vals):
    # YOLO format: class cx cy w h (all floats 0..1 for coords/sizes)
    # We only validate coords here (class checked elsewhere)
    try:
        _, cx, cy, w, h = vals
        for v in (cx, cy, w, h):
            if not (0.0 <= v <= 1.0) or math.isnan(v):
                return False
        # zero-sized boxes are meaningless
        if w <= 0 or h <= 0:
            return False
        return True
    except Exception:
        return False

def parse_line(line):
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    try:
        c = int(float(parts[0]))
        nums = [float(p) for p in parts[1:]]
        return [c] + nums
    except Exception:
        return None

def fix_file(label_path, img_path, quarantine_dir):
    txt = label_path.read_text().strip()
    if not txt:
        # empty file is allowed → keep it
        return "empty-ok", 0, 0
    lines = [ln for ln in txt.splitlines() if ln.strip()]
    parsed = [parse_line(ln) for ln in lines]

    # If any line failed to parse, try to salvage others
    salvageable = [p for p in parsed if p is not None]

    if not salvageable:
        # Move pair to quarantine
        quarantine_pair(label_path, img_path, quarantine_dir)
        return "unparsed", 0, len(lines)

    classes = [p[0] for p in salvageable]
    mn, mx = min(classes), max(classes)

    # Detect 1-based files (all classes in 1..NC inclusive)
    one_based_file = (mn >= 1 and mx <= NC)
    fixed = []
    for p in salvageable:
        c, cx, cy, w, h = p
        if one_based_file:
            c -= 1  # shift 1-based -> 0-based

        # Validate class range after shifting
        if not (0 <= c < NC):
            # skip this line only
            continue

        # Validate box
        if not is_valid_box([c,cx,cy,w,h]):
            continue

        fixed.append([c, cx, cy, w, h])

    if not fixed:
        quarantine_pair(label_path, img_path, quarantine_dir)
        return "no-valid-lines", 0, len(lines)

    # write back
    with open(label_path, "w") as f:
        for c, cx, cy, w, h in fixed:
            f.write(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

    dropped = len(lines) - len(fixed)
    return ("fixed-1based" if one_based_file else "cleaned"), len(fixed), dropped

def quarantine_pair(label_path, img_path, quarantine_dir):
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    try:
        shutil.move(str(label_path), str(quarantine_dir / label_path.name))
    except Exception:
        pass
    if img_path.exists():
        try:
            shutil.move(str(img_path), str(quarantine_dir / img_path.name))
        except Exception:
            pass

def run_split(split):
    labels_dir = DATA_ROOT / split / "labels"
    images_dir = DATA_ROOT / split / "images"
    quarantine_dir = DATA_ROOT / split / "_quarantine"

    stats = {"empty-ok":0, "cleaned":0, "fixed-1based":0, "unparsed":0, "no-valid-lines":0}
    dropped_total = 0
    kept_total = 0

    for lp in sorted(labels_dir.glob("*.txt")):
        ip_jpg = images_dir / (lp.stem + ".jpg")
        ip_png = images_dir / (lp.stem + ".png")
        ip_jpeg = images_dir / (lp.stem + ".jpeg")

        img_path = ip_jpg if ip_jpg.exists() else (ip_png if ip_png.exists() else (ip_jpeg if ip_jpeg.exists() else Path()))
        status, kept, dropped = fix_file(lp, img_path, quarantine_dir)
        stats[status] = stats.get(status, 0) + 1
        kept_total += kept
        dropped_total += dropped

    print(f"\n[{split}]  Stats:", stats, "kept_lines:", kept_total, "dropped_lines:", dropped_total)

for split in ["train", "valid", "test"]:
    sp = DATA_ROOT / split
    if sp.exists():
        run_split(split)
