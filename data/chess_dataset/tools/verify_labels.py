import argparse, pathlib, shutil

def scan(dataset_dir: pathlib.Path, nc: int, fix: bool):
    bad_total = 0
    for p in dataset_dir.rglob("labels/*.txt"):
        lines = p.read_text().splitlines()
        out = []
        changed = False
        for i, ln in enumerate(lines, 1):
            if not ln.strip():
                changed = True
                continue
            parts = ln.split()
            if len(parts) < 5:
                print(f"[BAD] {p}:{i} -> not enough fields")
                bad_total += 1; changed = True; continue
            try:
                cid = int(float(parts[0]))
            except Exception:
                print(f"[BAD] {p}:{i} -> non-numeric class id: {parts[0]}")
                bad_total += 1; changed = True; continue
            if cid < 0 or cid >= nc:
                print(f"[BAD] {p}:{i} -> class id {cid} out of range 0..{nc-1}")
                bad_total += 1; changed = True; continue
            parts[0] = str(cid)  # normalize
            out.append(" ".join(parts))
        if fix and changed:
            backup = p.with_suffix(".bak")
            shutil.copy2(p, backup)
            p.write_text("\n".join(out) + ("\n" if out else ""))
            print(f"[FIXED] {p} (backup -> {backup.name})")
    if bad_total == 0:
        print("Labels look good.")
    else:
        print(f"Found {bad_total} bad lines.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/chess_dataset", help="root of your dataset")
    ap.add_argument("--nc", type=int, default=12)
    ap.add_argument("--fix", action="store_true", help="remove bad lines and normalize class ids")
    args = ap.parse_args()
    scan(pathlib.Path(args.dataset), args.nc, args.fix)
