"""Pre-label people on collected frames with a big COCO model, so you only draw the machines.

    python tools/auto_label.py --src data/detector/raw --model yolov8x.pt --val 0.15

Writes a YOLO dataset to data/detector/dataset/{images,labels}/{train,val}. Person boxes are
pre-filled (class 0). Then open the dataset in a labelling tool to FIX the people boxes and ADD
machine boxes (classes from data/detector/data.yaml):
  * CVAT          https://www.cvat.ai            (import/export "YOLO 1.1")
  * Label Studio  https://labelstud.io           (YOLO import/export)
  * labelImg / X-AnyLabeling  https://github.com/CVHub520/X-AnyLabeling  (opens the folders directly)
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fv.config import DATA_DIR  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DATA_DIR / "detector" / "raw"))
    ap.add_argument("--out", default=str(DATA_DIR / "detector" / "dataset"))
    ap.add_argument("--model", default="yolov8x.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--val", type=float, default=0.15, help="fraction for validation")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    person = [k for k, v in model.names.items() if v == "person"][0]

    imgs = [p for p in Path(args.src).rglob("*") if p.suffix.lower() in IMG_EXT]
    random.seed(0)
    random.shuffle(imgs)
    n_val = int(len(imgs) * args.val)
    out = Path(args.out)
    for i, p in enumerate(imgs):
        split = "val" if i < n_val else "train"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        dst = out / "images" / split / p.name
        shutil.copy2(p, dst)
        r = model.predict(str(p), conf=args.conf, classes=[person], device=args.device, verbose=False)[0]
        lines = [f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in r.boxes.xywhn.tolist()]
        (out / "labels" / split / (p.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        if i % 50 == 0:
            print(f"{i}/{len(imgs)}")
    print(f"done: {len(imgs) - n_val} train, {n_val} val -> {out}. Now fix people + add machines in CVAT / X-AnyLabeling.")


if __name__ == "__main__":
    main()
