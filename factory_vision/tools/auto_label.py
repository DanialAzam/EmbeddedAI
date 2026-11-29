"""Pre-label people on collected frames with a big COCO model, so you only draw the machines.

    python tools/auto_label.py --src data/detector/raw --model yolov8x.pt --val 0.15

Safe to re-run after collecting more frames: images already in the dataset keep their split and
their (hand-corrected) labels; only new images are added and pre-labelled. --overwrite re-labels
everything and DESTROYS your manual edits.

Writes a YOLO dataset to data/detector/dataset/{images,labels}/{train,val}. Person boxes are
pre-filled (class 0). Then open the dataset in a labelling tool to FIX the people boxes and ADD
machine boxes (classes from data/detector/data.yaml):
  * CVAT          https://www.cvat.ai            (import/export "YOLO 1.1")
  * Label Studio  https://labelstud.io           (YOLO import/export)
  * labelImg / X-AnyLabeling  https://github.com/CVHub520/X-AnyLabeling  (opens the folders directly)
"""
from __future__ import annotations

import argparse
import hashlib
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
    ap.add_argument("--overwrite", action="store_true",
                    help="re-label images already in the dataset (destroys hand-corrected labels)")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    person = [k for k, v in model.names.items() if v == "person"][0]

    imgs = sorted(p for p in Path(args.src).rglob("*") if p.suffix.lower() in IMG_EXT)
    out = Path(args.out)
    added = kept = n_val = 0
    for i, p in enumerate(imgs):
        existing = next((s for s in ("train", "val") if (out / "images" / s / p.name).exists()), None)
        if existing and not args.overwrite:
            kept += 1          # keep its split and its hand-corrected labels
            continue
        # stable split from the file name: re-runs never move an image between train and val
        split = existing or ("val" if int(hashlib.md5(p.name.encode()).hexdigest(), 16) % 1000 < args.val * 1000
                             else "train")
        n_val += split == "val"
        added += 1
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        dst = out / "images" / split / p.name
        shutil.copy2(p, dst)
        r = model.predict(str(p), conf=args.conf, classes=[person], device=args.device, verbose=False)[0]
        lines = [f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in r.boxes.xywhn.tolist()]
        (out / "labels" / split / (p.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        if i % 50 == 0:
            print(f"{i}/{len(imgs)}")
    print(f"done: {added} images labelled ({added - n_val} train, {n_val} val), {kept} already labelled kept -> {out}.\n"
          "Now fix people + add machines in CVAT / X-AnyLabeling.")


if __name__ == "__main__":
    main()
