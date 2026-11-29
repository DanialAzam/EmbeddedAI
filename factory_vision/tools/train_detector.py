"""Fine-tune YOLOv8 on your own classes: person + your machines.

    python tools/train_detector.py --model yolov8m.pt --epochs 100 --imgsz 960 --batch 16

Starts from COCO weights (already strong on people) and learns your machine classes.
Tips
  * 300-1000 labelled frames across all 16 cameras is a good first round; add hard cases later
    (machines the model calls "person", people half-hidden behind machines, night IR frames).
  * Keep class 0 = person (pipeline uses detector.person_class from config/settings.yaml).
  * Afterwards set detector.weights in config/settings.yaml to the printed best.pt path.
  * Optional speed-up for deployment: export to TensorRT with --export engine.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fv.config import DATA_DIR, ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_DIR / "detector" / "data.yaml"))
    ap.add_argument("--model", default="yolov8m.pt", help="yolov8s/m/l.pt (or yolo11m.pt)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="factory")
    ap.add_argument("--export", choices=["onnx", "engine"], help="export best.pt after training")
    args = ap.parse_args()

    # make the dataset path absolute so training works from any working directory
    cfg = yaml.safe_load(Path(args.data).read_text())
    if not Path(cfg["path"]).is_absolute():
        cfg["path"] = str(ROOT / cfg["path"])
    tmp = Path(tempfile.gettempdir()) / "fv_data.yaml"
    tmp.write_text(yaml.safe_dump(cfg))

    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(data=str(tmp), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
                project=str(ROOT / "runs" / "detect"), name=args.name, patience=30,
                mosaic=1.0, hsv_v=0.5, fliplr=0.5)  # strong brightness aug helps with IR / night
    best = Path(model.trainer.best)
    print("\nBest weights:", best)
    metrics = YOLO(str(best)).val(data=str(tmp), imgsz=args.imgsz, device=args.device)
    print("mAP50-95:", metrics.box.map, " mAP50:", metrics.box.map50)
    if args.export:
        from ultralytics.utils import DEFAULT_CFG_DICT
        fp16 = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}  # newer ultralytics renamed it
        out = YOLO(str(best)).export(format=args.export, imgsz=args.imgsz, device=args.device, **fp16)
        print("Exported:", out)
    print(f"\nSet detector.weights in config/settings.yaml to:\n  {best}")


if __name__ == "__main__":
    main()
