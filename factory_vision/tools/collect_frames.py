"""Save frames from your Dahua cameras to build a detector training set (people + machines).

    python tools/collect_frames.py --every 30 --minutes 60          # all cameras
    python tools/collect_frames.py --camera cam03 --every 10 --count 200

Frames go to data/detector/raw/<camera>/. Collect at different shifts / lighting so the model
sees night IR images, crowded and empty scenes, and machines both running and idle.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fv.config import DATA_DIR, load_cameras  # noqa: E402
from fv.streams import StreamManager  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", help="only this camera id")
    ap.add_argument("--every", type=float, default=30, help="seconds between saved frames per camera")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--count", type=int, default=0, help="stop after N frames per camera (0 = no limit)")
    args = ap.parse_args()

    cams = [c for c in load_cameras() if not args.camera or c["id"] == args.camera]
    sm = StreamManager(cams, target_fps=2, reconnect_seconds=5).start()
    out = DATA_DIR / "detector" / "raw"
    last = {c["id"]: 0.0 for c in cams}
    saved = {c["id"]: 0 for c in cams}
    end = time.time() + args.minutes * 60
    try:
        while time.time() < end:
            for cam_id, ts, frame in sm.new_frames():
                if ts - last[cam_id] < args.every or (args.count and saved[cam_id] >= args.count):
                    continue
                d = out / cam_id
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{cam_id}_{int(ts * 1000)}.jpg"), frame)
                last[cam_id] = ts
                saved[cam_id] += 1
            if args.count and all(v >= args.count for v in saved.values()):
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    sm.stop()
    print("saved:", saved)


if __name__ == "__main__":
    main()
