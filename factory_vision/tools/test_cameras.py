"""Check that every camera in config/cameras.yaml opens and report resolution / FPS.

    python tools/test_cameras.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
from fv.config import load_cameras  # noqa: E402

for c in load_cameras(only_enabled=False):
    t = time.time()
    cap = cv2.VideoCapture(c["url"], cv2.CAP_FFMPEG)
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    if ok:
        print(f"OK   {c['id']:8s} {frame.shape[1]}x{frame.shape[0]}  fps={cap.get(cv2.CAP_PROP_FPS):.0f}  "
              f"open={time.time() - t:.1f}s")
    else:
        print(f"FAIL {c['id']:8s} {c['url'].split('@')[-1]}")
    cap.release()
