"""Threaded RTSP readers for Dahua cameras.

Each camera gets its own thread that always keeps only the NEWEST frame, so a slow
GPU never builds up latency. Broken streams reconnect automatically.
"""
from __future__ import annotations

import os
import threading
import time

import cv2

# Force TCP for RTSP: far fewer smeared/grey frames than UDP on factory networks.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")


class CameraStream:
    def __init__(self, cam_id: str, url: str, target_fps: float = 10, reconnect_seconds: float = 5):
        self.cam_id = cam_id
        self.url = url
        self.min_interval = 1.0 / target_fps if target_fps else 0
        self.reconnect_seconds = reconnect_seconds
        self._frame = None
        self._frame_ts = 0.0
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.connected = False
        self._thread = threading.Thread(target=self._run, name=f"cam-{cam_id}", daemon=True)

    def start(self) -> "CameraStream":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _open(self):
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self) -> None:
        while not self._stop.is_set():
            cap = self._open()
            if not cap.isOpened():
                self.connected = False
                print(f"[{self.cam_id}] cannot open stream, retrying in {self.reconnect_seconds}s")
                time.sleep(self.reconnect_seconds)
                continue
            self.connected = True
            last = 0.0
            while not self._stop.is_set():
                ok = cap.grab()  # reads + decodes (H.264 needs every frame); retrieve() only converts kept frames
                if not ok:
                    print(f"[{self.cam_id}] stream lost, reconnecting")
                    break
                now = time.time()
                if now - last < self.min_interval:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                last = now
                with self._lock:
                    self._frame, self._frame_ts = frame, now
                    self._seq += 1
            cap.release()
            self.connected = False
            time.sleep(self.reconnect_seconds)

    def read(self):
        """Return (seq, timestamp, frame) of the newest frame, or (seq, ts, None)."""
        with self._lock:
            return self._seq, self._frame_ts, self._frame


class StreamManager:
    def __init__(self, cameras: list[dict], target_fps: float, reconnect_seconds: float):
        self.streams = {c["id"]: CameraStream(c["id"], c["url"], target_fps, reconnect_seconds) for c in cameras}
        self._last_seq = {cid: 0 for cid in self.streams}

    def start(self) -> "StreamManager":
        for s in self.streams.values():
            s.start()
        return self

    def stop(self) -> None:
        for s in self.streams.values():
            s.stop()

    def new_frames(self) -> list[tuple[str, float, "cv2.Mat"]]:
        """Frames that arrived since the previous call: [(cam_id, ts, frame), ...]."""
        out = []
        for cid, s in self.streams.items():
            seq, ts, frame = s.read()
            if frame is not None and seq != self._last_seq[cid]:
                self._last_seq[cid] = seq
                out.append((cid, ts, frame))
        return out
