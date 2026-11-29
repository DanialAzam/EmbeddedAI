"""Draw ROI zones on each camera and save them to config/zones.json.

    python tools/roi_editor.py --camera cam01            # grabs a live frame from the camera
    python tools/roi_editor.py --camera cam01 --image snapshot.jpg

Mouse / keys
    left click   add a polygon point
    right click  remove the last point
    ENTER        finish polygon -> asks for zone name and type in the terminal
    1..5         set type for the NEXT polygon: 1 machine 2 walkway 3 restricted 4 ignore 5 count
    d            delete the last saved zone
    s            save to config/zones.json
    q / ESC      quit (asks to save if there are changes)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fv.config import load_cameras, load_zones, save_zones  # noqa: E402
from fv.zones import ZONE_TYPES, CameraZones  # noqa: E402


def grab_frame(url: str, tries: int = 50):
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    frame = None
    for _ in range(tries):  # skip the first frames, they are often grey while the decoder syncs
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True, help="camera id from config/cameras.yaml")
    ap.add_argument("--image", help="use this image instead of grabbing from the camera")
    args = ap.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
    else:
        cams = {c["id"]: c for c in load_cameras(only_enabled=False)}
        if args.camera not in cams:
            sys.exit(f"unknown camera {args.camera}; known: {list(cams)}")
        frame = grab_frame(cams[args.camera]["url"])
    if frame is None:
        sys.exit("could not get a frame")

    zones = load_zones()
    h, w = frame.shape[:2]
    cam = zones.setdefault(args.camera, {"_size": [w, h], "zones": []})
    ow, oh = cam.get("_size") or (w, h)
    if (ow, oh) != (w, h):  # zones were drawn on another resolution: bring them into this frame's pixels
        for z in cam["zones"]:
            z["points"] = [[round(x * w / ow), round(y * h / oh)] for x, y in z["points"]]
    cam["_size"] = [w, h]
    pts: list[list[int]] = []
    ztype = ["machine"]
    dirty = [False]

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append([x, y])
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    win = f"ROI editor - {args.camera}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        img = CameraZones(cam).draw(frame.copy())
        if pts:
            cv2.polylines(img, [np.array(pts, np.int32)], False, (255, 0, 255), 2)
            for p in pts:
                cv2.circle(img, tuple(p), 4, (255, 0, 255), -1)
        cv2.putText(img, f"next type: {ztype[0]}  (1-5 change, ENTER finish, s save, d delete, q quit)",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(win, img)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
            ztype[0] = ZONE_TYPES[k - ord("1")]
        elif k in (10, 13) and len(pts) >= 3:   # ENTER is 13 on Windows, 10 or 13 on Linux
            default = f"{args.camera}_{ztype[0]}_{len(cam['zones']) + 1}"   # unique across cameras
            name = input(f"Zone name (type={ztype[0]}) [{default}]: ").strip() or default
            cam["zones"].append({"name": name, "type": ztype[0], "points": [list(p) for p in pts]})
            pts.clear()
            dirty[0] = True
        elif k == ord("d") and cam["zones"]:
            removed = cam["zones"].pop()
            print("deleted", removed["name"])
            dirty[0] = True
        elif k == ord("s"):
            save_zones(zones)
            dirty[0] = False
            print("saved config/zones.json")
        elif k in (ord("q"), 27):
            if dirty[0] and input("Save changes? [Y/n] ").strip().lower() != "n":
                save_zones(zones)
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
