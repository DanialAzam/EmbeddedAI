"""ROI zones: polygons per camera, drawn with tools/roi_editor.py.

Zone types (free text, these are the defaults the editor offers):
  machine     - area where a machine stands. Used to suppress false "person" detections
                (robot arms, mannequins, hanging coats) and to log people working at machines.
  walkway     - normal walking area.
  restricted  - entering it creates an alert event.
  ignore      - detections inside are dropped completely (e.g. a poster of a person, a mirror).
  count       - any area you want people counts / dwell time for.
"""
from __future__ import annotations

import cv2
import numpy as np

ZONE_TYPES = ["machine", "walkway", "restricted", "ignore", "count"]


class Zone:
    def __init__(self, name: str, ztype: str, points: list[list[float]]):
        self.name = name
        self.type = ztype
        self.poly = np.asarray(points, dtype=np.float32)

    def contains(self, x: float, y: float) -> bool:
        return cv2.pointPolygonTest(self.poly, (float(x), float(y)), False) >= 0

    def overlap_ratio(self, box) -> float:
        """Fraction of the box area that lies inside the polygon (approximate, via mask)."""
        x1, y1, x2, y2 = [int(v) for v in box]
        w, h = max(x2 - x1, 1), max(y2 - y1, 1)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(self.poly - [x1, y1]).astype(np.int32)], 1)
        return float(mask.sum()) / (w * h)


class CameraZones:
    """All zones of one camera, scaled to the live frame size."""

    def __init__(self, cam_cfg: dict | None, frame_shape=None):
        self.zones: list[Zone] = []
        if not cam_cfg:
            return
        sx = sy = 1.0
        size = cam_cfg.get("_size")
        if size and frame_shape is not None:
            sx = frame_shape[1] / size[0]
            sy = frame_shape[0] / size[1]
        for z in cam_cfg.get("zones", []):
            pts = [[p[0] * sx, p[1] * sy] for p in z["points"]]
            self.zones.append(Zone(z["name"], z.get("type", "count"), pts))

    def zones_for_point(self, x: float, y: float) -> list[Zone]:
        return [z for z in self.zones if z.contains(x, y)]

    def of_type(self, ztype: str) -> list[Zone]:
        return [z for z in self.zones if z.type == ztype]

    def draw(self, img):
        colors = {"machine": (0, 165, 255), "walkway": (0, 255, 0), "restricted": (0, 0, 255),
                  "ignore": (128, 128, 128), "count": (255, 255, 0)}
        for z in self.zones:
            c = colors.get(z.type, (255, 255, 255))
            cv2.polylines(img, [z.poly.astype(np.int32)], True, c, 2)
            x, y = z.poly[0]
            cv2.putText(img, f"{z.name} [{z.type}]", (int(x), int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
        return img


def foot_point(box) -> tuple[float, float]:
    """Bottom-centre of a person box = where they stand on the floor (best for zone tests)."""
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, float(y2)
