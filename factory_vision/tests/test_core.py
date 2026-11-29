"""Unit tests that run without a GPU, cameras or model downloads.   python -m pytest tests -q"""
import sys
import time
from pathlib import Path

import numpy as np
import supervision as sv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fv.db import Event, Track, ZoneVisit, make_session_factory  # noqa: E402
from fv.detector import suppress_machine_confusions  # noqa: E402
from fv.faces import Gallery  # noqa: E402
from fv.pipeline import Pipeline  # noqa: E402
from fv.zones import CameraZones, foot_point  # noqa: E402

ZCFG = {"_size": [200, 100], "zones": [
    {"name": "danger", "type": "restricted", "points": [[0, 0], [100, 0], [100, 100], [0, 100]]},
    {"name": "poster", "type": "ignore", "points": [[150, 0], [200, 0], [200, 100], [150, 100]]}]}


def test_zone_scaling_and_contains():
    cz = CameraZones(ZCFG, frame_shape=(200, 400, 3))  # live frame is 2x the drawing size
    assert cz.zones_for_point(150, 150)[0].name == "danger"
    assert not cz.zones_for_point(250, 150)
    assert foot_point((10, 10, 30, 50)) == (20.0, 50.0)


def test_gallery_match():
    a = np.eye(512, dtype=np.float32)[0]
    b = np.eye(512, dtype=np.float32)[1]
    g = Gallery(np.stack([a, a, b]), [1, 1, 2], {1: "Ali", 2: "Sara"})
    assert g.match(a, 0.45) == (1, 1.0)
    pid, _ = g.match((a + b) / np.sqrt(2) * 0.5, 0.45)
    assert pid is None


def test_machine_suppression():
    people = sv.Detections(xyxy=np.array([[0, 0, 10, 10], [50, 50, 60, 60]], float),
                           confidence=np.array([0.5, 0.9]), class_id=np.array([0, 0]))
    machines = sv.Detections(xyxy=np.array([[0, 0, 10, 11]], float),
                             confidence=np.array([0.8]), class_id=np.array([4]))
    kept = suppress_machine_confusions(people, machines)
    assert len(kept) == 1 and kept.xyxy[0][0] == 50


def _pipeline(tmp_path):
    p = Pipeline.__new__(Pipeline)
    p.s = {"faces": {"attempts_per_track": 0, "retry_every_n_frames": 5},
           "analytics": {"track_timeout_seconds": 10, "occupancy_every_seconds": 60}}
    p.Session = make_session_factory(f"sqlite:///{tmp_path}/t.db")
    p.zones, p.zone_cfg = {}, {"cam01": ZCFG}
    p.tracks = {"cam01": {}}
    p.faces = p.gallery = None
    p.last_occupancy = 0.0
    p._save_snapshot = lambda *a, **k: "snap.jpg"
    return p


def test_track_zone_events_and_expiry(tmp_path):
    p = _pipeline(tmp_path)
    frame = np.zeros((100, 200, 3), np.uint8)
    t0 = time.time()

    def dets(box, tid):
        return sv.Detections(xyxy=np.array([box], float), confidence=np.array([0.9]),
                             class_id=np.array([0]), tracker_id=np.array([tid]))

    with p.Session() as db:
        p._handle_camera(db, "cam01", t0, frame, dets([40, 20, 60, 90], 7))        # inside "danger"
        p._handle_camera(db, "cam01", t0 + 3, frame, dets([120, 20, 140, 90], 7))  # left it
        p._expire_tracks(db, t0 + 100)
        db.commit()
        assert db.query(Track).count() == 1
        zv = db.query(ZoneVisit).one()
        assert zv.zone_name == "danger" and abs(zv.dwell_seconds - 3) < 1e-6
        assert db.query(Event).filter_by(kind="restricted_zone").count() == 1
    assert p.tracks["cam01"] == {}
