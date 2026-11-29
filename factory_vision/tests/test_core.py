"""Unit tests that run without a GPU, cameras or model downloads.   python -m pytest tests -q"""
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import supervision as sv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sqlalchemy import text  # noqa: E402

from fv.db import (Event, FaceEmbedding, Occupancy, Person, Track, ZoneVisit, close_stale_visits,  # noqa: E402
                   make_engine, make_session_factory)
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
           "analytics": {"track_timeout_seconds": 10, "occupancy_every_seconds": 60},
           "detector": {"suppress_iou": 0.7}}
    p.Session = make_session_factory(f"sqlite:///{tmp_path}/t.db")
    p.zones, p.zone_cfg = {}, {"cam01": ZCFG}
    p.tracks = {"cam01": {}}
    p.faces = p.gallery = None
    p.last_occupancy = 0.0
    p.latest_counts = {}
    p.cam_ts = {}
    p.gallery_sig, p.last_gallery_check = None, 0.0
    p.known_dir = p.unknown_dir = tmp_path
    p._save_snapshot = lambda *a, **k: "snap.jpg"
    return p


def dets(box, tid):
    return sv.Detections(xyxy=np.array([box], float), confidence=np.array([0.9]),
                         class_id=np.array([0]), tracker_id=np.array([tid]))


def test_track_zone_events_and_expiry(tmp_path):
    p = _pipeline(tmp_path)
    frame = np.zeros((100, 200, 3), np.uint8)
    t0 = time.time()

    with p.Session() as db:
        p._handle_camera(db, "cam01", t0, frame, dets([40, 20, 60, 90], 7))        # inside "danger"
        p._handle_camera(db, "cam01", t0 + 3, frame, dets([120, 20, 140, 90], 7))  # left it
        p._forget(p._expire_tracks(db, t0 + 100))
        db.commit()
        assert db.query(Track).count() == 1
        zv = db.query(ZoneVisit).one()
        assert zv.zone_name == "danger" and abs(zv.dwell_seconds - 3) < 1e-6
        assert db.query(Event).filter_by(kind="restricted_zone").count() == 1
    assert p.tracks["cam01"] == {}


class FakeFaces:
    """Stands in for InsightFace: returns the queued results one call at a time."""

    def __init__(self, results):
        self.results = list(results)

    def best_face(self, *_a, **_k):
        return self.results.pop(0) if self.results else None


def test_frames_without_a_face_do_not_use_up_attempts(tmp_path):
    p = _pipeline(tmp_path)
    p.s["faces"] = {"attempts_per_track": 2, "retry_every_n_frames": 1, "min_face_px": 10,
                    "min_det_score": 0.5, "match_threshold": 0.45, "save_unknown_crops": False}
    ali = np.eye(512, dtype=np.float32)[0]
    p.gallery = Gallery(ali[None], [1], {1: "Ali"})
    p.faces = FakeFaces([None] * 5 + [(ali, np.array([0, 0, 10, 10]), 0.9)])  # back turned for 5 looks
    frame = np.zeros((100, 200, 3), np.uint8)
    t0 = time.time()
    with p.Session() as db:
        db.add(Person(id=1, name="Ali"))
        for i in range(60):
            p._handle_camera(db, "cam01", t0 + i * 0.1, frame, dets([120, 20, 140, 90], 3))
        db.commit()
        assert db.query(Track).one().person_id == 1      # attempts_per_track=2 was not used up
        assert db.query(Event).filter_by(kind="person_identified").count() == 1
    assert p.tracks["cam01"][3].person_id == 1
    assert p.faces.results == []                        # 6 looks in 60 frames: no-face looks back off


def test_removed_person_is_not_written(tmp_path):
    """enroll_faces.py --remove while the pipeline runs: the stale gallery must not write the old id."""
    p = _pipeline(tmp_path)
    p.s["faces"] = {"attempts_per_track": 5, "retry_every_n_frames": 1, "min_face_px": 10,
                    "min_det_score": 0.5, "match_threshold": 0.45, "save_unknown_crops": False}
    ali = np.eye(512, dtype=np.float32)[0]
    p.gallery = Gallery(ali[None], [1], {1: "Ali"})          # loaded before Ali was removed
    p.faces = FakeFaces([(ali, np.array([0, 0, 10, 10]), 0.9)])
    p.last_gallery_check = time.time()
    with p.Session() as db:                                   # no persons row: Ali was removed
        p._handle_camera(db, "cam01", time.time(), np.zeros((100, 200, 3), np.uint8), dets([120, 20, 140, 90], 3))
        db.commit()
        assert db.query(Track).one().person_id is None
        assert db.query(Event).filter_by(kind="person_identified").count() == 0
    assert p.last_gallery_check == 0.0                        # forces a gallery reload


def test_occupancy_samples_every_live_camera(tmp_path):
    p = _pipeline(tmp_path)
    now = time.time()
    p.latest_counts = {"cam01": (now - 1, {"__all__": 2}),
                       "cam02": (now - 2, {"__all__": 0, "danger": 0}),
                       "cam03": (now - 300, {"__all__": 5})}            # offline camera: no stale sample
    with p.Session() as db:
        p._write_occupancy(db, now)
        db.commit()
        rows = {(o.camera_id, o.zone_name): o.people for o in db.query(Occupancy)}
    assert rows == {("cam01", "__all__"): 2, ("cam02", "__all__"): 0, ("cam02", "danger"): 0}


def test_gallery_reload_picks_up_new_enrolment(tmp_path):
    p = _pipeline(tmp_path)
    p._reload_gallery(force=True)
    assert len(p.gallery.person_ids) == 0
    with p.Session() as db:
        db.add(Person(id=5, name="Sara"))
        db.add(FaceEmbedding(person_id=5, vector=np.eye(512, dtype=np.float32)[1].tobytes(), source="x.jpg"))
        db.commit()
    p._reload_gallery()                      # checked at most once a minute
    assert len(p.gallery.person_ids) == 0
    p.last_gallery_check = 0.0
    p._reload_gallery()
    assert p.gallery.names[int(p.gallery.person_ids[0])] == "Sara"


def test_sqlite_uses_wal_so_dashboard_reads_do_not_block_the_pipeline(tmp_path):
    eng = make_engine(f"sqlite:///{tmp_path}/w.db")
    with eng.connect() as c:
        assert c.execute(text("PRAGMA journal_mode")).scalar() == "wal"


def test_jitter_on_a_zone_edge_is_one_visit_and_one_alert(tmp_path):
    p = _pipeline(tmp_path)
    frame = np.zeros((100, 200, 3), np.uint8)
    t0 = time.time()
    with p.Session() as db:
        for i in range(10):  # foot point flips across the edge of "danger" (x = 100) every frame
            box = [90, 20, 106, 90] if i % 2 == 0 else [95, 20, 111, 90]
            p._handle_camera(db, "cam01", t0 + i * 0.2, frame, dets(box, 4))
        p._expire_tracks(db, float("inf"))
        db.commit()
        assert db.query(ZoneVisit).count() == 1
        assert db.query(Event).filter_by(kind="restricted_zone").count() == 1


def test_slow_processing_does_not_expire_people_still_in_view(tmp_path):
    p = _pipeline(tmp_path)
    frame = np.zeros((100, 200, 3), np.uint8)
    t0 = time.time()
    with p.Session() as db:
        p._handle_camera(db, "cam01", t0, frame, dets([120, 20, 140, 90], 9))
        p.cam_ts["cam01"] = t0
        # 30 s later the camera is still delivering frames (grabbed just now) but none was processed yet
        p._expire_tracks(db, t0 + 30, {"cam01": t0 + 29.9})
        assert 9 in p.tracks["cam01"]
        # the camera died 30 s ago: the person is expired by the clock
        p._forget(p._expire_tracks(db, t0 + 30, {"cam01": t0}))
        assert 9 not in p.tracks["cam01"]
        db.commit()


def test_visits_left_open_by_a_crash_are_closed_at_the_last_sighting(tmp_path):
    S = make_session_factory(f"sqlite:///{tmp_path}/c.db")
    t0 = datetime(2026, 11, 29, 8, 0, 0)
    with S() as db:
        for cam in ("cam01", "cam09"):  # cam09 belongs to another PC writing to the same database
            tr = Track(camera_id=cam, track_id=1, first_seen=t0, last_seen=t0.replace(minute=5))
            db.add(tr)
            db.flush()
            db.add(ZoneVisit(track_db_id=tr.id, camera_id=cam, zone_name="press", zone_type="machine", entered_at=t0))
        db.commit()
        assert close_stale_visits(db, ["cam01"]) == 1
        db.commit()
        got = {v.camera_id: (v.exited_at, v.dwell_seconds) for v in db.query(ZoneVisit)}
    assert got == {"cam01": (t0.replace(minute=5), 300.0), "cam09": (None, None)}
