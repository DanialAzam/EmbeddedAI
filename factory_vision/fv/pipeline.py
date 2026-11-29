"""Main loop: 16 cameras -> batched YOLO -> per-camera ByteTrack -> zones -> faces -> database."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import DATA_DIR, db_url, load_cameras, load_settings, load_zones
from .db import Event, Occupancy, Track, ZoneVisit, load_gallery, make_session_factory
from .zones import CameraZones, foot_point


@dataclass
class TrackState:
    db_id: int
    last_seen: float
    frames: int = 0
    face_attempts: int = 0
    frames_since_try: int = 10**6
    person_id: int | None = None
    best_unknown_score: float = -1.0
    zone_visits: dict = field(default_factory=dict)  # zone name -> (ZoneVisit db id, entered ts)


class Pipeline:
    def __init__(self, settings_path=None):
        self.s = load_settings(settings_path)
        self.cameras = load_cameras()
        self.Session = make_session_factory(db_url(self.s))
        self.zone_cfg = load_zones()
        self.zones: dict[str, CameraZones] = {}
        self.tracks: dict[str, dict[int, TrackState]] = {c["id"]: {} for c in self.cameras}
        self.last_occupancy = 0.0
        self.unknown_dir = DATA_DIR / "faces" / "unknown"
        self.known_dir = DATA_DIR / "faces" / "seen"
        self.unknown_dir.mkdir(parents=True, exist_ok=True)
        self.known_dir.mkdir(parents=True, exist_ok=True)

        from .detector import MultiCamDetector
        self.detector = MultiCamDetector(self.s["detector"], self.s["tracker"])

        self.faces = None
        self.gallery = None
        if self.s["faces"]["enabled"]:
            from .faces import FaceEngine, Gallery
            dev = self.s["detector"]["device"]
            gpu = int(dev) if str(dev).isdigit() else -1
            self.faces = FaceEngine(self.s["faces"]["model_pack"], self.s["faces"]["det_size"], gpu)
            with self.Session() as db:
                self.gallery = Gallery(*load_gallery(db))
            print(f"Face gallery: {len(set(self.gallery.person_ids.tolist()))} people, "
                  f"{len(self.gallery.person_ids)} embeddings")

    # ------------------------------------------------------------------ helpers
    def _zones(self, cam_id: str, frame) -> CameraZones:
        if cam_id not in self.zones:
            self.zones[cam_id] = CameraZones(self.zone_cfg.get(cam_id), frame.shape)
        return self.zones[cam_id]

    def _filter_people(self, cz: CameraZones, people, machines):
        from .detector import suppress_machine_confusions
        people = suppress_machine_confusions(people, machines)
        ignore = cz.of_type("ignore")
        if ignore and len(people):
            keep = np.array([not any(z.contains(*foot_point(b)) for z in ignore) for b in people.xyxy], bool)
            people = people[keep]
        return people

    # ------------------------------------------------------------------ per frame
    def _handle_camera(self, db, cam_id: str, ts: float, frame, people):
        now = datetime.fromtimestamp(ts)
        cz = self._zones(cam_id, frame)
        states = self.tracks[cam_id]
        fcfg = self.s["faces"]

        for box, tid in zip(people.xyxy, people.tracker_id):
            if tid is None:
                continue
            tid = int(tid)
            st = states.get(tid)
            if st is None:
                tr = Track(camera_id=cam_id, track_id=tid, first_seen=now, last_seen=now, frames=0)
                db.add(tr)
                db.flush()
                st = states[tid] = TrackState(db_id=tr.id, last_seen=ts)
            st.last_seen = ts
            st.frames += 1
            st.frames_since_try += 1

            # ---- zones: enter / exit / restricted alerts
            fx, fy = foot_point(box)
            inside = {z.name: z for z in cz.zones if z.type != "ignore" and z.contains(fx, fy)}
            for name, z in inside.items():
                if name not in st.zone_visits:
                    zv = ZoneVisit(track_db_id=st.db_id, camera_id=cam_id, zone_name=name,
                                   zone_type=z.type, entered_at=now)
                    db.add(zv)
                    db.flush()
                    st.zone_visits[name] = (zv.id, ts)
                    if z.type == "restricted":
                        img = self._save_snapshot(frame, box, cam_id, tid, "restricted")
                        db.add(Event(ts=now, camera_id=cam_id, kind="restricted_zone", track_db_id=st.db_id,
                                     person_id=st.person_id, zone_name=name, image_path=img,
                                     details=f"track {tid} entered restricted zone {name}"))
            for name in [n for n in st.zone_visits if n not in inside]:
                self._close_visit(db, st, name, ts)

            # ---- faces: try a few times per track until identified
            if (self.faces is not None and st.person_id is None
                    and st.face_attempts < fcfg["attempts_per_track"]
                    and st.frames_since_try >= fcfg["retry_every_n_frames"]):
                st.frames_since_try = 0
                st.face_attempts += 1
                self._try_face(db, cam_id, now, frame, box, tid, st)

        db.query(Track).filter(Track.id.in_([st.db_id for st in states.values() if st.last_seen == ts])) \
            .update({Track.last_seen: now}, synchronize_session=False)

    def _try_face(self, db, cam_id, now, frame, box, tid, st: TrackState):
        from .faces import crop_upper_body
        fcfg = self.s["faces"]
        crop = crop_upper_body(frame, box)
        if crop.size == 0:
            return
        res = self.faces.best_face(crop, fcfg["min_face_px"], fcfg["min_det_score"])
        if res is None:
            return
        emb, fb, _ = res
        face_img = crop[max(fb[1], 0):fb[3], max(fb[0], 0):fb[2]]
        pid, score = self.gallery.match(emb, fcfg["match_threshold"])
        tr = db.get(Track, st.db_id)
        if pid is not None:
            st.person_id = pid
            path = self.known_dir / f"{cam_id}_{tr.id}.jpg"
            cv2.imwrite(str(path), face_img)
            tr.person_id, tr.match_score, tr.face_crop = pid, score, str(path)
            db.add(Event(ts=now, camera_id=cam_id, kind="person_identified", track_db_id=tr.id, person_id=pid,
                         details=f"{self.gallery.names.get(pid, pid)} score={score:.2f}", image_path=str(path)))
            # back-fill person on events of this track (e.g. restricted entry before face was seen)
            db.query(Event).filter(Event.track_db_id == tr.id, Event.person_id.is_(None)) \
                .update({Event.person_id: pid}, synchronize_session=False)
        elif fcfg.get("save_unknown_crops") and score > st.best_unknown_score:
            # keep only the best unknown crop per track: these are what you review and enrol
            st.best_unknown_score = score
            path = self.unknown_dir / f"{cam_id}_track{tr.id}.jpg"
            cv2.imwrite(str(path), face_img)
            tr.face_crop, tr.match_score = str(path), score

    def _close_visit(self, db, st: TrackState, name: str, ts: float):
        zv_id, entered = st.zone_visits.pop(name)
        zv = db.get(ZoneVisit, zv_id)
        zv.exited_at = datetime.fromtimestamp(ts)
        zv.dwell_seconds = ts - entered

    def _expire_tracks(self, db, now_ts: float):
        timeout = self.s["analytics"]["track_timeout_seconds"]
        for cam_id, states in self.tracks.items():
            for tid in [t for t, st in states.items() if now_ts - st.last_seen > timeout]:
                st = states.pop(tid)
                for name in list(st.zone_visits):
                    self._close_visit(db, st, name, st.last_seen)
                tr = db.get(Track, st.db_id)
                tr.frames = st.frames
                if st.person_id is None and st.face_attempts > 0:
                    db.add(Event(ts=datetime.fromtimestamp(st.last_seen), camera_id=cam_id, kind="unknown_face",
                                 track_db_id=tr.id, image_path=tr.face_crop,
                                 details=f"track {tid} left without a face match (best {st.best_unknown_score:.2f})"))

    def _write_occupancy(self, db, now_ts: float, counts: dict):
        if now_ts - self.last_occupancy < self.s["analytics"]["occupancy_every_seconds"]:
            return
        self.last_occupancy = now_ts
        now = datetime.fromtimestamp(now_ts)
        for cam_id, per_zone in counts.items():
            for zone, n in per_zone.items():
                db.add(Occupancy(ts=now, camera_id=cam_id, zone_name=zone, people=n))

    def _save_snapshot(self, frame, box, cam_id, tid, tag) -> str:
        d = DATA_DIR / "snapshots"
        d.mkdir(parents=True, exist_ok=True)
        img = frame.copy()
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        p = d / f"{tag}_{cam_id}_{tid}_{int(time.time())}.jpg"
        cv2.imwrite(str(p), img)
        return str(p)

    # ------------------------------------------------------------------ run
    def run(self):
        from .streams import StreamManager
        st = self.s["stream"]
        streams = StreamManager(self.cameras, st["target_fps"], st["reconnect_seconds"]).start()
        batch = self.s["detector"].get("batch_cameras", 16)
        show = self.s["display"]["show"]
        print(f"Running on {len(self.cameras)} cameras. Ctrl+C to stop.")
        try:
            while True:
                items = streams.new_frames()
                if not items:
                    time.sleep(0.005)
                    continue
                counts = {}
                vis = {}
                for i in range(0, len(items), batch):
                    chunk = items[i:i + batch]
                    dets = self.detector.detect([f for _, _, f in chunk])
                    with self.Session() as db:
                        for (cam_id, ts, frame), (people, machines) in zip(chunk, dets):
                            cz = self._zones(cam_id, frame)
                            people = self._filter_people(cz, people, machines)
                            people = self.detector.track(cam_id, people)
                            self._handle_camera(db, cam_id, ts, frame, people)
                            per_zone = {"__all__": len(people)}
                            for z in cz.zones:
                                if z.type != "ignore":
                                    per_zone[z.name] = sum(z.contains(*foot_point(b)) for b in people.xyxy)
                            counts[cam_id] = per_zone
                            if show:
                                vis[cam_id] = self._draw(cam_id, frame, cz, people, machines)
                        db.commit()
                with self.Session() as db:
                    now_ts = time.time()
                    self._expire_tracks(db, now_ts)
                    self._write_occupancy(db, now_ts, counts)
                    db.commit()
                if show and vis:
                    self._show(vis)
        except KeyboardInterrupt:
            pass
        finally:
            streams.stop()
            with self.Session() as db:
                self._expire_tracks(db, float("inf"))
                db.commit()
            cv2.destroyAllWindows()

    # ------------------------------------------------------------------ display
    def _draw(self, cam_id, frame, cz, people, machines):
        img = cz.draw(frame.copy())
        names = self.gallery.names if self.gallery else {}
        for b, cid in zip(machines.xyxy, machines.class_id):
            x1, y1, x2, y2 = b.astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 128, 0), 2)
            cv2.putText(img, str(self.detector.class_names[int(cid)]), (x1, y1 - 4), 0, 0.5, (255, 128, 0), 1)
        states = self.tracks.get(cam_id, {})
        for b, tid in zip(people.xyxy, people.tracker_id):
            x1, y1, x2, y2 = b.astype(int)
            st = states.get(int(tid)) if tid is not None else None
            label = f"#{tid}" + (f" {names.get(st.person_id, '')}" if st and st.person_id else "")
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, label, (x1, y1 - 4), 0, 0.6, (0, 255, 0), 2)
        return img

    def _show(self, vis: dict):
        if not hasattr(self, "_tiles"):
            self._tiles = {}
        self._tiles.update({k: cv2.resize(v, (480, 270)) for k, v in vis.items()})
        tiles = [self._tiles.get(c["id"], np.zeros((270, 480, 3), np.uint8)) for c in self.cameras]
        cols = 4
        while len(tiles) % cols:
            tiles.append(np.zeros((270, 480, 3), np.uint8))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        cv2.imshow("Factory Vision", np.vstack(rows))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise KeyboardInterrupt


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Run factory human detection / tracking / face recognition")
    ap.add_argument("--settings", default=None)
    ap.add_argument("--show", action="store_true", help="show a 4x4 mosaic window")
    args = ap.parse_args()
    p = Pipeline(args.settings)
    if args.show:
        p.s["display"]["show"] = True
    p.run()


if __name__ == "__main__":
    main()
