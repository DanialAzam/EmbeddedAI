"""Main loop: 16 cameras -> batched YOLO -> per-camera ByteTrack -> zones -> faces -> database."""
from __future__ import annotations

import re
import signal
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy.exc import SQLAlchemyError

from .config import DATA_DIR, db_url, load_cameras, load_settings, load_zones
from .db import (Event, Occupancy, Person, Track, ZoneVisit, close_stale_visits, gallery_signature, load_gallery,
                 make_session_factory)
from .zones import CameraZones, foot_point


@dataclass
class TrackState:
    db_id: int
    last_seen: float
    frames: int = 0
    face_attempts: int = 0          # faces actually seen (and embedded) without a match
    no_face_tries: int = 0          # consecutive looks that found no usable face (backs off)
    frames_since_try: int = 10**6
    person_id: int | None = None
    best_unknown_score: float = -1.0
    zone_visits: dict = field(default_factory=dict)  # zone name -> (ZoneVisit db id, entered ts)
    outside_since: dict = field(default_factory=dict)  # zone name -> ts of the first frame outside it

    def copy(self) -> "TrackState":
        return replace(self, zone_visits=dict(self.zone_visits), outside_since=dict(self.outside_since))


class Pipeline:
    def __init__(self, settings_path=None):
        self.s = load_settings(settings_path)
        self.cameras = load_cameras()
        self.Session = make_session_factory(db_url(self.s))
        with self.Session() as db:  # visits left open by a crash or power cut end at the last sighting
            n = close_stale_visits(db, [c["id"] for c in load_cameras(only_enabled=False)])
            db.commit()
        if n:
            print(f"Closed {n} zone visits left open by the previous run")
        self.zone_cfg = load_zones()
        self.zones: dict[str, tuple[tuple, CameraZones]] = {}
        self.tracks: dict[str, dict[int, TrackState]] = {c["id"]: {} for c in self.cameras}
        self.last_occupancy = 0.0
        self.latest_counts: dict[str, tuple[float, dict]] = {}   # cam -> (ts, {zone: people})
        self.cam_ts: dict[str, float] = {}                       # cam -> ts of its newest PROCESSED frame
        self.gallery_sig = None
        self.last_gallery_check = 0.0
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
            dev = re.fullmatch(r"(?:cuda:)?(\d+)", str(self.s["detector"]["device"]).strip().lower())
            gpu = int(dev.group(1)) if dev else -1   # 0 or "cuda:0" -> GPU 0, "cpu" -> CPU
            self.faces = FaceEngine(self.s["faces"]["model_pack"], self.s["faces"]["det_size"], gpu)
            self._reload_gallery(force=True)

    # ------------------------------------------------------------------ helpers
    def _zones(self, cam_id: str, frame) -> CameraZones:
        # Rebuilt when the stream resolution changes (e.g. switched main <-> sub stream).
        cached = self.zones.get(cam_id)
        if cached is None or cached[0] != frame.shape[:2]:
            self.zones[cam_id] = (frame.shape[:2], CameraZones(self.zone_cfg.get(cam_id), frame.shape))
        return self.zones[cam_id][1]

    def _reload_gallery(self, force: bool = False):
        """Pick up newly enrolled / removed people without restarting (checked every 60 s)."""
        from .faces import Gallery
        now = time.time()
        if not force and now - self.last_gallery_check < 60:
            return
        self.last_gallery_check = now
        with self.Session() as db:
            sig = gallery_signature(db)
            if sig == self.gallery_sig:
                return
            self.gallery = Gallery(*load_gallery(db))
            self.gallery_sig = sig
        # people removed since the last load must not be written into tracks / events any more
        for states in self.tracks.values():
            for st in states.values():
                if st.person_id is not None and st.person_id not in self.gallery.names:
                    st.person_id = None
        print(f"Face gallery: {len(set(self.gallery.person_ids.tolist()))} people, "
              f"{len(self.gallery.person_ids)} embeddings")

    def _filter_people(self, cz: CameraZones, people, machines):
        from .detector import suppress_machine_confusions
        iou = self.s["detector"].get("suppress_iou", 0.7)
        if iou:
            people = suppress_machine_confusions(people, machines, iou)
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
                        pid = st.person_id if st.person_id is not None and db.get(Person, st.person_id) else None
                        db.add(Event(ts=now, camera_id=cam_id, kind="restricted_zone", track_db_id=st.db_id,
                                     person_id=pid, zone_name=name, image_path=img,
                                     details=f"track {st.db_id} entered restricted zone {name}"))
            # A visit ends only after the person has been outside for zone_exit_grace_seconds, so box
            # jitter on a zone edge does not split one visit into many (or fire repeated alerts).
            grace = self.s["analytics"].get("zone_exit_grace_seconds", 2.0)
            for name in list(st.zone_visits):
                if name in inside:
                    st.outside_since.pop(name, None)
                    continue
                first_out = st.outside_since.setdefault(name, ts)
                if ts - first_out >= grace:
                    self._close_visit(db, st, name, first_out)

            # ---- faces: keep looking until identified. Looks that find no usable face (back turned,
            # too far away) do not use up attempts, but back off (x2 each time, up to x16) so people
            # whose face is never visible do not keep the face models busy.
            interval = fcfg["retry_every_n_frames"] * 2 ** min(st.no_face_tries, 4)
            if (self.faces is not None and st.person_id is None
                    and st.face_attempts < fcfg["attempts_per_track"]
                    and st.frames_since_try >= interval):
                st.frames_since_try = 0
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
            st.no_face_tries += 1
            return
        st.no_face_tries = 0
        emb, fb, _ = res
        st.face_attempts += 1
        # Save the face with a margin: a tight crop gives the detector no context, so it could not be
        # re-enrolled from data/faces/unknown later.
        m = int(0.5 * max(fb[2] - fb[0], fb[3] - fb[1]))
        face_img = crop[max(fb[1] - m, 0):fb[3] + m, max(fb[0] - m, 0):fb[2] + m]
        pid, score = self.gallery.match(emb, fcfg["match_threshold"])
        if pid is not None and db.get(Person, pid) is None:  # removed since the gallery was loaded
            self.last_gallery_check = 0.0                    # reload the gallery on this loop iteration
            return
        tr = db.get(Track, st.db_id)
        if pid is not None:
            st.person_id = pid
            if tr.face_crop and Path(tr.face_crop).parent == self.unknown_dir:
                Path(tr.face_crop).unlink(missing_ok=True)   # an earlier unknown crop of this same person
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
        st.outside_since.pop(name, None)
        zv = db.get(ZoneVisit, zv_id)
        if zv is None:  # its insert was rolled back by a database error
            return
        zv.exited_at = datetime.fromtimestamp(ts)
        zv.dwell_seconds = max(0.0, ts - entered)

    def _expire_tracks(self, db, now_ts: float, newest_grab: dict | None = None) -> list[tuple[str, int]]:
        """Close tracks not seen for track_timeout_seconds. Works on copies of their state and returns
        their (camera, track id): drop them with _forget() only once the transaction has committed, so a
        failed commit is simply retried on the next loop."""
        timeout = self.s["analytics"]["track_timeout_seconds"]
        done = []
        for cam_id, states in self.tracks.items():
            seen = self.cam_ts.get(cam_id, now_ts)                # newest frame of this camera we processed
            grabbed = (newest_grab or {}).get(cam_id) or seen     # newest frame its reader decoded
            # Camera alive: measure absence in processed frames, so a slow GPU batch or a database stall
            # never expires people who are still in view. Camera dead: fall back to the clock.
            ref = seen if now_ts - grabbed <= timeout else now_ts
            for tid in [t for t, st in states.items() if ref - st.last_seen > timeout]:
                st = states[tid].copy()
                done.append((cam_id, tid))
                for name in list(st.zone_visits):
                    self._close_visit(db, st, name, st.outside_since.get(name, st.last_seen))
                tr = db.get(Track, st.db_id)
                if tr is None:  # its insert was rolled back by a database error
                    continue
                tr.frames = st.frames
                if st.person_id is None and st.face_attempts > 0:
                    db.add(Event(ts=datetime.fromtimestamp(st.last_seen), camera_id=cam_id, kind="unknown_face",
                                 track_db_id=tr.id, image_path=tr.face_crop,
                                 details=f"track {tr.id} left without a face match (best {st.best_unknown_score:.2f})"))
        return done

    def _forget(self, done: list[tuple[str, int]]):
        for cam_id, tid in done:
            self.tracks[cam_id].pop(tid, None)

    def _write_occupancy(self, db, now_ts: float):
        if now_ts - self.last_occupancy < self.s["analytics"]["occupancy_every_seconds"]:
            return
        self.last_occupancy = now_ts
        now = datetime.fromtimestamp(now_ts)
        for cam_id, (ts, per_zone) in self.latest_counts.items():
            if now_ts - ts > 10:      # camera offline: no sample rather than a stale one
                continue
            for zone, n in per_zone.items():
                db.add(Occupancy(ts=now, camera_id=cam_id, zone_name=zone, people=int(n)))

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
        # Ctrl+C and service stop (SIGTERM) only set a flag: the loop then exits BETWEEN database
        # transactions, and open zone visits / tracks are closed properly below.
        stop = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, lambda *_: stop.append(1))
            except (ValueError, OSError):  # not in the main thread
                pass
        last_maint = 0.0
        try:
            while not stop:
                items = streams.new_frames()
                # Without frames, still run the maintenance below twice a second: if every camera drops
                # at once (NVR reboot, switch or network outage), tracks and visits must still expire.
                if not items and time.time() - last_maint < 0.5:
                    time.sleep(0.005)
                    continue
                vis = {}
                for i in range(0, len(items), batch):
                    chunk = items[i:i + batch]
                    dets = self.detector.detect([f for _, _, f in chunk])
                    # state as of the last commit: restored if this batch's transaction fails
                    saved = {c: {t: st.copy() for t, st in self.tracks[c].items()} for c in {c for c, _, _ in chunk}}
                    try:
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
                                self.latest_counts[cam_id] = (ts, per_zone)
                                self.cam_ts[cam_id] = ts
                                if show:
                                    vis[cam_id] = self._draw(cam_id, frame, cz, people, machines)
                            db.commit()
                    except SQLAlchemyError as e:
                        # Keep running through a database hiccup. This batch's rows were rolled back, so
                        # go back to the tracks / open visits of the last successful commit.
                        print(f"Database error, batch skipped: {e}")
                        self.tracks.update(saved)
                        time.sleep(1)
                last_maint = time.time()
                old_occupancy = self.last_occupancy
                try:
                    with self.Session() as db:
                        now_ts = time.time()
                        done = self._expire_tracks(db, now_ts, {c: s.read()[1] for c, s in streams.streams.items()})
                        self._write_occupancy(db, now_ts)
                        db.commit()
                    self._forget(done)
                    if self.faces is not None:
                        self._reload_gallery()
                except SQLAlchemyError as e:
                    self.last_occupancy = old_occupancy
                    print(f"Database error: {e}")
                if show and vis:
                    self._show(vis)
        except KeyboardInterrupt:  # 'q' in the --show window
            pass
        finally:
            print("Stopping: closing open tracks and zone visits...")
            streams.stop()
            with self.Session() as db:
                done = self._expire_tracks(db, float("inf"))
                db.commit()
            self._forget(done)
            if show:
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
