"""Enrol workers' faces into the database (this is the "training" for face recognition).

Folder layout - one folder per person, 5-20 photos each (different angles, with/without helmet,
glasses, and ideally some crops from YOUR CCTV cameras):

    data/faces/enroll/
        Ali_Khan/            img1.jpg img2.jpg ...
        Sara_Ahmed/          ...

    python tools/enroll_faces.py                     # enrol / update everyone in data/faces/enroll
    python tools/enroll_faces.py --person Ali_Khan   # only one person
    python tools/enroll_faces.py --rebuild           # wipe embeddings and re-enrol from the photos
                                                     # (with --person: only that person)
    python tools/enroll_faces.py --remove Ali_Khan   # delete a person and all their face data
    python tools/enroll_faces.py --list

Unknown faces seen by the pipeline land in data/faces/unknown/. To teach the system a new person
(or improve an existing one), MOVE those crops into the right person folder and run this again.
ArcFace needs no re-training: adding embeddings is enough. A running pipeline picks up the
changes within a minute.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
from sqlalchemy import delete, select

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fv.config import DATA_DIR, db_url, load_settings  # noqa: E402
from fv.db import FaceEmbedding, Person, make_session_factory  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DATA_DIR / "faces" / "enroll"))
    ap.add_argument("--person", help="only this folder name")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--remove", metavar="NAME",
                    help="delete this person, their face embeddings and recognised face crops (past sightings become unknown)")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    s = load_settings()
    Session = make_session_factory(db_url(s))

    if args.remove:
        from sqlalchemy import update
        from fv.db import Event, Track
        with Session() as db:
            person = db.scalar(select(Person).where(Person.name == args.remove))
            if person is None:
                sys.exit(f"no person named {args.remove}")
            # delete the face crops saved when this person was recognised
            for (crop,) in db.execute(select(Track.face_crop).where(Track.person_id == person.id,
                                                                     Track.face_crop.is_not(None))):
                Path(crop).unlink(missing_ok=True)
            db.execute(update(Track).where(Track.person_id == person.id).values(person_id=None, face_crop=None))
            # identification events name the person in their text: delete them; other events just lose the link
            db.execute(delete(Event).where(Event.person_id == person.id, Event.kind == "person_identified"))
            db.execute(update(Event).where(Event.person_id == person.id).values(person_id=None))
            db.execute(delete(FaceEmbedding).where(FaceEmbedding.person_id == person.id))
            db.delete(person)
            db.commit()
        print(f"removed {args.remove}. Also delete data/faces/enroll/{args.remove}/ or it will be re-enrolled.")
        return

    if args.list:
        with Session() as db:
            for p in db.scalars(select(Person).order_by(Person.name)):
                print(f"{p.id:4d}  {p.name:30s}  {len(p.embeddings)} embeddings")
        return

    from fv.faces import FaceEngine
    eng = FaceEngine(s["faces"]["model_pack"], s["faces"]["det_size"], -1 if args.cpu else 0)

    root = Path(args.dir)
    folders = sorted(d for d in root.iterdir() if d.is_dir() and (not args.person or d.name == args.person))
    if not folders:
        sys.exit(f"no person folders in {root}")

    with Session() as db:
        if args.rebuild:
            if args.person:
                p = db.scalar(select(Person).where(Person.name == args.person))
                if p is not None:
                    db.execute(delete(FaceEmbedding).where(FaceEmbedding.person_id == p.id))
            else:
                db.execute(delete(FaceEmbedding))
        known = {e.source for e in db.scalars(select(FaceEmbedding))}
        for d in folders:
            person = db.scalar(select(Person).where(Person.name == d.name))
            if person is None:
                person = Person(name=d.name)
                db.add(person)
                db.flush()
            added = skipped = 0
            for img_path in sorted(d.iterdir()):
                if img_path.suffix.lower() not in IMG_EXT or str(img_path) in known:
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                # Small CCTV crops: upscale so the detector can find the face.
                if min(img.shape[:2]) < 160:
                    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                res = eng.best_face(img, min_face_px=20, min_det_score=0.5)
                if res is None:
                    # Tight face crops (e.g. moved here from data/faces/unknown) give the detector no
                    # context: add a border around the image and try again.
                    h, w = img.shape[:2]
                    padded = cv2.copyMakeBorder(img, h // 2, h // 2, w // 2, w // 2, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                    res = eng.best_face(padded, min_face_px=20, min_det_score=0.5)
                if res is None:
                    skipped += 1
                    print(f"   no face: {img_path}")
                    continue
                db.add(FaceEmbedding(person_id=person.id, vector=res[0].tobytes(), source=str(img_path)))
                added += 1
            print(f"{d.name}: +{added} embeddings ({skipped} images without a usable face)")
        db.commit()
    print("Done. A running pipeline loads the updated gallery within a minute.")


if __name__ == "__main__":
    main()
