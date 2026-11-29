# Factory Vision: people vs machines, tracking, face recognition, analytics

A system for 16 stationary Dahua cameras on a GPU PC. It detects people and tells them apart from machines,
tracks each person, crops their face, recognises the worker (sized for 40 to 50 people), and stores everything
in a database with a dashboard on top. You can retrain it on your own machines and faces, and you draw
ROI zones to mark what is where.

```
 16 x Dahua RTSP ──► threaded readers (newest frame only, auto-reconnect)
                          │  batch of up to 16 frames
                          ▼
                 YOLOv8 (GPU, FP16)  ──► person boxes          machine boxes (your classes)
                          │                    │                       │
                          │      drop "person" boxes that coincide with a machine box,
                          │      drop boxes inside "ignore" zones
                          ▼
                 ByteTrack per camera  ──► stable track id per person
                          │
          ┌───────────────┼────────────────────────────┐
          ▼               ▼                            ▼
   ROI zones          face crop (upper body)       analytics DB
   enter/exit,        SCRFD detect ► ArcFace 512-d  tracks, zone_visits,
   dwell, alerts      ► match against enrolled       events, occupancy,
                      workers (cosine)               persons, embeddings
                                                         │
                                                         ▼
                                              Streamlit dashboard
```

## Models used (with links)

| Job | Model | Link |
|---|---|---|
| People and machine detection | YOLOv8m (COCO pretrained), then fine-tuned on your classes | https://docs.ultralytics.com/models/yolov8/ (weights download automatically) |
| Tracking | ByteTrack (via `supervision`) | https://github.com/roboflow/supervision · paper https://arxiv.org/abs/2110.06864 |
| Face detection | SCRFD-10G (InsightFace `buffalo_l`) | https://github.com/deepinsight/insightface/tree/master/detection/scrfd |
| Face recognition | ArcFace R100, WebFace600K (InsightFace `buffalo_l`) | https://github.com/deepinsight/insightface/tree/master/model_zoo |
| Labelling | CVAT / X-AnyLabeling / Label Studio | https://www.cvat.ai · https://github.com/CVHub520/X-AnyLabeling · https://labelstud.io |

> **Licences: read this before going live in your business.**
> * **Ultralytics YOLO is AGPL-3.0.** Commercial closed-source use needs an Ultralytics Enterprise licence
>   (https://www.ultralytics.com/license). An Apache-2.0 alternative is RT-DETR from the
>   original repo (https://github.com/lyuwenyu/RT-DETR), or YOLOX (https://github.com/Megvii-BaseDetection/YOLOX).
> * **InsightFace pretrained packs are for non-commercial research.** For commercial use, buy a licence
>   (https://www.insightface.ai) or swap in OpenCV Zoo's YuNet + SFace (Apache-2.0):
>   https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface. Only `fv/faces.py` changes.
> * **Worker consent.** Recording biometric face data of employees usually needs written notice and consent,
>   a retention policy, and restricted access to the database. Check your local law.

## Folder layout

```
factory_vision/
  run.py                      start the live system
  config/cameras.yaml         16 Dahua RTSP URLs
  config/settings.yaml        model, thresholds, DB URL, FPS
  config/zones.json           ROI polygons (written by the ROI editor)
  fv/streams.py               threaded RTSP readers
  fv/detector.py              batched YOLO + per-camera ByteTrack + person/machine confusion filter
  fv/zones.py                 ROI zone logic
  fv/faces.py                 SCRFD + ArcFace, gallery matching
  fv/db.py                    database schema (SQLite or PostgreSQL)
  fv/pipeline.py              main loop and analytics
  tools/check_env.py          check GPU, onnxruntime, OpenCV, tracker and database before running
  tools/test_cameras.py       check all 16 streams
  tools/roi_editor.py         draw zones per camera
  tools/enroll_faces.py       "train" faces (enrol workers)
  tools/collect_frames.py     grab frames from cameras for detector training
  tools/auto_label.py         pre-label people with a big model, so you only label machines
  tools/train_detector.py     fine-tune YOLO on person + your machine classes
  dashboard/app.py            analytics dashboard
  docker-compose.yml          optional PostgreSQL
  tests/                      unit tests (no GPU needed)
```

## 1. Install (Windows or Linux PC with an NVIDIA GPU)

Use **Python 3.11** (3.10 to 3.13 also resolve; the end-to-end test ran on 3.11).

```bash
cd factory_vision
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate

# 1. PyTorch with CUDA FIRST. Copy the exact command for your driver from
#    https://pytorch.org/get-started/locally/  (Package: pip, Compute Platform: CUDA).
#    On Windows the plain "pip install torch" from PyPI is CPU-only.

# 2. Everything else
pip install -r requirements.txt

# 3. insightface installs the CPU "onnxruntime", which hides "onnxruntime-gpu" (same module name).
#    Without this step face recognition silently runs on the CPU.
pip uninstall -y onnxruntime onnxruntime-gpu
pip install onnxruntime-gpu

# 4. Check: every line should say OK
python tools/check_env.py
```

`check_env.py` opens a real onnxruntime session on the GPU. If it says onnxruntime "could not load CUDA/cuDNN", the
onnxruntime message printed just above names the missing library and the CUDA/cuDNN versions it needs.

Notes:
* Never run `pip install -U ...` in this environment afterwards: it can swap the CUDA build of PyTorch for the
  CPU one, or bring the CPU onnxruntime back. Re-run `tools/check_env.py` after any change.
* `pip check` will report that insightface wants `onnxruntime`. That is expected: `onnxruntime-gpu` provides it.
* `supervision` is pinned below 0.31 because 0.31 removed the ByteTrack tracker this project uses.
* If `insightface` has to build from source on Windows, it needs the "Desktop development with C++" workload from the
  Visual Studio Build Tools (https://visualstudio.microsoft.com/visual-cpp-build-tools/).

## 2. Connect the 16 Dahua cameras

Edit `config/cameras.yaml`. The Dahua RTSP format is:

```
rtsp://USER:PASS@CAMERA_IP:554/cam/realmonitor?channel=1&subtype=0    # main stream
rtsp://USER:PASS@NVR_IP:554/cam/realmonitor?channel=5&subtype=0       # camera 5 through an NVR
```

* `subtype=0` is the main stream (best for faces). `subtype=1` is the sub stream (lighter, often too small for faces).
* Keep the password out of git: leave `${DAHUA_PASS}` in the file and set the env var
  (`set DAHUA_PASS=...` on Windows, `export DAHUA_PASS=...` on Linux). The pipeline warns if it is not set.
* If the password contains special characters, URL-encode them in the RTSP URL / env var:
  `@` → `%40`, `#` → `%23`, `:` → `%3A`, `/` → `%2F`, `?` → `%3F`, `%` → `%25`. For example `Fact@ry#1` becomes `Fact%40ry%231`.
* In the camera web UI, set **H.264** (not H.265+/Smart Codec), I-frame interval of about 2x the FPS, and 10 to 15 FPS.
  Turn **WDR** on for doorways with backlight.
* Face recognition needs at least **~40 px between the eyes**. Point a few cameras at entrances and corridors at
  head height. Wide overhead cameras will track people but rarely identify them.

```bash
python tools/test_cameras.py
```

## 3. Draw the ROI zones

```bash
python tools/roi_editor.py --camera cam01
```

Click points, press ENTER, and type a name. Keys 1 to 5 set the zone type:

| type | used for |
|---|---|
| `machine` | where a machine stands; logs time people spend at each machine |
| `walkway` | normal walking area |
| `restricted` | entering creates an alert with a snapshot |
| `ignore` | person detections inside are dropped (posters, mirrors, screens) |
| `count` | any area you want counts and dwell time for |

Zones are stored in `config/zones.json` and scaled automatically if the stream resolution changes.
The zone test uses the point where the person stands (bottom-centre of their box). A visit ends only after the person
has been outside the zone for `analytics.zone_exit_grace_seconds` (default 2 s), so someone standing on a zone edge
does not create dozens of tiny visits or repeated restricted-zone alerts.

## 4. Enrol faces (training the face model)

```
data/faces/enroll/Ali_Khan/*.jpg     5 to 20 photos per person
data/faces/enroll/Sara_Ahmed/*.jpg
```

```bash
python tools/enroll_faces.py
python tools/enroll_faces.py --list
python tools/enroll_faces.py --remove Ali_Khan     # delete a person and their face data
```

A running pipeline picks up new or removed people within a minute; no restart needed.

Use photos taken with a phone at different angles, with and without helmet or glasses, **plus a few crops from
your own CCTV**, because those match best. ArcFace does not need retraining: each photo becomes a 512-d vector.

**Improving over time:** faces the system cannot match are saved in `data/faces/unknown/`, and the dashboard shows
them. Move a crop into the right person's folder and run `enroll_faces.py` again. Tune `faces.match_threshold`:
raise it (for example 0.5) if you get wrong names, and lower it (0.38) if known people stay "unknown".

## 5. Train on your machines (detector)

The COCO model already detects people well. Training teaches it your machines and removes false "persons".

```bash
python tools/collect_frames.py --every 30 --minutes 120     # day + night shifts
python tools/auto_label.py                                  # people pre-labelled as class 0
#   edit data/detector/data.yaml: your machine class names
#   open data/detector/dataset in CVAT / X-AnyLabeling: fix people, draw machines
python tools/train_detector.py --model yolov8m.pt --epochs 100 --imgsz 960
#   set detector.weights in config/settings.yaml to the printed best.pt
```

Add the hard cases to the dataset and retrain: machines called "person", people half hidden behind machines,
and IR night frames. Class 0 must remain `person`.

`auto_label.py` is safe to run again after collecting more frames: images already in the dataset keep their
train/val split and your corrected labels, and only new images are pre-labelled. `--overwrite` re-labels everything
and throws away your manual edits.

## 6. Run

```bash
python run.py --show                 # with a 4x4 mosaic window (q to quit)
python run.py                        # headless, as a service
streamlit run dashboard/app.py --server.address 127.0.0.1    # dashboard at http://localhost:8501
```

### Database

SQLite (`data/factory_vision.db`) works out of the box. For production, use PostgreSQL:

```bash
export FV_DB_PASSWORD='a-long-random-password'     # Windows: set FV_DB_PASSWORD=...
docker compose up -d
# config/settings.yaml -> database.url: postgresql+psycopg2://fv:<password>@localhost:5432/factory_vision
#   (or set env FV_DATABASE_URL)
```

If the password contains `@ : / ? # %` or spaces, URL-encode it in `database.url` (not in `FV_DB_PASSWORD`):
`python -c "import urllib.parse; print(urllib.parse.quote('your-password', safe=''))"`.

| table | what's in it |
|---|---|
| `persons` | enrolled workers |
| `face_embeddings` | ArcFace vectors per worker photo |
| `tracks` | each person track per camera: first/last seen, identity, match score, face crop |
| `zone_visits` | zone enter/exit with dwell seconds |
| `events` | `restricted_zone`, `person_identified`, `unknown_face` |
| `occupancy` | people per camera/zone every 60 s |

Example query: minutes each worker spent in each machine zone today. Zone names belong to one camera, so group by
camera too (the ROI editor's default names already start with the camera id).

```sql
SELECT p.name, z.camera_id, z.zone_name, ROUND(CAST(SUM(z.dwell_seconds)/60.0 AS NUMERIC), 1) AS minutes
FROM zone_visits z JOIN tracks t ON t.id=z.track_db_id JOIN persons p ON p.id=t.person_id
WHERE z.zone_type='machine' AND z.entered_at >= '2026-11-29'      -- timestamps are local time
GROUP BY p.name, z.camera_id, z.zone_name ORDER BY p.name;
```

## Sizing for 16 cameras

These are rough estimates and not benchmarked. Measure on your own PC with `--show` running.

| GPU | Setting | Expected |
|---|---|---|
| RTX 3060 12 GB | yolov8s, imgsz 960, 10 FPS/cam | about 160 frames/s total is tight. Use 6 to 8 FPS per camera or imgsz 640 |
| RTX 4070 / 3080 | yolov8m, imgsz 960, 10 FPS/cam | comfortable |
| RTX 4090 / A4000+ | yolov8m/l, 15 FPS/cam | comfortable, with headroom for TensorRT |

Face detection runs on every 5th frame of each **unidentified** person (`faces.retry_every_n_frames`) until they are
identified, or until `faces.attempts_per_track` faces were seen without a match. Looks that find no face (someone
facing away) do not use up attempts, but each one doubles the wait before the next look, up to 16 times
`retry_every_n_frames`; the wait resets when a face is seen. Identified people cost nothing extra. With many
unidentified people in view, raise `retry_every_n_frames`.
`tools/check_env.py` must say onnxruntime runs on the GPU, otherwise this runs on the CPU. For more speed, export to
TensorRT (`train_detector.py --export engine`) and point `detector.weights` at the `.engine` file.
RTSP decoding of 16 main streams is CPU-heavy, so plan for 8 or more CPU cores.

## How "human vs machine" is decided

1. The detector has separate classes for `person` and each machine type, trained on your own footage. List those
   machine class names in `detector.machine_classes`. While it is empty, every non-person class counts as a machine,
   which with the stock COCO model includes chairs, cups and so on.
2. A `person` box that almost overlaps (IoU ≥ `detector.suppress_iou`, default 0.7) a more confident machine box is
   dropped. This covers robot arms and humanoid machine parts. Set it to 0 to turn this off.
3. `ignore` zones remove fixed false positives (posters, mannequins, reflections).
4. ByteTrack only starts a new track from a confident detection (`tracker.track_activation_threshold`), which keeps weak one-off detections out of the analytics.

## Running it as a service

`python run.py` stops cleanly on Ctrl+C and on SIGTERM (systemd `stop`, Docker, Windows service wrappers such as NSSM):
it finishes the current database transaction, then closes open tracks and zone visits. If the database is briefly
unavailable, the batch is skipped and the pipeline keeps running. After a crash or power cut, the next start closes
any zone visits left open, ending each one at the person's last sighting.

## Security and privacy

This system stores biometric data. By default:
* the dashboard should listen on this PC only (`--server.address 127.0.0.1`). Streamlit has no login; if other PCs need
  it, put it behind a reverse proxy with authentication or a VPN rather than `--server.address 0.0.0.0`;
* PostgreSQL from `docker-compose.yml` listens on 127.0.0.1 only and its password comes from `FV_DB_PASSWORD`;
* face images are stored in `data/faces/enroll/` (enrolment photos), `data/faces/seen/` (recognised),
  `data/faces/unknown/` (not recognised) and `data/snapshots/` (restricted-zone alerts), and face embeddings in the
  `face_embeddings` table. Restrict access to the `data/` folder and the database, and delete old crops on a schedule
  that matches your retention policy;
* to remove a worker completely: `python tools/enroll_faces.py --remove Name` (deletes their embeddings and recognised
  face crops, and turns their past sightings into "unknown"), then delete the `data/faces/enroll/Name/` folder.

## Tests

```bash
python -m pytest tests -q
```
