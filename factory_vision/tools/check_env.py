"""Check that this PC is ready to run Factory Vision. Run it after installing and after any upgrade:

    python tools/check_env.py

Every line should say OK. FAIL lines say what to run to fix them.
"""
from __future__ import annotations

import os
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

results = []


def report(status: str, what: str, detail: str = "") -> None:
    results.append(status)
    print(f"{status:5s} {what}" + (f"  -- {detail}" if detail else ""))


def version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


# ---------------------------------------------------------------- python
v = sys.version_info
if (3, 10) <= v[:2] <= (3, 13):
    report("OK", f"Python {v.major}.{v.minor}.{v.micro}")
else:
    report("WARN", f"Python {v.major}.{v.minor}", "tested with 3.11; use 3.10 - 3.13")

# ---------------------------------------------------------------- settings
try:
    from fv.config import load_cameras, load_settings, load_zones
    s = load_settings()
    device = str(s["detector"]["device"])
    want_gpu = device.lower() != "cpu"
    report("OK", "config/settings.yaml", f"detector.device={device}, database={s['database']['url'].split(':')[0]}")
except Exception as e:  # noqa: BLE001
    report("FAIL", "config/settings.yaml", str(e))
    s, want_gpu = None, True

# ---------------------------------------------------------------- torch / YOLO
try:
    import torch
    if torch.cuda.is_available():
        report("OK", f"PyTorch {torch.__version__} with CUDA", torch.cuda.get_device_name(0))
    elif want_gpu:
        report("FAIL", f"PyTorch {torch.__version__} cannot see a GPU",
               "install the CUDA build of torch with the command from https://pytorch.org/get-started/locally/ "
               "(the default Windows wheel from PyPI is CPU-only), or set detector.device: cpu")
    else:
        report("OK", f"PyTorch {torch.__version__} (CPU, as configured)")
except ImportError:
    report("FAIL", "PyTorch is not installed", "see README step 1")

try:
    import ultralytics
    report("OK", f"ultralytics {ultralytics.__version__}")
except ImportError:
    report("FAIL", "ultralytics is not installed", "pip install -r requirements.txt")

# ---------------------------------------------------------------- tracker
try:
    import supervision as sv
    if hasattr(sv, "ByteTrack"):
        report("OK", f"supervision {sv.__version__} (ByteTrack available)")
    else:
        report("FAIL", f"supervision {sv.__version__} has no ByteTrack", 'pip install "supervision>=0.22,<0.31"')
except ImportError:
    report("FAIL", "supervision is not installed", "pip install -r requirements.txt")

# ---------------------------------------------------------------- faces
cpu_ort, gpu_ort = version("onnxruntime"), version("onnxruntime-gpu")
try:
    import onnxruntime as ort
    providers = ort.get_available_providers()
    if "CUDAExecutionProvider" in providers:
        report("OK", f"onnxruntime {ort.__version__} has the CUDA provider")
    elif want_gpu:
        fix = "pip uninstall -y onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu"
        why = "the CPU package 'onnxruntime' is hiding 'onnxruntime-gpu'" if cpu_ort and gpu_ort else \
              "'onnxruntime-gpu' is not installed"
        report("FAIL", "face recognition would run on the CPU", f"{why}. Fix: {fix}")
    else:
        report("OK", f"onnxruntime {ort.__version__} (CPU, as configured)")
    if cpu_ort and gpu_ort and "CUDAExecutionProvider" in providers:
        report("WARN", "both onnxruntime and onnxruntime-gpu are installed",
               "works now, but reinstalling packages can break it again; see README step 3")
except ImportError:
    report("FAIL", "onnxruntime is not installed", "pip install onnxruntime-gpu")

try:
    import insightface
    report("OK", f"insightface {insightface.__version__}")
except Exception as e:  # noqa: BLE001 - e.g. onnx / ml_dtypes mismatches surface here
    report("FAIL", "insightface does not import", f"{type(e).__name__}: {e}")

# ---------------------------------------------------------------- OpenCV
try:
    import cv2
    info = cv2.getBuildInformation()
    gui = next((line.split(":", 1)[1].strip() for line in info.splitlines() if line.strip().startswith("GUI:")), "?")
    if version("opencv-python-headless") or gui.upper() in ("NONE", "NO"):
        report("FAIL", f"OpenCV {cv2.__version__} has no GUI (headless build)",
               "the ROI editor and --show need it: pip uninstall -y opencv-python-headless opencv-python "
               "&& pip install opencv-python")
    else:
        report("OK", f"OpenCV {cv2.__version__} (GUI: {gui})")
    ffmpeg = [line for line in info.splitlines() if line.strip().startswith("FFMPEG:")]
    if ffmpeg and "YES" not in ffmpeg[0]:
        report("FAIL", "OpenCV was built without FFMPEG", "RTSP cameras cannot be opened")
except ImportError:
    report("FAIL", "OpenCV is not installed", "pip install opencv-python")

# ---------------------------------------------------------------- database / dashboard
if s is not None:
    url = os.environ.get("FV_DATABASE_URL") or s["database"]["url"]
    if url.startswith("postgresql") and not version("psycopg2-binary") and not version("psycopg2"):
        report("FAIL", "PostgreSQL configured but psycopg2 is missing", "pip install psycopg2-binary")
    try:
        from sqlalchemy import text

        from fv.config import db_url
        from fv.db import make_engine
        with make_engine(db_url(s)).connect() as c:
            c.execute(text("SELECT 1"))
        report("OK", "database reachable")
    except Exception as e:  # noqa: BLE001
        report("FAIL", "database not reachable", str(e).splitlines()[0])
for dist in ("streamlit", "pandas"):
    report("OK" if version(dist) else "FAIL", f"{dist} {version(dist) or 'is not installed'}")

# ---------------------------------------------------------------- cameras / zones
if s is not None:
    try:
        cams = load_cameras()
        raw = (Path(__file__).resolve().parent.parent / "config" / "cameras.yaml").read_text()
        if "${DAHUA_PASS}" in raw and not os.environ.get("DAHUA_PASS"):
            report("WARN", "DAHUA_PASS is not set", "cameras.yaml uses ${DAHUA_PASS}")
        zones = load_zones()
        no_zones = [c["id"] for c in cams if not zones.get(c["id"], {}).get("zones")]
        report("OK", f"{len(cams)} enabled cameras", f"no zones drawn yet: {', '.join(no_zones)}" if no_zones else "")
    except Exception as e:  # noqa: BLE001
        report("FAIL", "config/cameras.yaml / zones.json", str(e))

failed = results.count("FAIL")
print(f"\n{'All good.' if not failed else f'{failed} problem(s) to fix.'}")
sys.exit(1 if failed else 0)
