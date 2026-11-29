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
def cuda_session_providers(ort) -> list[str]:
    """Open a real session on a one-node model and return the providers it ended up with.
    get_available_providers() lists CUDA whenever onnxruntime-gpu is installed, even when the CUDA or
    cuDNN libraries cannot be loaded; every session then silently falls back to the CPU."""
    from onnx import TensorProto, helper
    io = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1]) for n in ("x", "y")]
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "check", io[:1], io[1:])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8  # readable by every onnxruntime release that insightface supports
    sess = ort.InferenceSession(model.SerializeToString(),
                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    return sess.get_providers()


cpu_ort, gpu_ort = version("onnxruntime"), version("onnxruntime-gpu")
try:
    import onnxruntime as ort
    providers = ort.get_available_providers()
    fix = "pip uninstall -y onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu"
    if not want_gpu:
        report("OK", f"onnxruntime {ort.__version__} (CPU, as configured)")
    elif "CUDAExecutionProvider" not in providers:
        why = "the CPU package 'onnxruntime' is hiding 'onnxruntime-gpu'" if cpu_ort and gpu_ort else \
              "'onnxruntime-gpu' is not installed"
        report("FAIL", "face recognition would run on the CPU", f"{why}. Fix: {fix}")
    else:
        if hasattr(ort, "preload_dlls"):  # same start-up as fv/faces.py (torch is already imported above)
            try:
                ort.preload_dlls()
            except Exception:  # noqa: BLE001 - only a best-effort helper
                pass
        try:
            used = cuda_session_providers(ort)
            if "CUDAExecutionProvider" in used:
                report("OK", f"onnxruntime {ort.__version__} runs on the GPU", "tested with a real session")
            else:
                report("FAIL", "face recognition would run on the CPU",
                       "onnxruntime-gpu is installed but could not load CUDA/cuDNN. The onnxruntime "
                       "message above names the missing library and the CUDA/cuDNN versions it needs: install "
                       "a CUDA build of PyTorch that matches (README step 1) or that CUDA + cuDNN runtime, "
                       "and check the NVIDIA driver with nvidia-smi")
        except Exception as e:  # noqa: BLE001 - e.g. onnx missing; the face engine will still report it
            report("WARN", "could not test onnxruntime on the GPU", f"{type(e).__name__}: {e}")
    if cpu_ort and gpu_ort and "CUDAExecutionProvider" in providers:
        report("WARN", "both onnxruntime and onnxruntime-gpu are installed",
               f"works now, but reinstalling packages can break it again. Fix: {fix}")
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
