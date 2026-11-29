"""Face detection + recognition with InsightFace.

  Detector:   SCRFD-10G (in the buffalo_l pack)  - finds faces + 5 landmarks inside a person crop
  Recogniser: ArcFace R100 trained on WebFace600K - 512-d embedding, compared by cosine similarity

Models download automatically on first use to ~/.insightface/models/buffalo_l
(https://github.com/deepinsight/insightface/tree/master/python-package).

NOTE on licensing: InsightFace's pretrained packs are released for NON-COMMERCIAL research use.
For a commercial factory deployment either obtain a commercial licence from InsightFace
(https://www.insightface.ai) or swap in a commercially-usable recogniser - see README.
"""
from __future__ import annotations

import numpy as np


class FaceEngine:
    def __init__(self, model_pack: str = "buffalo_l", det_size: int = 640, gpu_id: int = 0):
        if gpu_id >= 0:
            try:  # PyTorch's CUDA/cuDNN libraries, once loaded, can be shared by onnxruntime-gpu
                import torch  # noqa: F401
            except ImportError:
                pass
        import onnxruntime as ort
        from insightface.app import FaceAnalysis

        if gpu_id >= 0 and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()  # finds CUDA/cuDNN from PyTorch or the nvidia-* pip packages
            except Exception as e:  # noqa: BLE001 - only a best-effort helper
                print(f"onnxruntime.preload_dlls failed: {e}")
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu_id >= 0 else ["CPUExecutionProvider"]
        self.app = FaceAnalysis(name=model_pack, allowed_modules=["detection", "recognition"], providers=providers)
        self.app.prepare(ctx_id=gpu_id, det_size=(det_size, det_size))
        used = self.app.models["recognition"].session.get_providers()
        self.on_gpu = "CUDAExecutionProvider" in used
        if gpu_id >= 0 and not self.on_gpu:
            print("WARNING: face models are running on the CPU, not the GPU (onnxruntime providers: "
                  f"{ort.get_available_providers()}). Usually the CPU 'onnxruntime' package hides "
                  "'onnxruntime-gpu', or CUDA/cuDNN is missing. Run  python tools/check_env.py")

    def best_face(self, img_bgr: np.ndarray, min_face_px: int = 40, min_det_score: float = 0.6):
        """Largest confident face in the image -> (embedding[512] normalised, bbox, det_score) or None.

        Runs the detector first and ArcFace only on the chosen face (FaceAnalysis.get would embed every
        detected face, including the ones too small to use)."""
        from insightface.app.common import Face

        bboxes, kpss = self.app.det_model.detect(img_bgr, max_num=0, metric="default")
        best = None
        for i in range(bboxes.shape[0]):
            x1, y1, x2, y2, score = bboxes[i]
            if min(x2 - x1, y2 - y1) < min_face_px or score < min_det_score:
                continue
            area = (x2 - x1) * (y2 - y1)
            if best is None or area > best[0]:
                best = (area, i)
        if best is None:
            return None
        i = best[1]
        face = Face(bbox=bboxes[i, :4], kps=None if kpss is None else kpss[i], det_score=float(bboxes[i, 4]))
        self.app.models["recognition"].get(img_bgr, face)
        return face.normed_embedding.astype(np.float32), face.bbox.astype(int), float(face.det_score)


class Gallery:
    """In-memory matrix of enrolled embeddings for fast matching (40-50 people x ~10 photos is tiny)."""

    def __init__(self, matrix: np.ndarray, person_ids: list[int], names: dict[int, str]):
        self.matrix = matrix
        self.person_ids = np.asarray(person_ids)
        self.names = names

    def match(self, emb: np.ndarray, threshold: float):
        """Return (person_id, score) of the best match above threshold, else (None, best_score)."""
        if len(self.person_ids) == 0:
            return None, 0.0
        sims = self.matrix @ emb
        # Score per person = max over that person's photos.
        best_pid, best = None, -1.0
        for pid in np.unique(self.person_ids):
            s = float(sims[self.person_ids == pid].max())
            if s > best:
                best_pid, best = int(pid), s
        return (best_pid, best) if best >= threshold else (None, best)


def crop_upper_body(frame: np.ndarray, box, pad: float = 0.15) -> np.ndarray:
    """Top ~half of a person box with padding: where the face is, and much faster than the full frame."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx1 = int(max(0, x1 - pad * bw))
    cx2 = int(min(w, x2 + pad * bw))
    cy1 = int(max(0, y1 - pad * bh))
    cy2 = int(min(h, y1 + 0.55 * bh))
    return frame[cy1:cy2, cx1:cx2]
