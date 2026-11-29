"""YOLOv8 detection (batched across cameras on the GPU) + one ByteTrack tracker per camera."""
from __future__ import annotations

import numpy as np
import supervision as sv


class MultiCamDetector:
    def __init__(self, det_cfg: dict, trk_cfg: dict):
        if not hasattr(sv, "ByteTrack"):  # fail at start-up, not on the first person
            raise ImportError(f"supervision {sv.__version__} has no ByteTrack (removed in 0.31). "
                              'Install a supported version:  pip install "supervision>=0.22,<0.31"')
        from ultralytics import YOLO
        from ultralytics.utils import DEFAULT_CFG_DICT

        from .config import resolve

        # Relative weight paths are relative to factory_vision/ (like every other path in the config);
        # a bare model name such as yolov8m.pt that does not exist locally is downloaded by ultralytics.
        weights = str(det_cfg["weights"])
        self.model = YOLO(str(resolve(weights)) if resolve(weights).exists() else weights)
        self.cfg = det_cfg
        # FP16 on the GPU. Newer ultralytics replaced the 'half' argument with 'quantize=16'.
        self.precision = {}
        if det_cfg.get("half") and str(det_cfg.get("device", "")).lower() != "cpu":
            self.precision = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
        self.trk_cfg = trk_cfg
        names = self.model.names  # {id: name}
        self.class_names = names
        matches = [i for i, n in names.items() if n == det_cfg.get("person_class", "person")]
        if not matches:
            raise ValueError(f"person_class '{det_cfg.get('person_class')}' not in model classes {names}")
        self.person_cls = matches[0]
        # Which non-person classes count as "machines" (empty = every other class of the model).
        wanted = set(det_cfg.get("machine_classes") or [])
        unknown = wanted - set(names.values())
        if unknown:
            raise ValueError(f"machine_classes {sorted(unknown)} not in model classes {names}")
        self.machine_cls = np.array([i for i, n in names.items() if i != self.person_cls and (not wanted or n in wanted)])
        self.trackers: dict[str, sv.ByteTrack] = {}

    def _tracker(self, cam_id: str) -> sv.ByteTrack:
        if cam_id not in self.trackers:
            t = self.trk_cfg
            self.trackers[cam_id] = sv.ByteTrack(
                track_activation_threshold=t["track_activation_threshold"],
                lost_track_buffer=t["lost_track_buffer"],
                minimum_matching_threshold=t["minimum_matching_threshold"],
                frame_rate=t["frame_rate"],
            )
        return self.trackers[cam_id]

    def detect(self, frames: list[np.ndarray]) -> list[tuple[sv.Detections, sv.Detections]]:
        """Run one GPU batch. Returns [(people, machines), ...] in the same order as frames."""
        c = self.cfg
        results = self.model.predict(frames, conf=c["conf"], iou=c["iou"], imgsz=c["imgsz"],
                                     device=c["device"], verbose=False, **self.precision)
        out = []
        for res in results:
            det = sv.Detections.from_ultralytics(res)
            is_person = det.class_id == self.person_cls
            is_machine = np.isin(det.class_id, self.machine_cls)
            out.append((det[is_person], det[is_machine]))
        return out

    def track(self, cam_id: str, people: sv.Detections) -> sv.Detections:
        """Assign persistent tracker_id to people of one camera."""
        return self._tracker(cam_id).update_with_detections(people)


def suppress_machine_confusions(people: sv.Detections, machines: sv.Detections, iou_thr: float = 0.7) -> sv.Detections:
    """Drop a 'person' box that almost coincides with a more confident machine box
    (typical for robot arms / humanoid machine parts once you train machine classes)."""
    if len(people) == 0 or len(machines) == 0:
        return people
    ious = sv.box_iou_batch(people.xyxy, machines.xyxy)  # [P, M]
    keep = np.ones(len(people), bool)
    for i in range(len(people)):
        j = int(ious[i].argmax())
        if ious[i, j] >= iou_thr and machines.confidence[j] > people.confidence[i]:
            keep[i] = False
    return people[keep]
