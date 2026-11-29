"""YOLOv8 detection (batched across cameras on the GPU) + one ByteTrack tracker per camera."""
from __future__ import annotations

import numpy as np
import supervision as sv


class MultiCamDetector:
    def __init__(self, det_cfg: dict, trk_cfg: dict):
        from ultralytics import YOLO

        self.model = YOLO(det_cfg["weights"])
        self.cfg = det_cfg
        self.trk_cfg = trk_cfg
        names = self.model.names  # {id: name}
        self.class_names = names
        matches = [i for i, n in names.items() if n == det_cfg.get("person_class", "person")]
        if not matches:
            raise ValueError(f"person_class '{det_cfg.get('person_class')}' not in model classes {names}")
        self.person_cls = matches[0]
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
                                     device=c["device"], half=c.get("half", False), verbose=False)
        out = []
        for res in results:
            det = sv.Detections.from_ultralytics(res)
            is_person = det.class_id == self.person_cls
            out.append((det[is_person], det[~is_person]))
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
