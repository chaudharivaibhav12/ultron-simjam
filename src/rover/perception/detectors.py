"""Detectors: image(s) -> per-object pixel masks. All share one interface, so the tracker
doesn't care where detections come from.

- SimSegDetector: MuJoCo's instance segmentation render (the sim's "perfect detector").
- ViamVisionDetector: any Viam vision service (e.g. viam-labs:vision:yolov8) via GetDetections;
  boxes become masks by keeping the pixels whose depth is near the box's median depth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    label: str
    cam: str
    mask: np.ndarray   # HxW bool
    score: float = 1.0


class SimSegDetector:
    name = "sim_seg"

    def __init__(self, model, objects: list[str]):
        self.ids = {}
        for o in objects:
            try:
                self.ids[model.body(o).id] = o
            except KeyError:
                pass

    def detect(self, frame) -> list[Detection]:
        out = []
        for bid, name in self.ids.items():
            m = frame.seg == bid
            if m.any():
                out.append(Detection(name, frame.cam, m, 1.0))
        return out


class ViamVisionDetector:
    """Calls a Viam vision service with our rendered frame. Needs a machine connection
    (viam.robot.client.RobotClient) and a service that knows our objects: a COCO-trained YOLO
    will not recognise 'battery' or 'antenna' until it is fine-tuned (SimSegDetector can
    auto-label training images for that)."""
    name = "viam"

    def __init__(self, robot_client, cfg: dict):
        import asyncio

        from viam.services.vision import VisionClient
        self.loop = asyncio.get_event_loop()
        self.vision = VisionClient.from_robot(robot_client, cfg.get("vision_service", "yolo"))
        self.label_map = cfg.get("label_map", {}) or {}
        self.min_conf = float(cfg.get("min_confidence", 0.4))

    def detect(self, frame) -> list[Detection]:
        import io

        from PIL import Image
        from viam.media.video import CameraMimeType, ViamImage
        buf = io.BytesIO()
        Image.fromarray(frame.rgb).save(buf, format="JPEG")
        dets = self.loop.run_until_complete(self.vision.get_detections(ViamImage(buf.getvalue(), CameraMimeType.JPEG)))
        out = []
        for d in dets:
            if d.confidence < self.min_conf:
                continue
            name = self.label_map.get(d.class_name, d.class_name)
            box = np.zeros(frame.depth.shape, bool)
            box[d.y_min:d.y_max, d.x_min:d.x_max] = True
            dep = frame.depth[box]
            if dep.size == 0:
                continue
            med = np.median(dep)
            out.append(Detection(name, frame.cam, box & (np.abs(frame.depth - med) < 0.05), float(d.confidence)))
        return out


def box_to_mask(frame, x0, y0, x1, y1, extent):
    """A box on the image -> the pixels of the object inside it: the ones nearest the camera,
    within the object's own size (the bench or wall behind is farther away)."""
    h, w = frame.depth.shape
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
    m = np.zeros((h, w), bool)
    if x1 <= x0 or y1 <= y0:
        return m
    d = frame.depth[y0:y1, x0:x1]
    near = np.percentile(d, 10)
    m[y0:y1, x0:x1] = d < near + extent
    return m


class YoloDetector:
    """Our YOLOv8 fine-tuned on the 4 parts, run on each camera's RGB image (ultralytics).
    The same weights can be loaded into Viam's viam-labs:vision:yolov8 module."""
    name = "yolo"

    def __init__(self, cfg: dict, sizes: dict, root):
        from pathlib import Path

        from ultralytics import YOLO
        y = cfg.get("yolo", {})
        path = Path(y.get("weights", "models/parts_yolov8n.pt"))
        self.model = YOLO(str(path if path.is_absolute() else Path(root) / path))
        self.conf = float(y.get("min_confidence", 0.35))
        self.imgsz = int(y.get("imgsz", 640))
        self.extent = {k: float(max(v)) * 0.8 for k, v in sizes.items()}

    def detect(self, frame) -> list[Detection]:
        r = self.model.predict(frame.rgb, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        best = {}
        for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            name = r.names[int(c)]
            if name not in best or s > best[name][1]:
                best[name] = (b, float(s))
        out = []
        for name, (b, s) in best.items():   # one of each part, the most confident
            m = box_to_mask(frame, *b, self.extent.get(name, 0.03))
            if m.any():
                out.append(Detection(name, frame.cam, m, s))
        return out
