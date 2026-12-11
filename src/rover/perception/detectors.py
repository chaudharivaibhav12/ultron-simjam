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
