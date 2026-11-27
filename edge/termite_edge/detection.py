"""Full-image + tiled YOLO inference, adapted from the training project's sliced_infer.py."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    confidence: float

    def as_dict(self) -> dict:
        x1, y1, x2, y2 = self.xyxy
        return {
            "label": "termite",
            "confidence": round(self.confidence, 4),
            "bbox": {"x": round(x1, 1), "y": round(y1, 1),
                     "w": round(x2 - x1, 1), "h": round(y2 - y1, 1)},
        }


def tile_origins(width: int, height: int, tile: int, overlap: float):
    if tile <= 0 or not 0 <= overlap < 1:
        raise ValueError("tile must be positive and overlap must be in [0,1)")
    step = max(1, int(tile * (1 - overlap)))

    def axis(size):
        end = max(0, size - tile)
        values = list(range(0, end + 1, step))
        if values[-1] != end:
            values.append(end)
        return values

    return [(x, y) for y in axis(height) for x in axis(width)]


def nms(detections: list[Detection], threshold: float) -> list[Detection]:
    if not 0 <= threshold <= 1:
        raise ValueError("nms_iou must be in [0,1]")
    if not detections:
        return []
    boxes = np.array([d.xyxy for d in detections], dtype=float)
    scores = np.array([d.confidence for d in detections], dtype=float)
    areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = int(order[0])
        keep.append(detections[i])
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        intersection = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = intersection / (areas[i] + areas[rest] - intersection + 1e-9)
        order = rest[iou <= threshold]
    return keep


class YoloDetector:
    def __init__(self, weights: str, device: str, confidence: float,
                 tile_size: int, tile_overlap: float, nms_iou: float):
        if not 0 < confidence <= 1:
            raise ValueError("confidence must be in (0,1]")
        tile_origins(1, 1, tile_size, tile_overlap)
        if not 0 <= nms_iou <= 1:
            raise ValueError("nms_iou must be in [0,1]")
        from ultralytics import YOLO  # Import only when actually running inference.
        self.model = YOLO(weights)
        self.device = device
        self.confidence = confidence
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.nms_iou = nms_iou

    def detect(self, image: Image.Image) -> list[Detection]:
        image = image.convert("RGB")
        width, height = image.size
        passes = [(0, 0, image)]
        if width > self.tile_size or height > self.tile_size:
            for x, y in tile_origins(width, height, self.tile_size, self.tile_overlap):
                passes.append((x, y, image.crop((x, y, min(x + self.tile_size, width),
                                                min(y + self.tile_size, height)))))
        found = []
        for x, y, patch in passes:
            result = self.model.predict(patch, imgsz=self.tile_size,
                                        conf=self.confidence, device=self.device,
                                        verbose=False)[0]
            if result.boxes is None:
                continue
            for box, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                found.append(Detection(tuple(float(v) for v in (box[0] + x, box[1] + y,
                                                               box[2] + x, box[3] + y)), float(score)))
        return nms(found, self.nms_iou)
