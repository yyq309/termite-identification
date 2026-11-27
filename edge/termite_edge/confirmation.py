"""Spatial K-of-N confirmation and event cooldown."""

from __future__ import annotations

from collections import deque

from .detection import Detection


def _center(det: Detection) -> tuple[float, float]:
    x1, y1, x2, y2 = det.xyxy
    return ((x1 + x2) / 2, (y1 + y2) / 2)


class ConfirmGate:
    def __init__(self, hits: int, window: int, tolerance_px: float, cooldown_seconds: float):
        if not 1 <= hits <= window or window < 1:
            raise ValueError("confirmation requires 1 <= hits <= window")
        if tolerance_px < 0 or cooldown_seconds < 0:
            raise ValueError("tolerance and cooldown must be nonnegative")
        self.hits = hits
        self.window = window
        self.tolerance_px = tolerance_px
        self.cooldown_seconds = cooldown_seconds
        self.history: deque[list[tuple[float, float]]] = deque(maxlen=window)
        self.last_alarm_monotonic: float | None = None

    def update(self, detections: list[Detection], now_monotonic: float, *,
               use_cooldown: bool = True) -> list[Detection]:
        centers = [_center(d) for d in detections]
        self.history.append(centers)
        confirmed = []
        for detection, center in zip(detections, centers):
            seen = sum(any(abs(center[0] - prior[0]) <= self.tolerance_px and
                           abs(center[1] - prior[1]) <= self.tolerance_px for prior in frame)
                       for frame in self.history)
            if seen >= self.hits:
                confirmed.append(detection)
        if not confirmed or not use_cooldown:
            return confirmed
        if self.last_alarm_monotonic is not None and \
                now_monotonic - self.last_alarm_monotonic < self.cooldown_seconds:
            return []
        self.last_alarm_monotonic = now_monotonic
        return confirmed

    def reset_history(self) -> None:
        self.history.clear()
