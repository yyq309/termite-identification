"""Conservative separation of independent discoveries in one running task."""
from __future__ import annotations

import math
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime


def distance_m(first, second):
    lng1, lat1 = map(math.radians, first)
    lng2, lat2 = map(math.radians, second)
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lng2 - lng1) / 2) ** 2)
    return 12_742_000 * math.asin(math.sqrt(min(1, max(0, h))))


@dataclass(frozen=True)
class Finding:
    key: str
    anchor: tuple[float, float] | None


class FindingTracker:
    """A working, deliberately conservative A/B heuristic, not target geolocation."""

    def __init__(self, cfg, tolerance_px):
        self.merge_m = self._number(cfg, "merge_radius_m", 2.0)
        self.split_m = self._number(cfg, "new_site_distance_m", 4.0)
        self.clear_s = self._number(cfg, "clear_seconds", 1.5)
        self.no_fix_clear_s = self._number(cfg, "no_fix_clear_seconds", 6.0)
        self.fix_age_s = self._number(cfg, "position_max_age_seconds", 2.0)
        if self.split_m <= self.merge_m or self.no_fix_clear_s <= self.clear_s:
            raise ValueError("Finding separation must exceed merge radius and no-fix gap must exceed normal gap")
        self.tolerance_px = tolerance_px
        self.task = None
        self.sites = deque(maxlen=512)
        self.current = None
        self.reset_observations()

    @staticmethod
    def _number(cfg, key, default):
        value = cfg.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"findings.{key} must be a finite positive number")
        return float(value)

    def reset_observations(self):
        self.centers = []
        self.blank_since = None
        self.blank_frames = 0
        self.clear_gap = 0.0
        self.last_blank = None
        self.last_frame = None
        self.fixes = deque(maxlen=2)

    def _position(self, fix, captured, tick):
        if not fix:
            self.fixes.clear()
            return None
        point = fix["position"]
        measured = datetime.fromisoformat(fix["timestamp"])
        if not 0 <= (captured - measured).total_seconds() <= self.fix_age_s:
            self.fixes.clear()
            return None
        coords = (point["lng"], point["lat"])
        if not self.fixes or measured > self.fixes[-1][0]:
            self.fixes.append((measured, tick, coords))
        if len(self.fixes) < 2 or measured != self.fixes[-1][0]:
            return None
        if (tick - self.fixes[0][1] > self.fix_age_s
                or distance_m(self.fixes[0][2], coords) > self.merge_m):
            return None
        return coords

    @staticmethod
    def _centers(detections):
        return [((d.xyxy[0] + d.xyxy[2]) / 2, (d.xyxy[1] + d.xyxy[3]) / 2)
                for d in detections]

    def _continue_site(self, site, centers, point):
        # An anchor added later is only for edge grouping, never for updating the alarm.
        if site.anchor is None and point is not None:
            anchored = Finding(site.key, point)
            self.sites = deque((anchored if item.key == site.key else item for item in self.sites),
                               maxlen=self.sites.maxlen)
            site = anchored
        self.current = site
        self.centers = centers
        self.clear_gap = 0.0
        self.last_blank = None

    def observe(self, task, detections, confirmed, tick, fix, captured):
        """Return a new candidate finding, or None while extending an existing site."""
        if self.task != task:
            self.task = task
            self.sites.clear()
            self.current = None
            self.reset_observations()
        elif self.last_frame is not None and tick - self.last_frame > 2:
            # Do not count process downtime, a paused task or a camera outage as a visual gap.
            self.reset_observations()
        self.last_frame = tick
        point = self._position(fix, captured, tick)
        if not detections:
            if self.blank_since is None:
                self.blank_since = tick
            self.blank_frames += 1
            if self.blank_frames >= 3:
                self.clear_gap = max(self.clear_gap, tick - self.blank_since)
                self.last_blank = tick
            return None
        self.blank_since = None
        self.blank_frames = 0
        if not confirmed:
            return None
        centers = self._centers(confirmed)
        if self.current is None:
            return Finding(uuid.uuid4().hex, point)

        if point is not None:
            known = [(distance_m(site.anchor, point), site) for site in self.sites
                     if site.anchor is not None]
            nearby = min(known, key=lambda entry: entry[0]) if known else None
            if nearby and nearby[0] <= self.merge_m:
                self._continue_site(nearby[1], centers, point)
                return None

        same_view = not self.centers or any(
            abs(x - old_x) <= self.tolerance_px and abs(y - old_y) <= self.tolerance_px
            for x, y in centers for old_x, old_y in self.centers
        )
        if point is not None and self.current.anchor is not None:
            separate = distance_m(self.current.anchor, point) >= self.split_m and (
                self.clear_gap >= self.clear_s or not same_view
            )
        else:
            # Without two reliable locations, require a sustained observed blank interval.
            separate = self.clear_gap >= self.no_fix_clear_s
        if separate:
            return Finding(uuid.uuid4().hex, point)
        if (point is None and self.current.anchor is not None and self.clear_gap >= self.clear_s
                and self.last_blank is not None and tick - self.last_blank <= self.fix_age_s):
            # Give the next valid RTK measurements time to settle before merging a possible B site.
            return None
        self._continue_site(self.current, centers, point)
        return None

    def accept(self, finding, confirmed):
        self.sites.append(finding)
        self._continue_site(finding, self._centers(confirmed), finding.anchor)
