import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from termite_edge.detection import Detection
from termite_edge.findings import FindingTracker
from termite_edge.service import EdgeService
from termite_edge.sources import Frame


A = (120.0, 30.0)
B = (120.0, 30.00006)  # about 6.7 m
BOX = Detection((10, 10, 28, 28), 0.95)
SHIFTED = Detection((95, 10, 113, 28), 0.95)
TASK = ("person_follow", "task-1")
START = datetime(2026, 11, 12, tzinfo=timezone.utc)


def make_fix(t, point):
    if point is None:
        return {}
    return {"timestamp": (START + timedelta(seconds=t)).isoformat(),
            "position": {"lng": point[0], "lat": point[1], "coordSystem": "WGS84"}}


class FindingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = FindingTracker({}, 60)

    def step(self, t, point, boxes=(BOX,), *, task=TASK, fix_at=None):
        result = self.tracker.observe(task, boxes, boxes, t,
                                      make_fix(t if fix_at is None else fix_at, point),
                                      START + timedelta(seconds=t))
        if result is not None:
            self.tracker.accept(result, boxes)
        return result

    def test_repeat_a_then_new_b_then_return_a(self):
        self.step(0, A, ())
        first = self.step(0.5, A)
        self.assertEqual(first.anchor, A)
        self.assertIsNone(self.step(1, (120, 30.000005)))
        for t in (1.5, 2, 2.5, 3, 3.5):
            self.assertIsNone(self.step(t, B, ()))
        second = self.step(4, B)
        self.assertEqual(second.anchor, B)
        self.assertNotEqual(first.key, second.key)
        self.assertIsNone(self.step(4.5, B))
        for t in (5, 5.5, 6, 6.5, 7):
            self.step(t, A, ())
        self.assertIsNone(self.step(7.5, A))
        self.assertEqual(self.tracker.current.key, first.key)

    def test_continuous_visual_match_survives_moving_robot(self):
        self.step(0, A, ())
        first = self.step(.5, A)
        for t in (1, 1.5, 2, 2.5):
            self.assertIsNone(self.step(t, B))
        self.assertEqual(self.tracker.current, first)

    def test_stale_fix_and_camera_pause_do_not_make_new_site(self):
        self.step(0, A, ())
        first = self.step(.5, A)
        self.assertIsNone(self.step(1, B, (SHIFTED,), fix_at=-8))
        self.tracker.reset_observations()
        self.assertIsNone(self.step(42, None))
        self.assertEqual(self.tracker.current, first)

    def test_no_fix_fallback_requires_a_long_observed_gap(self):
        first = self.step(0, None)
        for i in range(1, 8):
            self.assertIsNone(self.step(i / 2, None, ()))
        self.assertIsNone(self.step(4, None))
        for i in range(9, 23):
            self.assertIsNone(self.step(i / 2, None, ()))
        second = self.step(11.5, None)
        self.assertNotEqual(first.key, second.key)
        self.assertIsNone(second.anchor)

    def test_unstable_location_cannot_split_and_new_task_can(self):
        self.step(0, A, ())
        first = self.step(.5, A)
        self.assertIsNone(self.step(1, B, (SHIFTED,)))
        self.assertIsNone(self.step(1.5, A, (SHIFTED,)))
        second = self.step(2, A, task=("person_follow", "task-2"))
        self.assertNotEqual(first.key, second.key)

    def test_edge_sends_a_and_b_without_waiting_global_cooldown(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = {
                "device_code": "DOG-EXAMPLE-01",
                "model": {"weights": str(Path(folder) / "missing.pt")},
                "confirmation": {"hits": 1, "window": 1, "center_tolerance_px": 60,
                                 "cooldown_seconds": 60},
                "output": {"directory": folder},
                "mqtt": {"mode": "dry_run"},
                "evidence": {"rtk_json": "virtual.json"},
            }
            detector = Mock()
            publisher = Mock()
            publisher.publish.return_value = "dry_run"
            service = EdgeService(cfg, detector=detector, publisher=publisher)
            image = Image.new("RGB", (128, 64))
            trigger = {"kind": "person_follow", "id": "task-1"}

            def frame(t, where, detections):
                detector.detect.return_value = detections
                with patch("termite_edge.service.frame_fix", return_value=make_fix(t, where)):
                    return service.process_frame(Frame(image, START + timedelta(seconds=t), "test", True),
                                                 t, trigger=trigger)
            self.assertIsNone(frame(0, A, []))
            first = frame(.5, A, [BOX])
            self.assertIsNone(frame(1, A, [BOX]))
            for t in (1.5, 2, 2.5, 3, 3.5):
                self.assertIsNone(frame(t, B, []))
            second = frame(4, B, [BOX])
            self.assertIsNone(frame(4.5, B, [BOX]))
            self.assertEqual(publisher.publish.call_count, 2)
            self.assertNotEqual(first["payload"]["findingId"], second["payload"]["findingId"])
            for event, point in ((first, A), (second, B)):
                self.assertEqual(event["payload"]["position"]["lat"], point[1])
                self.assertEqual(event["payload"]["timestamp"], event["payload"]["evidence"]["capturedAt"])
                self.assertTrue(Path(event["annotated_image"]).is_file())
            self.assertNotEqual(first["annotated_image"], second["annotated_image"])


if __name__ == "__main__":
    unittest.main()
