from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

from termite_edge.alarm import alarm_payload, load_telemetry
from termite_edge.confirmation import ConfirmGate
from termite_edge.detection import Detection, nms, tile_origins
from termite_edge.evidence import fix_sample, frame_fix
from termite_edge.service import EdgeService, load_config
from termite_edge.sources import Frame


BOX = Detection((10.0, 20.0, 40.0, 50.0), 0.91)


class FakeDetector:
    def detect(self, _image):
        return [BOX]


class FakePublisher:
    def __init__(self):
        self.sent = []

    def publish(self, topic, payload):
        self.sent.append((topic, payload))
        return "dry_run"


class FailingPublisher:
    def __init__(self):
        self.calls = 0

    def publish(self, _topic, _payload):
        self.calls += 1
        raise ConnectionError("test network failure")


class CoreTests(unittest.TestCase):
    def test_tile_and_nms(self):
        origins = tile_origins(1280, 720, 640, 0.25)
        self.assertIn((640, 80), origins)
        self.assertEqual(len(nms([BOX, Detection((11, 21, 41, 51), .8)], .5)), 1)
        with self.assertRaises(ValueError):
            tile_origins(640, 480, 640, 1.0)

    def test_confirmation_cooldown(self):
        gate = ConfirmGate(3, 5, 60, 10)
        self.assertEqual(gate.update([BOX], 1), [])
        self.assertEqual(gate.update([BOX], 2), [])
        self.assertEqual(gate.update([BOX], 3), [BOX])
        self.assertEqual(gate.update([BOX], 4), [])
        self.assertEqual(gate.update([BOX], 14), [BOX])

    def test_project_alarm_schema(self):
        payload = alarm_payload("DOG-EXAMPLE-01", 7, "boot1",
                                datetime(2026, 10, 19, tzinfo=timezone.utc), [BOX],
                                {"taskId": 42, "position": {"lng": 120.1, "lat": 30.2}})
        self.assertEqual(payload["messageType"], "alarm")
        self.assertEqual(payload["alarmType"], "TERMITE_DETECTED")
        self.assertEqual(payload["position"]["coordSystem"], "WGS84")
        self.assertNotIn("replayed", payload)
        self.assertNotIn("snapshotUrl", payload)

    def test_telemetry_requires_fresh_timestamp(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "latest.json"
            path.write_text(json.dumps({"position": {"lng": 120, "lat": 30}}), encoding="utf-8")
            self.assertEqual(load_telemetry(path), {})
            now = datetime.now(timezone.utc).isoformat()
            path.write_text(json.dumps({"timestamp": now, "taskId": 42}), encoding="utf-8")
            self.assertEqual(load_telemetry(path)["taskId"], 42)

    def test_local_evidence_and_one_alarm(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)
            cfg = {
                "device_code": "DOG-EXAMPLE-01",
                "model": {"weights": str(output / "missing.pt"), "device": "0",
                          "confidence": .65, "tile_size": 640,
                          "tile_overlap": .25, "nms_iou": .5},
                "source": {"kind": "directory", "directory": str(output)},
                "confirmation": {"hits": 3, "window": 5,
                                 "center_tolerance_px": 60, "cooldown_seconds": 60},
                "output": {"directory": str(output)},
                "mqtt": {"mode": "dry_run"},
                "telemetry": {"latest_json": ""},
            }
            publisher = FakePublisher()
            service = EdgeService(cfg, detector=FakeDetector(), publisher=publisher)
            frame = Frame(Image.new("RGB", (64, 64), "white"),
                          datetime.now(timezone.utc), "unit-test", False)
            self.assertIsNone(service.process_frame(frame, 1))
            self.assertIsNone(service.process_frame(frame, 2))
            event = service.process_frame(frame, 3)
            self.assertIsNotNone(event)
            self.assertEqual(len(publisher.sent), 1)
            self.assertTrue(Path(event["original_image"]).is_file())
            self.assertTrue(Path(event["annotated_image"]).is_file())
            saved = json.loads((Path(event["original_image"]).parent / "event.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["delivery"], "dry_run")
            self.assertIsNone(service.process_frame(frame, 4))

    def test_replay_cannot_enable_real_mqtt(self):
        with tempfile.TemporaryDirectory() as root:
            cfg_path = Path(root) / "config.json"
            cfg_path.write_text(json.dumps({
                "device_code": "DOG-EXAMPLE-01", "model": {}, "output": {},
                "source": {"kind": "directory"}, "mqtt": {"mode": "mqtt"},
                "telemetry": {}
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "refusing"):
                load_config(cfg_path)

    def test_frame_fix_rejects_future_stale_and_no_fix(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "fix.json"
            now = datetime.now(timezone.utc)
            def sample(delta, status=0):
                measured = now + timedelta(seconds=delta)
                return fix_sample(int(measured.timestamp()), measured.microsecond * 1000,
                                  status, 30.2, 120.1, measured + timedelta(milliseconds=50))
            def update(*items):
                path.write_text(json.dumps({"samples": items}), encoding="utf-8")
            update(sample(-1), sample(1, 2))
            self.assertEqual(frame_fix(path, now)["position"]["lat"], 30.2)
            update(sample(-6))
            self.assertEqual(frame_fix(path, now), {})
            update(sample(-1), sample(-.5, -1))
            self.assertEqual(frame_fix(path, now), {})

    def test_only_current_confirming_frame_uploaded_after_puback(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = {
                "device_code": "DOG-EXAMPLE-01",
                "model": {"weights": str(Path(root) / "missing.pt")},
                "confirmation": {"hits": 1, "window": 1, "center_tolerance_px": 60,
                                 "cooldown_seconds": 0},
                "output": {"directory": root},
                "mqtt": {"mode": "mqtt"},
                "evidence": {"upload_origin": "https://test.invalid"},
            }
            publisher = FakePublisher()
            service = EdgeService(cfg, detector=FakeDetector(), publisher=publisher)
            frame = Frame(Image.new("RGB", (64, 64), "white"), datetime.now(timezone.utc),
                          "unit-test", True)
            with patch("termite_edge.service.upload_image", return_value="uploaded") as upload:
                event = service.process_frame(frame, 1)
                upload.assert_not_called()
                self.assertEqual(event["payload"]["evidence"]["positionStatus"], "UNAVAILABLE")
                with patch.object(publisher, "publish", return_value="broker_puback"):
                    event = service.process_frame(frame, 2)
                    upload.assert_called_once_with("https://test.invalid", "DOG-EXAMPLE-01",
                                                   event["payload"]["messageId"],
                                                   Path(event["annotated_image"]))
                    self.assertEqual(event["image_delivery"], "uploaded")

    def test_inference_result_discarded_if_follow_pauses_mid_frame(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = {
                "device_code": "DOG-EXAMPLE-01",
                "model": {"weights": str(Path(root) / "missing.pt")},
                "confirmation": {"hits": 1, "window": 1, "center_tolerance_px": 60,
                                 "cooldown_seconds": 0},
                "output": {"directory": root},
                "mqtt": {"mode": "dry_run"},
            }
            publisher = FakePublisher()
            service = EdgeService(cfg, detector=FakeDetector(), publisher=publisher)
            frame = Frame(Image.new("RGB", (64, 64), "white"), datetime.now(timezone.utc),
                          "unit-test", True)
            checks = iter((True, False))
            event = service.process_frame(frame, should_continue=lambda: next(checks))
            self.assertIsNone(event)
            self.assertEqual(publisher.sent, [])
            self.assertFalse((Path(root) / "events").exists())

    def test_live_alarm_stale_and_failure_are_not_replayed(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = {
                "device_code": "DOG-EXAMPLE-01",
                "model": {"weights": str(Path(root) / "missing.pt"), "device": "0",
                          "confidence": .65, "tile_size": 640,
                          "tile_overlap": .25, "nms_iou": .5},
                "source": {"kind": "orbbec"},
                "confirmation": {"hits": 1, "window": 1,
                                 "center_tolerance_px": 60, "cooldown_seconds": 0},
                "output": {"directory": str(Path(root) / "out")},
                "mqtt": {"mode": "mqtt", "max_alarm_age_seconds": 10},
                "telemetry": {"latest_json": ""},
            }
            publisher = FailingPublisher()
            service = EdgeService(cfg, detector=FakeDetector(), publisher=publisher)
            image = Image.new("RGB", (64, 64), "white")
            old = Frame(image, datetime.now(timezone.utc) - timedelta(minutes=1), "old", True)
            stale_event = service.process_frame(old, 1)
            self.assertEqual(stale_event["delivery"], "suppressed_stale")
            self.assertEqual(publisher.calls, 0)
            live = Frame(image, datetime.now(timezone.utc), "live", True)
            failed_event = service.process_frame(live, 2)
            self.assertEqual(failed_event["delivery"], "failed_or_uncertain")
            self.assertEqual(publisher.calls, 1)
            self.assertEqual(len(list((Path(root) / "out" / "events").glob("*/event.json"))), 2)


if __name__ == "__main__":
    unittest.main()
