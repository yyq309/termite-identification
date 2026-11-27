import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from cloud_common import validate_cloud_policy


def load_tool(filename):
    spec = importlib.util.spec_from_file_location("test_" + filename.replace(".", "_"), TOOLS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CloudToolTests(unittest.TestCase):
    def config(self):
        return {"device_code": "DOG-EXAMPLE-01", "model": {"device": "0"}, "source": {"kind": "orbbec"},
                "mqtt": {"mode": "mqtt", "host": "mqtt.example.com", "port": 8883, "client_id": "",
                         "username_env": "TERMITE_MQTT_USERNAME", "password_env": "TERMITE_MQTT_PASSWORD"}}

    def test_cloud_policy(self):
        validate_cloud_policy(self.config())
        for key, val in (("client_id", "existing-hardware-client"), ("host", "unexpected-server")):
            cfg = self.config()
            cfg["mqtt"][key] = val
            with self.assertRaises(ValueError):
                validate_cloud_policy(cfg)
        cfg = self.config()
        cfg["device_code"] = "TERMITE-LOCAL-TEST"
        with self.assertRaises(ValueError):
            validate_cloud_policy(cfg)

    def test_no_switch_no_action(self):
        for file in ("05_test_mqtt.py", "06_run_live_mqtt.py"):
            tool = load_tool(file)
            with patch.object(sys, "argv", [file]), patch.object(tool, "load_cloud_config") as load:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    tool.main()
                load.assert_not_called()

    def test_manual_alarm_is_labelled_and_sent_once(self):
        tool = load_tool("05_test_mqtt.py")
        with tempfile.TemporaryDirectory() as root:
            with patch.object(sys, "argv", ["05", "--send-test-alarm"]), \
                 patch.object(tool, "load_cloud_config", return_value=self.config()), \
                 patch.object(tool, "confirm_and_credentials"), patch.object(tool, "forget_credentials"), \
                 patch.object(tool, "new_run", return_value=Path(root)), \
                 patch("termite_edge.alarm.MqttPublisher") as publisher, contextlib.redirect_stdout(io.StringIO()):
                publisher.return_value.publish.return_value = "broker_puback"
                tool.main()
                publisher.return_value.publish.assert_called_once()
                result = json.loads((Path(root) / "result.json").read_text(encoding="utf-8"))
                self.assertIn("非真实识别", result["payload"]["title"])
                self.assertEqual(result["backend_ingestion"], "not_verified")
                self.assertNotIn("dedupe", result["payload"])
                self.assertNotIn("replayed", result["payload"])

    def test_live_test_stops_after_first_uncertain_event(self):
        tool = load_tool("06_run_live_mqtt.py")
        closed = []
        def frames(*_args, **_kwargs):
            try:
                yield object()
                yield object()
            finally:
                closed.append(True)
        cfg = self.config()
        cfg["output"] = {}
        cfg["source"].update(orbbec_wait_ms=1000, orbbec_max_timeouts=10)
        with tempfile.TemporaryDirectory() as root:
            with patch.object(sys, "argv", ["06", "--send-live-alarms"]), \
                 patch.object(tool, "load_cloud_config", return_value=cfg), patch.object(tool, "check_runtime"), \
                 patch.object(tool, "confirm_and_credentials"), patch.object(tool, "forget_credentials"), \
                 patch.object(tool, "new_run", return_value=Path(root)), \
                 patch("termite_edge.service.EdgeService") as service, \
                 patch("termite_edge.sources.orbbec_color", side_effect=frames), contextlib.redirect_stdout(io.StringIO()):
                service.return_value.process_frame.return_value = {
                    "payload": {"messageId": "test1", "evidence": {"positionStatus": "UNAVAILABLE"}},
                    "delivery": "failed_or_uncertain", "image_delivery": "not_sent",
                }
                tool.main()
                self.assertEqual(service.return_value.process_frame.call_count, 1)
                result = json.loads((Path(root) / "run_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(result["event_attempts"], 1)
                self.assertEqual(result["image_delivery"], "not_sent")
                self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
