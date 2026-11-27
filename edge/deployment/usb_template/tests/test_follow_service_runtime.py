import importlib.util
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
SPEC = importlib.util.spec_from_file_location("run_follow_service", TOOLS / "08_run_follow_auto.py")
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


class FollowServiceRuntimeTests(unittest.TestCase):
    def test_requires_both_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "LoadCredential"):
                TOOL.read_service_credentials(None)
            (path / "mqtt_password").write_text("dummy-mqtt\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "https_password"):
                TOOL.read_service_credentials(directory)
            (path / "https_password").write_text("dummy-https\n", encoding="utf-8")
            self.assertEqual(TOOL.read_service_credentials(directory), ("dummy-mqtt", "dummy-https"))
            (path / "https_password").write_text("invalid\nmultiline", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "https_password"):
                TOOL.read_service_credentials(directory)

    def test_production_does_not_prompt_and_arms_live_delivery(self):
        config = {
            "device_code": "DOG-EXAMPLE-01",
            "source": {"serial_number": "GEMINI335_SERIAL"},
            "mqtt": {"mode": "mqtt"},
            "output": {},
        }
        with (
            patch.object(sys, "argv", ["08_run_follow_auto.py", "--service"]),
            patch.dict(os.environ, {"CREDENTIALS_DIRECTORY": "/systemd-test", "TERMITE_MQTT_PASSWORD": "ignored"}),
            patch.object(TOOL, "read_service_credentials", return_value=("mock-mqtt", "mock-https")) as read,
            patch.object(TOOL, "load_cloud_config", return_value=config),
            patch.object(TOOL, "check_runtime"),
            patch.object(TOOL, "new_run", return_value=Path("test-run")),
            patch.object(TOOL.signal, "signal"),
            patch.object(TOOL.getpass, "getpass") as prompt,
            patch("builtins.input") as confirm,
            patch("termite_edge.locks.exclusive_lock", return_value=nullcontext()),
            patch("termite_edge.follow.FollowSubscriber") as subscriber,
            patch("termite_edge.follow.FollowRunner") as runner,
            patch("termite_edge.service.EdgeService") as service,
        ):
            TOOL.main()
            read.assert_called_once_with("/systemd-test")
            prompt.assert_not_called()
            confirm.assert_not_called()
            self.assertEqual(subscriber.call_args.args[-2:], ("DOG-EXAMPLE-01", "mock-mqtt"))
            service.assert_not_called()  # no model or camera while waiting for real FOLLOWING
            runner.call_args.args[1]()
            service.assert_called_once_with(config, mqtt_credentials=("DOG-EXAMPLE-01", "mock-mqtt"),
                                            upload_password="mock-https")
            self.assertEqual(config["evidence"]["upload_origin"], "https://robot.example.com")
            self.assertEqual(config["mqtt"]["mode"], "mqtt")
            self.assertEqual(os.environ["TERMITE_MQTT_PASSWORD"], "ignored")


if __name__ == "__main__":
    unittest.main()
