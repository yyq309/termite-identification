import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from termite_edge import sources


class CameraSourceTests(unittest.TestCase):
    def sdk(self):
        sdk = types.ModuleType("pyorbbecsdk")
        sdk.Context = Mock()
        sdk.Pipeline = Mock()
        sdk.Config = Mock()
        sdk.OBSensorType = types.SimpleNamespace(COLOR_SENSOR="COLOR")
        sdk.OBFormat = types.SimpleNamespace(**{name: name for name in
            ("RGB", "BGR", "MJPG", "YUYV", "UYVY", "NV12", "NV21", "I420")})
        devices = sdk.Context.return_value.query_devices.return_value
        devices.get_count.return_value = 2
        device = devices.get_device_by_serial_number.return_value
        info = device.get_device_info.return_value
        info.get_serial_number.return_value = "GEMINI335_SERIAL"
        info.get_name.return_value = "Orbbec Gemini 335"
        return sdk

    def test_exact_serial_and_color_only_profile(self):
        sdk = self.sdk()
        pipe = sdk.Pipeline.return_value
        with patch.dict(sys.modules, {"pyorbbecsdk": sdk}), \
             patch.object(sources, "_orbbec_frame_to_image", return_value=Image.new("RGB", (1280, 720))):
            stream = sources.orbbec_color(serial_number="GEMINI335_SERIAL")
            frame = next(stream)
            stream.close()
        devices = sdk.Context.return_value.query_devices.return_value
        devices.get_device_by_serial_number.assert_called_once_with("GEMINI335_SERIAL")
        devices.get_device_by_index.assert_not_called()
        sdk.Pipeline.assert_called_once_with(devices.get_device_by_serial_number.return_value)
        pipe.get_stream_profile_list.assert_called_once_with("COLOR")
        pipe.get_stream_profile_list.return_value.get_video_stream_profile.assert_called_once_with(1280, 720, "MJPG", 30)
        sdk.Config.return_value.disable_all_stream.assert_called_once()
        sdk.Config.return_value.enable_stream.assert_called_once()
        pipe.start.assert_called_once_with(sdk.Config.return_value)
        pipe.stop.assert_called_once()
        self.assertIn("GEMINI335_SERIAL", frame.source_name)

    def test_multiple_devices_require_serial(self):
        sdk = self.sdk()
        with patch.dict(sys.modules, {"pyorbbecsdk": sdk}), self.assertRaisesRegex(RuntimeError, "Multiple"):
            next(sources.orbbec_color())
        sdk.Pipeline.assert_not_called()

    def test_missing_color_stops_pipeline(self):
        sdk = self.sdk()
        pipe = sdk.Pipeline.return_value
        pipe.wait_for_frames.return_value.get_color_frame.return_value = None
        with patch.dict(sys.modules, {"pyorbbecsdk": sdk}), self.assertRaises(TimeoutError):
            next(sources.orbbec_color(serial_number="GEMINI335_SERIAL", max_timeouts=2))
        pipe.stop.assert_called_once()

    def test_shared_config_mapping(self):
        options = sources.orbbec_options({"serial_number": "GEMINI335_SERIAL", "color_width": 1280,
                                          "color_height": 720, "color_fps": 30, "color_format": "MJPG"})
        self.assertEqual(options["serial_number"], "GEMINI335_SERIAL")
        self.assertEqual(options["color_width"], 1280)
        self.assertEqual(options["color_fps"], 30)
        self.assertEqual(options["wait_ms"], 1000)

    def test_mjpg_accepts_bytes_and_numpy_buffer(self):
        sdk = self.sdk()
        cv = types.ModuleType("cv2")
        cv.IMREAD_COLOR = 1
        cv.COLOR_BGR2RGB = 2
        cv.imdecode = Mock(return_value=np.zeros((2, 2, 3), dtype=np.uint8))
        cv.cvtColor = lambda data, _code: data
        frame = Mock()
        frame.get_width.return_value = 2
        frame.get_height.return_value = 2
        frame.get_format.return_value = "MJPG"
        with patch.dict(sys.modules, {"pyorbbecsdk": sdk, "cv2": cv}):
            for raw in (b"test", np.frombuffer(b"test", dtype=np.uint8)):
                frame.get_data.return_value = raw
                result = sources._orbbec_frame_to_image(frame)
                self.assertEqual(result.size, (2, 2))
                self.assertEqual(cv.imdecode.call_args.args[0].dtype, np.uint8)
                self.assertEqual(cv.imdecode.call_args.args[0].shape, (4,))


if __name__ == "__main__":
    unittest.main()
