"""Offline tests: no system units, credentials or camera are touched."""
import importlib.util
from pathlib import Path, PurePosixPath
import sys
import unittest
from unittest.mock import patch


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location(
    "test_termite_follow_installer", TOOLS / "09_install_follow_service.py",
)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class InstallerTests(unittest.TestCase):
    root = PurePosixPath("/home/jetson/Desktop/termite-edge")
    ros_setup = PurePosixPath("/opt/ros/humble/setup.bash")

    def test_boot_units_and_credentials(self):
        units = installer.render_units(self.root, "jetson", ros_setup=self.ros_setup,
                                       domain=5, rmw="rmw_cyclonedds_cpp", localhost_only="0")
        follow, rtk = units[installer.FOLLOW], units[installer.RTK]
        self.assertIn("User=jetson", follow)
        self.assertIn("tools/08_run_follow_auto.py --service", follow)
        self.assertIn("LoadCredential=mqtt_password:", follow)
        self.assertIn("LoadCredential=https_password:", follow)
        self.assertNotIn("SetCredential=", follow)
        self.assertIn(f"Wants={installer.RTK}", follow)
        self.assertIn("WantedBy=multi-user.target", follow)
        self.assertIn(f"PartOf={installer.FOLLOW}", rtk)
        self.assertIn("ROS_DOMAIN_ID=5", rtk)
        self.assertIn("RMW_IMPLEMENTATION=rmw_cyclonedds_cpp", rtk)
        self.assertIn("ROS_LOCALHOST_ONLY=0", rtk)
        self.assertIn("source /opt/ros/humble/setup.bash", rtk)
        self.assertIn("exec /usr/bin/python3", rtk)
        self.assertIn("tools/07_rtk_bridge.py", rtk)
        self.assertNotIn("ros2 launch", rtk)
        self.assertNotIn("LoadCredential=", rtk)

    def test_external_rtk_does_not_create_second_bridge(self):
        units = installer.render_units(self.root, "jetson", ros_setup=None, domain=0)
        self.assertEqual(set(units), {installer.FOLLOW})
        self.assertNotIn(installer.RTK, units[installer.FOLLOW])

    def test_refuses_root_and_unit_or_shell_injection(self):
        for root, user, rmw in (
            (self.root, "root", None),
            (self.root, "jetson\nUser=root", None),
            (PurePosixPath("/home/jetson/%n"), "jetson", None),
            (PurePosixPath("/home/jetson/$(id)"), "jetson", None),
            (self.root, "jetson", "rmw;id"),
        ):
            with self.subTest(root=root, user=user, rmw=rmw), self.assertRaises(ValueError):
                installer.render_units(root, user, ros_setup=self.ros_setup, domain=0, rmw=rmw)

    def test_existing_unrelated_service_is_never_replaced(self):
        with patch.object(installer, "check_owned", return_value=False), patch.object(
            installer, "systemctl",
            side_effect=[f"{installer.FOLLOW} enabled", "", f"/usr/lib/systemd/system/{installer.FOLLOW}"],
        ):
            with self.assertRaisesRegex(RuntimeError, "already uses the name"):
                installer.preflight_units({installer.FOLLOW: "new content"})

    def test_new_service_preflight_tolerates_empty_systemd_listings(self):
        with patch.object(installer, "check_owned", return_value=False), patch.object(
            installer, "systemctl", return_value="",
        ) as ctl:
            self.assertEqual(installer.preflight_units({installer.FOLLOW: "unit"}), set())
            ctl.assert_any_call("list-unit-files", "--type=service", "--no-legend",
                                "--no-pager", capture=True)

    def test_hidden_input_requires_confirmation_and_keeps_password_exact(self):
        with patch.object(installer.getpass, "getpass", side_effect=[" value!% ", " value!% "]):
            self.assertEqual(installer.prompt_password("Password"), b" value!% ")
        with patch.object(installer.getpass, "getpass", side_effect=["first", "second"]):
            with self.assertRaisesRegex(ValueError, "did not match"):
                installer.prompt_password("Password")
        with patch.object(installer.getpass, "getpass", side_effect=["x\ny", "x\ny"]):
            with self.assertRaisesRegex(ValueError, "line breaks"):
                installer.prompt_password("Password")


if __name__ == "__main__":
    unittest.main()
