import hashlib
import tempfile
import unittest
from pathlib import Path

from tools.common import check_policy, verify_manifest


class DeploymentTests(unittest.TestCase):
    def valid(self):
        return {"mqtt": {"mode": "dry_run", "host": ""},
                "source": {"kind": "orbbec"}, "model": {"device": "0"}}

    def test_local_policy(self):
        check_policy(self.valid())

    def test_mqtt_rejected(self):
        cfg = self.valid()
        cfg["mqtt"]["mode"] = "mqtt"
        with self.assertRaises(ValueError):
            check_policy(cfg)

    def test_cpu_and_replay_rejected(self):
        cfg = self.valid()
        cfg["model"]["device"] = "cpu"
        with self.assertRaises(ValueError):
            check_policy(cfg)
        cfg = self.valid()
        cfg["source"]["kind"] = "directory"
        with self.assertRaises(ValueError):
            check_policy(cfg)

    def test_manifest_detects_change_and_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "file.txt").write_bytes(b"hello")
            digest = hashlib.sha256(b"hello").hexdigest()
            (root / "SHA256SUMS").write_text(digest + "  file.txt\n", encoding="utf-8")
            self.assertEqual(verify_manifest(root), [])
            (root / "file.txt").write_bytes(b"changed")
            self.assertEqual(verify_manifest(root), ["file.txt"])
            (root / "SHA256SUMS").write_text(digest + "  ../escape.txt\n", encoding="utf-8")
            self.assertEqual(len(verify_manifest(root)), 1)


if __name__ == "__main__":
    unittest.main()
