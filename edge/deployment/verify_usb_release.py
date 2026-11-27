"""Offline QA of the actual ZIP; no network, SDK or hardware calls."""
import argparse
import ast
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        assert z.testzip() is None, "ZIP CRC failed"
        names = z.namelist()
        assert len(set(names)) == len(names)
        for name in names:
            parts = PurePosixPath(name).parts
            assert parts[0] == "termite-edge" and ".." not in parts
            assert "__pycache__" not in parts and "output" not in parts and ".venv" not in parts
            assert not name.endswith((".pyc", ".key", ".env"))
            if name.endswith(".py"):
                ast.parse(z.read(name).decode("utf-8"), filename=name)
        manifest = z.read("termite-edge/SHA256SUMS").decode("utf-8")
        listed = []
        for line in manifest.splitlines():
            expected, relative = line.split("  ", 1)
            full = "termite-edge/" + relative
            assert hashlib.sha256(z.read(full)).hexdigest() == expected, relative
            listed.append(full)
        assert set(listed) | {"termite-edge/SHA256SUMS"} == set(names), "Unmanifested ZIP file"
        ca = z.read("termite-edge/certs/tower-dog-mqtt-ca.crt")
        assert b"BEGIN CERTIFICATE" in ca and b"PRIVATE KEY" not in ca
        for filename in ("config.local_test.json", "config.mqtt.example.json"):
            cfg = json.loads(z.read("termite-edge/" + filename))
            assert "password" not in cfg["mqtt"]
        local = json.loads(z.read("termite-edge/config.local_test.json"))
        assert local["source"]["kind"] == "orbbec" and local["mqtt"]["mode"] == "dry_run"
        assert not local["mqtt"]["host"]
        print(json.dumps({"zip_crc": "PASS", "all_file_hashes": "PASS", "python_syntax": "PASS",
                          "default_local_only": "PASS", "no_private_keys_or_outputs": "PASS",
                          "file_count": len(names), "note": "Hardware and live network not exercised"}, indent=2))


if __name__ == "__main__":
    main()
