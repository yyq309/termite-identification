"""Verify LFS downloads without unpickling PyTorch model objects."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "models/MODEL_MANIFEST.json").read_text(encoding="utf-8"))
    for entry in manifest["models"]:
        path = ROOT / entry["path"]
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as file:
            for data in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(data)
                size += len(data)
        if size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
            raise SystemExit(f"FAIL: {entry['path']}; run git lfs pull and recheck")
        print(f"PASS: {entry['path']} ({size} bytes)")


if __name__ == "__main__":
    main()
