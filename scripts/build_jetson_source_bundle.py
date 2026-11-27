"""Assemble an offline directory; never contacts a broker or device."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ca", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new directory")
    if not args.ca.is_file():
        parser.error("provide your deployment's public MQTT CA certificate")
    weight = ROOT / "models/candidates/termite_detect_round05_new_scenes.pt"
    entry = next(item for item in json.loads((ROOT / "models/MODEL_MANIFEST.json").read_text())["models"]
                 if item["path"] == weight.relative_to(ROOT).as_posix())
    if weight.stat().st_size != entry["bytes"] or hashlib.sha256(weight.read_bytes()).hexdigest() != entry["sha256"]:
        parser.error("model is missing or a Git LFS pointer; run git lfs pull")
    shutil.copytree(ROOT / "edge/deployment/usb_template", args.output,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "edge/termite_edge", args.output / "termite_edge",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "edge/tests", args.output / "tests", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("evaluate_reviewed_grass.py", "finalize_grass_annotations.py"):
        shutil.copy2(ROOT / "edge" / name, args.output / name)
    (args.output / "deployment").mkdir()
    shutil.copy2(ROOT / "edge/deployment/termite-inference.example.json",
                 args.output / "deployment/termite-inference.example.json")
    (args.output / "models").mkdir()
    (args.output / "certs").mkdir()
    shutil.copy2(weight, args.output / "models/termite.pt")
    shutil.copy2(args.ca, args.output / "certs/tower-dog-mqtt-ca.crt")
    shutil.copy2(ROOT / "edge/requirements.txt", args.output / "requirements.reference.txt")
    files = sorted(p for p in args.output.rglob("*") if p.is_file())
    (args.output / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(args.output).as_posix()}\n"
        for p in files), encoding="utf-8")
    print(f"Assembled {len(files)} files. Operational settings remain placeholders; do not start live alarms.")


if __name__ == "__main__":
    main()
