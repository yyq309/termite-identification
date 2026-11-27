"""Publish an allowlisted edge source snapshot, replacing operational identifiers.

The input directory is an operator's private workspace. Never archive it wholesale.
Run from the repository root with --source /path/to/white-ant-edge-source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = (
    "requirements.txt", "config.example.json", "termite-edge.service.example",
    "evaluate_videos.py", "compare_gates.py", "audit_reviewed_overlap.py",
    "prepare_grass_annotation_pack.py", "finalize_grass_annotations.py",
    "evaluate_reviewed_grass.py", "grass_annotation_viewer.html",
)
DEPLOY_FILES = (
    "build_model_release.py", "termite-inference.example.json", "verify_usb_release.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--redactions", type=Path, required=True,
                        help="Private JSON string replacement map; never commit this file")
    args = parser.parse_args()
    replacements = json.loads(args.redactions.read_text(encoding="utf-8"))
    if not isinstance(replacements, dict) or not all(
        isinstance(k, str) and k and isinstance(v, str) for k, v in replacements.items()
    ):
        raise ValueError("--redactions must contain a string-to-string object")
    source = args.source.resolve()
    files = [source / rel for rel in ROOT_FILES]
    files += sorted((source / "termite_edge").glob("*.py"))
    files += sorted((source / "tests").glob("*.py"))
    files += [source / "deployment" / rel for rel in DEPLOY_FILES]
    for folder, pattern in (("tools", "*.py"), ("tests", "*.py"), ("docs", "*.md")):
        files += sorted((source / "deployment/usb_template" / folder).glob(pattern))
    files += [source / "deployment/usb_template" / rel
              for rel in ("config.local_test.json", "config.mqtt.example.json",
                          "START_HERE.txt", "部署操作说明.md")]
    records = []
    for original in files:
        if not original.is_file():
            raise FileNotFoundError(original)
        rel = original.relative_to(source).as_posix()
        if rel.endswith("docs/云端协议核对记录.md"):
            continue  # deployment inventory is not needed in a public algorithm archive
        target = ROOT / "edge" / rel
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite a previously archived source: {target}")
        text = original.read_text(encoding="utf-8-sig")
        for before, after in replacements.items():
            text = text.replace(before, after)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = text.encode("utf-8")
        target.write_bytes(data)
        records.append({"path": "edge/" + rel,
                        "source_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
                        "published_sha256": hashlib.sha256(data).hexdigest()})
    manifest = ROOT / "edge/SOURCE_MANIFEST.json"
    manifest.write_text(json.dumps({"snapshot_date": "2026-11-27",
                                   "operational_identifiers": "replaced with placeholders; not a live deployment package",
                                   "files": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Archived {len(records)} allowlisted source files, no evidence or credentials.")


if __name__ == "__main__":
    main()
