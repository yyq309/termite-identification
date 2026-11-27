"""Write model checksums for the intentionally published candidates only."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = (
    ("termite_detect_round05_new_scenes.pt", "current_field_candidate"),
    ("termite_detect_round04_field_pilot.pt", "field_baseline"),
    ("termite_detect_hardneg_openneg_round03.pt", "historical_comparison"),
)


def main():
    models = []
    for filename, role in CANDIDATES:
        path = ROOT / "models/candidates" / filename
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for data in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(data)
        models.append({"path": path.relative_to(ROOT).as_posix(), "role": role,
                       "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    target = ROOT / "models/MODEL_MANIFEST.json"
    target.write_text(json.dumps({"snapshot_date": "2026-11-27", "storage": "Git LFS",
                                  "models": models}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(models)} model checksums")


if __name__ == "__main__":
    main()
