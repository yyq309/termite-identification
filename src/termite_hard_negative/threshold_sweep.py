from __future__ import annotations

"""Sweep detector/classifier thresholds from a negative-pool predictions CSV."""

import argparse
from pathlib import Path

from common import read_rows, write_rows


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        value = row.get(key, "")
        return default if value == "" else float(value)
    except ValueError:
        return default


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--det-thresholds", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.45, 0.55, 0.65, 0.75])
    ap.add_argument("--cls-thresholds", type=float, nargs="+", default=[-1.0, 0.30, 0.50, 0.70, 0.85])
    args = ap.parse_args()

    rows = read_rows(args.predictions)
    if not rows:
        raise SystemExit(f"No rows in {args.predictions}")

    out_rows = []
    for det_thr in args.det_thresholds:
        for cls_thr in args.cls_thresholds:
            fired_images = 0
            for row in rows:
                det_ok = _float(row, "detector_max_conf") >= det_thr and int(float(row.get("detector_box_count", "0") or 0)) > 0
                cls_value = row.get("classifier_max_termite_prob", "")
                cls_ok = True if cls_thr < 0 or cls_value == "" else _float(row, "classifier_max_termite_prob") >= cls_thr
                fired_images += int(det_ok and cls_ok)
            out_rows.append(
                {
                    "det_threshold": f"{det_thr:.3f}",
                    "classifier_threshold": "off" if cls_thr < 0 else f"{cls_thr:.3f}",
                    "num_images": len(rows),
                    "fp_images": fired_images,
                    "false_alarm_rate": f"{fired_images / len(rows):.6f}",
                }
            )

    write_rows(args.out, out_rows, ["det_threshold", "classifier_threshold", "num_images", "fp_images", "false_alarm_rate"])
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
