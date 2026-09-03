from __future__ import annotations

"""Build category-level false-positive reports from a negative-pool scan CSV."""

import argparse
from collections import defaultdict
from pathlib import Path

from common import read_rows, write_rows


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        value = row.get(key, "")
        return default if value == "" else float(value)
    except ValueError:
        return default


def _int(row: dict[str, str], key: str, default: int = 0) -> int:
    try:
        value = row.get(key, "")
        return default if value == "" else int(float(value))
    except ValueError:
        return default


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = read_rows(args.predictions)
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("negative_category", "unknown"), row.get("source_dataset", "unknown"))].append(row)

    report_rows = []
    total_images = 0
    total_fp_images = 0
    total_boxes = 0
    for (category, source), items in sorted(grouped.items()):
        n = len(items)
        fp_images = sum(1 for r in items if _int(r, "detector_box_count") > 0)
        boxes = sum(_int(r, "detector_box_count") for r in items)
        confs = [_float(r, "detector_max_conf") for r in items]
        cls_probs = [_float(r, "classifier_max_termite_prob", -1.0) for r in items if r.get("classifier_max_termite_prob", "") != ""]
        report_rows.append(
            {
                "negative_category": category,
                "source_dataset": source,
                "num_images": n,
                "fp_images": fp_images,
                "fp_boxes": boxes,
                "false_alarm_rate": f"{fp_images / n:.6f}" if n else "0",
                "false_positives_per_image": f"{boxes / n:.6f}" if n else "0",
                "mean_detector_max_conf": f"{sum(confs) / len(confs):.6f}" if confs else "0",
                "max_detector_conf": f"{max(confs):.6f}" if confs else "0",
                "mean_classifier_termite_prob": f"{sum(cls_probs) / len(cls_probs):.6f}" if cls_probs else "",
                "max_classifier_termite_prob": f"{max(cls_probs):.6f}" if cls_probs else "",
            }
        )
        total_images += n
        total_fp_images += fp_images
        total_boxes += boxes

    report_rows.insert(
        0,
        {
            "negative_category": "ALL",
            "source_dataset": "ALL",
            "num_images": total_images,
            "fp_images": total_fp_images,
            "fp_boxes": total_boxes,
            "false_alarm_rate": f"{total_fp_images / total_images:.6f}" if total_images else "0",
            "false_positives_per_image": f"{total_boxes / total_images:.6f}" if total_images else "0",
            "mean_detector_max_conf": "",
            "max_detector_conf": "",
            "mean_classifier_termite_prob": "",
            "max_classifier_termite_prob": "",
        },
    )

    fields = [
        "negative_category",
        "source_dataset",
        "num_images",
        "fp_images",
        "fp_boxes",
        "false_alarm_rate",
        "false_positives_per_image",
        "mean_detector_max_conf",
        "max_detector_conf",
        "mean_classifier_termite_prob",
        "max_classifier_termite_prob",
    ]
    write_rows(args.out, report_rows, fields)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
