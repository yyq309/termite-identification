"""Conservative Round07 fine-tune; inputs must be assembled by prepare_round06."""

import argparse
import hashlib
from pathlib import Path


BASELINE_SHA256 = "434967858ab516e66cc2b8a7f89fee3125461df60edc43398b691a6d0a98078f"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "weights", "project"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    data = args.data.resolve(strict=True)
    baseline = args.weights.resolve(strict=True)
    project = args.project.resolve()
    if hashlib.sha256(baseline.read_bytes()).hexdigest() != BASELINE_SHA256:
        raise ValueError("Round07 must start from the known V7 baseline (.pt)")
    name = "round07_highmount_replay"
    if (project/name).exists():
        raise FileExistsError("Refusing to reuse an existing experiment")

    from ultralytics import YOLO

    results = YOLO(str(baseline)).train(
        data=str(data), project=str(project), name=name, device=args.device,
        epochs=8, patience=5, batch=20, workers=0, amp=False, imgsz=640,
        optimizer="AdamW", lr0=0.00008, lrf=0.10, cos_lr=True,
        warmup_epochs=1.0, warmup_bias_lr=0.0, freeze=8,
        mosaic=0.05, close_mosaic=3, scale=0.15, translate=0.04, degrees=4,
        hsv_h=0.010, hsv_s=0.25, hsv_v=0.25, fliplr=0.5, flipud=0.2,
        seed=44, deterministic=True, plots=True,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        raise RuntimeError("Training did not produce a best checkpoint")
    print(f"ROUND07_TRAIN_COMPLETE {best}", flush=True)


if __name__ == "__main__":
    main()
