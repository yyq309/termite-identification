"""Train the static-photo Round08 candidate, starting from unchanged V7."""

import argparse
from pathlib import Path

from prepare_round06 import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "weights", "project"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    data = args.data.resolve(strict=True)
    weights = args.weights.resolve(strict=True)
    project = args.project.resolve()
    if sha(weights) != "434967858ab516e66cc2b8a7f89fee3125461df60edc43398b691a6d0a98078f":
        raise ValueError("Expected archived V7 starting weights")
    name = "round08_robot_dog_static"
    if (project/name).exists():
        raise FileExistsError("New experiment required")

    from ultralytics import YOLO

    result = YOLO(str(weights)).train(
        data=str(data), project=str(project), name=name, device=args.device,
        epochs=8, patience=5, batch=12, workers=0, amp=False, imgsz=640,
        optimizer="AdamW", lr0=.00012, lrf=.15, cos_lr=True, freeze=4,
        warmup_epochs=1.0, warmup_bias_lr=0.0,
        mosaic=.05, close_mosaic=3, scale=.12, translate=.04, degrees=5,
        hsv_h=.012, hsv_s=.25, hsv_v=.25, fliplr=.5, flipud=.2,
        seed=44, deterministic=True, plots=True,
    )
    best = Path(result.save_dir)/"weights"/"best.pt"
    if not best.is_file():
        raise RuntimeError("Round08 did not produce best.pt")
    print(f"ROUND08_TRAIN_COMPLETE {best}",flush=True)


if __name__ == "__main__":
    main()
