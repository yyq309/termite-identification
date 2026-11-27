"""Build the ZIP uploaded to the Web algorithm release page."""

import argparse
import json
import re
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


LIMIT = 256 * 1024 * 1024
TARGETS = {
    "termite": ("termite-follow-v1", ".pt", "termite.pt"),
    "crack": ("crack-edge-v1", ".onnx", "model.onnx"),
}
TERMITE_FIELDS = {
    "model": {
        "confidence": (0, 1), "tile_size": (1, 4096), "tile_overlap": (0, 0.99),
        "nms_iou": (0, 1),
    },
    "confirmation": {
        "hits": (1, 100), "window": (1, 100), "center_tolerance_px": (0, 4096),
        "cooldown_seconds": (0, 86400),
    },
}


def validate_parameters(algorithm, config):
    if not isinstance(config, dict):
        raise ValueError("inference.json must contain an object")
    if algorithm == "crack":
        if config:
            raise ValueError("crack inference.json must be empty until the runtime is available")
        return
    if config.keys() != TERMITE_FIELDS.keys():
        raise ValueError("provide both model and confirmation parameters")
    for section, fields in TERMITE_FIELDS.items():
        values = config[section]
        if not isinstance(values, dict) or values.keys() != fields.keys():
            raise ValueError(f"provide a complete {section} snapshot")
        for name, (minimum, maximum) in fields.items():
            allowed = (int,) if name in {"tile_size", "hits", "window"} else (int, float)
            if type(values[name]) not in allowed or not minimum <= values[name] <= maximum:
                raise ValueError(f"invalid {section}.{name}, expected {minimum}–{maximum}")
            if name == "confidence" and values[name] == 0:
                raise ValueError("model.confidence must be greater than zero")
    if config["confirmation"]["hits"] > config["confirmation"]["window"]:
        raise ValueError("confirmation.hits must not exceed confirmation.window")


def build_release(algorithm, version, model, inference, output):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", version):
        raise ValueError("invalid release version")
    if algorithm == "termite" and version.lower() == "baseline":
        raise ValueError("baseline is reserved for the built-in termite model")
    runtime, suffix, name = TARGETS[algorithm]
    if not model.is_file() or model.suffix.lower() != suffix or not model.stat().st_size:
        raise ValueError(f"model must be a nonempty {suffix} file")
    if inference is None and algorithm == "termite":
        raise ValueError("--inference is required for termite releases")
    if inference is not None and inference.stat().st_size > 64 * 1024:
        raise ValueError("inference.json exceeds 64 KiB")
    config = json.loads(inference.read_text(encoding="utf-8-sig")) if inference else {}
    validate_parameters(algorithm, config)
    manifest = json.dumps({
        "schemaVersion": 1,
        "algorithm": algorithm,
        "version": version,
        "runtime": runtime,
    }).encode()
    parameters = json.dumps(config, ensure_ascii=False, allow_nan=False).encode()
    if len(parameters) > 64 * 1024:
        raise ValueError("inference.json exceeds 64 KiB")
    if model.stat().st_size + len(manifest) + len(parameters) > LIMIT:
        raise ValueError("uncompressed package exceeds 256 MiB")
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        temporary = Path(stage) / "release.zip"
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as package:
            package.writestr("manifest.json", manifest)
            package.writestr("inference.json", parameters)
            package.write(model, name, compress_type=ZIP_STORED)
        if temporary.stat().st_size > LIMIT:
            raise ValueError("ZIP exceeds 256 MiB")
        # Link the completed file into place without overwriting an existing release.
        output.hardlink_to(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=TARGETS, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inference", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(f"{args.algorithm}-{args.version}.zip")
    try:
        build_release(args.algorithm, args.version, args.model, args.inference, output)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(output.resolve())


if __name__ == "__main__":
    main()
