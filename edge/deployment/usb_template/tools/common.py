from __future__ import annotations

import hashlib
import importlib
import json
import platform
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL_SHA256 = "434967858ab516e66cc2b8a7f89fee3125461df60edc43398b691a6d0a98078f"
MIN_FREE_BYTES = 1024 ** 3


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(root: Path = ROOT) -> list[str]:
    problems = []
    root = root.resolve()
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            expected, relative = line.split("  ", 1)
            target = (root / relative).resolve()
            target.relative_to(root)
            if not target.is_file() or sha256(target) != expected.lower():
                problems.append(relative)
        except (ValueError, OSError):
            problems.append(line)
    return problems


def check_policy(cfg: dict) -> None:
    if cfg.get("mqtt", {}).get("mode") != "dry_run":
        raise ValueError("Local test tools require mqtt.mode=dry_run; no cloud alarms allowed")
    if cfg.get("source", {}).get("kind") != "orbbec":
        raise ValueError("Local test configuration must use source.kind=orbbec")
    if str(cfg.get("model", {}).get("device")) != "0":
        raise ValueError("Local Jetson test requires model.device=0; no silent CPU fallback")
    if cfg.get("mqtt", {}).get("host"):
        raise ValueError("Local test configuration must not contain a Broker host")


def check_files() -> dict:
    problems = verify_manifest()
    if problems:
        raise ValueError("Package integrity check failed: " + ", ".join(problems))
    cfg = json.loads((ROOT / "config.local_test.json").read_text(encoding="utf-8"))
    check_policy(cfg)
    weights = (ROOT / cfg["model"]["weights"]).resolve()
    weights.relative_to(ROOT.resolve())
    if sha256(weights) != MODEL_SHA256:
        raise ValueError("Candidate model SHA256 does not match delivery record")
    return cfg


def check_space() -> None:
    free = shutil.disk_usage(ROOT).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError("Less than 1 GiB free; free space manually before testing. Nothing deleted.")


def check_runtime() -> None:
    if platform.system() != "Linux" or platform.machine().lower() not in ("aarch64", "arm64"):
        raise RuntimeError("Run the hardware tests on the Linux ARM64 Jetson, not this Windows PC")
    failed = []
    for module in ("torch", "torchvision", "ultralytics", "PIL", "numpy", "cv2",
                   "pyorbbecsdk", "paho.mqtt.client"):
        try:
            importlib.import_module(module)
        except Exception as exc:
            failed.append(f"{module}: {type(exc).__name__}: {exc}")
    if failed:
        raise RuntimeError("Runtime dependencies are not ready:\n" + "\n".join(failed))
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable. Stop here; do not substitute CPU as a passed Jetson test.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    check_space()


def new_run(kind: str) -> Path:
    path = ROOT / "output" / kind / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
