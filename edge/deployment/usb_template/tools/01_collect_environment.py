"""Collect environment only: no installs, passwords, camera access or cloud messages."""
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from common import ROOT, new_run, write_json


def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=8)
        return {"exit_code": p.returncode, "stdout": p.stdout[-10000:], "stderr": p.stderr[-3000:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def main():
    report = {"time": datetime.now().astimezone().isoformat(), "system": platform.platform(),
              "architecture": platform.machine(), "python": sys.version,
              "python_executable": sys.executable, "package_root": str(ROOT),
              "free_disk_gib": round(shutil.disk_usage(ROOT).free / 1024 ** 3, 2)}
    release = Path("/etc/nv_tegra_release")
    report["nv_tegra_release"] = release.read_text(errors="replace") if release.is_file() else "not found"
    report["packages"] = {}
    for name in ("torch", "torchvision", "ultralytics", "numpy", "Pillow", "opencv-python",
                 "opencv-python-headless", "paho-mqtt", "pyorbbecsdk2", "pyorbbecsdk"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = "not installed as a Python distribution"
    if platform.system() == "Linux":
        report["jetpack_package"] = command(["dpkg-query", "-W", "nvidia-jetpack"])
        report["usb_topology"] = command(["lsusb", "-t"])
    code = "import torch; print('torch=',torch.__version__); print('cuda_runtime=',torch.version.cuda); print('cuda_available=',torch.cuda.is_available()); print('device_count=',torch.cuda.device_count())"
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           errors="replace", timeout=40)
        report["torch_probe"] = {"exit_code": p.returncode, "stdout": p.stdout, "stderr": p.stderr[-5000:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["torch_probe"] = {"error": str(exc)}
    folder = new_run("environment")
    write_json(folder / "environment.json", report)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (folder / "environment.txt").write_text(text, encoding="utf-8")
    print(text)
    print("\nSend back this report (review local paths first):", folder / "environment.json")
    print("No packages installed; no camera opened; no MQTT sent.")


if __name__ == "__main__":
    main()
