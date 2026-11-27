"""Install Jetson boot services for real follow-triggered termite alarms."""
from __future__ import annotations

import argparse
import getpass
import json
import os
import platform
import re
import stat
import subprocess
import sys
import warnings
from pathlib import Path

from common import ROOT, check_files
from cloud_common import validate_cloud_policy


FOLLOW = "termite-follow.service"
RTK = "termite-follow-rtk.service"
UNIT_DIR = Path("/etc/systemd/system")
CREDENTIAL_DIR = Path("/etc/termite-follow")
SECRET_IDS = ("mqtt_password", "https_password")
MARKER = "# Installed by termite-edge; managed follow service.\n"
TERMITE_PROCESSES = {
    "02_check_camera.py", "03_check_model.py", "04_run_local_test.py",
    "06_run_live_mqtt.py", "08_run_follow_auto.py",
}


def systemctl(*args, capture=False):
    result = subprocess.run(["systemctl", *args], check=True, text=True,
                            stdout=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else None


def unit_path_argument(path: Path) -> str:
    value = str(path)
    if not re.fullmatch(r"/[A-Za-z0-9_.@/-]+", value) or ".." in path.parts:
        raise ValueError(f"Use a simple absolute Linux path without spaces or shell characters: {path}")
    return value


def render_units(root: Path, user: str, *, ros_setup: Path | None, domain: int,
                 rmw: str | None = None, localhost_only: str | None = None) -> dict[str, str]:
    home = unit_path_argument(root)
    if not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", user) or user == "root":
        raise ValueError("Provide a normal Jetson Linux user")
    if type(domain) is not int or not 0 <= domain <= 232:
        raise ValueError("ROS domain must be 0-232")
    if rmw and not re.fullmatch(r"[a-z0-9_]+", rmw):
        raise ValueError("Invalid RMW implementation name")
    if localhost_only not in (None, "0", "1"):
        raise ValueError("ROS_LOCALHOST_ONLY must be 0 or 1")
    rtk_deps = f"Wants={RTK}\nAfter={RTK}\n" if ros_setup is not None else ""
    units = {FOLLOW: (
        MARKER
        + "[Unit]\nDescription=Jetson termite recognition during active person follow\n"
        + "Wants=network-online.target\nAfter=network-online.target\n"
        + rtk_deps
        + "\n[Service]\nType=exec\n"
        + f"User={user}\nWorkingDirectory={home}\n"
        + "UMask=0077\nNoNewPrivileges=yes\nEnvironment=PYTHONUNBUFFERED=1\n"
        + "".join(f"LoadCredential={name}:{CREDENTIAL_DIR / name}\n" for name in SECRET_IDS)
        + f"ExecStart={home}/.venv/bin/python {home}/tools/08_run_follow_auto.py --service\n"
        + "Restart=on-failure\nRestartSec=5\nTimeoutStopSec=20\n"
        + "\n[Install]\nWantedBy=multi-user.target\n"
    )}
    if ros_setup is not None:
        setup = unit_path_argument(ros_setup)
        ros_env = f"Environment=ROS_DOMAIN_ID={domain}\n"
        if rmw:
            ros_env += f"Environment=RMW_IMPLEMENTATION={rmw}\n"
        if localhost_only is not None:
            ros_env += f"Environment=ROS_LOCALHOST_ONLY={localhost_only}\n"
        units[RTK] = (
            MARKER
            + "[Unit]\nDescription=Jetson termite RTK position subscriber only\n"
            + f"PartOf={FOLLOW}\n"
            + "\n[Service]\nType=exec\n"
            + f"User={user}\nWorkingDirectory={home}\n"
            + "UMask=0077\nNoNewPrivileges=yes\nEnvironment=PYTHONUNBUFFERED=1\n"
            + ros_env
            + f'ExecStart=/bin/bash -c "source {setup} && exec /usr/bin/python3 {home}/tools/07_rtk_bridge.py"\n'
            + "Restart=on-failure\nRestartSec=5\nTimeoutStopSec=10\n"
        )
    return units


def check_owned(path: Path, *, is_dir: bool, mode: int) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    is_expected_type = (stat.S_ISDIR if is_dir else stat.S_ISREG)(info.st_mode)
    if (not is_expected_type or info.st_uid != 0 or info.st_gid != 0
            or stat.S_IMODE(info.st_mode) != mode or (not is_dir and info.st_nlink != 1)):
        raise RuntimeError(f"Refusing to use unexpected owner, mode or file type: {path}")
    return True


def write_new(path: Path, data: bytes, mode: int) -> None:
    # O_EXCL also refuses a symlink or a concurrent install at this name.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, "wb") as handle:
        os.fchmod(handle.fileno(), mode)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def prompt_password(label: str) -> bytes:
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        value = getpass.getpass(f"{label}: ")
        again = getpass.getpass(f"Confirm {label}: ")
    if value != again:
        raise ValueError(f"{label} entries did not match")
    if not value or any(ch in value for ch in "\x00\r\n") or len(value.encode()) > 4096:
        raise ValueError(f"{label} is empty, contains line breaks, or is too long")
    return value.encode()


def other_termite_processes(root: Path, managed_pids: set[int], with_rtk: bool) -> set[str]:
    """Inspect local processes only; do not print command lines or stop anything."""
    names = TERMITE_PROCESSES | ({"07_rtk_bridge.py"} if with_rtk else set())
    conflicts = set()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal() or int(proc.name) in managed_pids:
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if b"termite_edge.service" in args and b"-m" in args and (
                    (proc / "cwd").resolve(strict=True) == root):
                conflicts.add("termite_edge.service")
            for arg in args[1:]:
                candidate = Path(os.fsdecode(arg))
                if candidate.name not in names:
                    continue
                if not candidate.is_absolute():
                    candidate = (proc / "cwd").resolve(strict=True) / candidate
                if candidate.resolve() == root / "tools" / candidate.name:
                    conflicts.add(candidate.name)
        except (OSError, ValueError):
            # Process disappeared or no longer has a readable cwd.
            continue
    return conflicts


def preflight_units(units: dict[str, str]) -> set[int]:
    pids = set()
    # systemd v249 treats no matches for a filtered list-unit-files as an
    # error. List installed service units once, then match exact names here.
    registered = systemctl("list-unit-files", "--type=service", "--no-legend",
                           "--no-pager", capture=True)
    for name, body in units.items():
        path = UNIT_DIR / name
        exists = check_owned(path, is_dir=False, mode=0o644)
        running = systemctl("list-units", "--all", "--plain", "--no-legend", "--no-pager",
                            name, capture=True)
        if any(line.split()[:1] == [name] for line in (registered + "\n" + running).splitlines()):
            loaded = systemctl("show", "--property=FragmentPath", "--value", name, capture=True)
            if not exists or loaded != str(path):
                raise RuntimeError(f"Another unit already uses the name {name}")
        if exists:
            if path.read_text(encoding="utf-8") != body:
                raise RuntimeError(f"Refusing to overwrite existing unit: {path}")
            main_pid = systemctl("show", "--property=MainPID", "--value", name, capture=True)
            if main_pid and main_pid.isdecimal() and int(main_pid) > 0:
                pids.add(int(main_pid))
    return pids


def install(args) -> None:
    if platform.system() != "Linux" or platform.machine().lower() not in {"aarch64", "arm64"}:
        raise RuntimeError("Run the installer on the Linux ARM64 Jetson")
    if os.geteuid() != 0 or not Path("/run/systemd/system").is_dir():
        raise RuntimeError("Run this installer under sudo on a systemd Jetson")
    import pwd

    user = args.user or os.environ.get("SUDO_USER")
    if not user:
        raise ValueError("Run with sudo from the Jetson user or specify --user jetson")
    account = pwd.getpwnam(user)
    if account.pw_uid < 1000 or account.pw_uid == 65534:
        raise ValueError("The service must run as an ordinary non-system Jetson user")
    root = ROOT.resolve()
    if root.stat().st_uid != account.pw_uid:
        raise ValueError("The specified service user must own the installed termite-edge directory")
    check_files()
    for path in (root / ".venv/bin/python", root / "config.mqtt.json"):
        if not path.is_file():
            raise FileNotFoundError(f"Required for service: {path}")
    cfg = json.loads((root / "config.mqtt.json").read_text(encoding="utf-8"))
    validate_cloud_policy(cfg)
    if cfg["source"].get("serial_number") != "GEMINI335_SERIAL":
        raise ValueError("Expected Gemini335 GEMINI335_SERIAL in config.mqtt.json")
    ros_setup = None if args.external_rtk else args.ros_setup.resolve()
    if ros_setup is not None and not ros_setup.is_file():
        raise FileNotFoundError(f"ROS setup not found: {ros_setup}")
    units = render_units(root, user, ros_setup=ros_setup, domain=args.ros_domain_id,
                         rmw=args.rmw_implementation, localhost_only=args.ros_localhost_only)
    pids = preflight_units(units)
    conflicts = other_termite_processes(root, pids, with_rtk=ros_setup is not None)
    if conflicts:
        raise RuntimeError("Stop these manual termite programs before installing: "
                           + ", ".join(sorted(conflicts)))
    credential_dir_exists = check_owned(CREDENTIAL_DIR, is_dir=True, mode=0o700)
    existing = {name for name in SECRET_IDS
                if credential_dir_exists and check_owned(CREDENTIAL_DIR / name, is_dir=False, mode=0o600)}
    for name in existing:
        if not 1 <= (CREDENTIAL_DIR / name).stat().st_size <= 4096:
            raise RuntimeError(f"Existing credential has an invalid size: {name}")
    labels = {"mqtt_password": "Existing DOG-EXAMPLE-01 MQTT password",
              "https_password": "Separate DOG-EXAMPLE-01 HTTPS upload password"}
    new_secrets = {name: prompt_password(labels[name]) for name in SECRET_IDS if name not in existing}
    if not credential_dir_exists:
        CREDENTIAL_DIR.mkdir(mode=0o700)
    for name, secret in new_secrets.items():
        write_new(CREDENTIAL_DIR / name, secret, 0o600)
    del new_secrets
    for name, body in units.items():
        path = UNIT_DIR / name
        if not path.exists():
            write_new(path, body.encode(), 0o644)
    systemctl("daemon-reload")
    systemctl("enable", FOLLOW)
    if args.start:
        systemctl("start", FOLLOW)
        print("Started. This service can send real alerts during actual FOLLOWING.")
    else:
        print(f"Enabled for boot; not started by this command. To start now: sudo systemctl start {FOLLOW}")
    print(f"View status: systemctl status {FOLLOW} --no-pager")
    print(f"View logs: sudo journalctl -u {FOLLOW} -f")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", help="Existing ordinary account; defaults to SUDO_USER")
    parser.add_argument("--start", action="store_true",
                        help="Also start now; this enables real alarm sending during follow")
    parser.add_argument("--external-rtk", action="store_true",
                        help="Do not install an RTK subscriber; keep your existing bridge")
    parser.add_argument("--ros-setup", type=Path, default=Path("/opt/ros/humble/setup.bash"))
    parser.add_argument("--ros-domain-id", type=int, default=0)
    parser.add_argument("--rmw-implementation")
    parser.add_argument("--ros-localhost-only", choices=("0", "1"))
    args = parser.parse_args()
    try:
        install(args)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError,
            getpass.GetPassWarning) as exc:
        parser.exit(1, f"Not completed: {exc}\n")
    except (KeyboardInterrupt, EOFError):
        parser.exit(1, "Installation input interrupted.\n")


if __name__ == "__main__":
    main()
