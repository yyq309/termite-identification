"""Download signed termite releases and activate them between follow sessions."""
from __future__ import annotations

import base64
import copy
import errno
import hashlib
import http.client
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, build_opener

from .evidence import NoRedirect, validate_upload_origin


LOG = logging.getLogger(__name__)
LIMIT = 256 * 1024 * 1024
JSON_LIMIT = 64 * 1024
CHUNK_SIZE = 1024 * 1024
RUNTIME = "termite-follow-v1"
BASELINE = "baseline"
ID_PATTERN = r"[0-9a-f]{32}"
VERSION_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"
FIELDS = {
    "model": {"confidence": (0, 1), "tile_size": (1, 4096), "tile_overlap": (0, 0.99),
              "nms_iou": (0, 1)},
    "confirmation": {"hits": (1, 100), "window": (1, 100), "center_tolerance_px": (0, 4096),
                     "cooldown_seconds": (0, 86400)},
}


def read_object(content: bytes) -> dict:
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON fields")
        return result

    if len(content) > JSON_LIMIT:
        raise ValueError("JSON is too large")
    value = json.loads(content.decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def file_object(path: Path) -> dict:
    with path.open("rb") as handle:
        return read_object(handle.read(JSON_LIMIT + 1))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def sync_directory(path: Path) -> None:
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def write_state(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(json.dumps(value, allow_nan=False).encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            temporary.replace(path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def validate_params(value: dict) -> None:
    if set(value) != set(FIELDS):
        raise ValueError("Expected full model and confirmation parameters")
    for section, limits in FIELDS.items():
        fields = value[section]
        if not isinstance(fields, dict) or set(fields) != set(limits):
            raise ValueError(f"Invalid fields in {section}")
        for name, (lower, upper) in limits.items():
            setting = fields[name]
            types = (int,) if name in {"tile_size", "hits", "window"} else (int, float)
            if type(setting) not in types or not lower <= setting <= upper:
                raise ValueError(f"Invalid inference parameter {name}")
    if not value["model"]["confidence"] > 0:
        raise ValueError("confidence must be greater than zero")
    if value["confirmation"]["hits"] > value["confirmation"]["window"]:
        raise ValueError("hits cannot exceed the confirmation window")


@dataclass(frozen=True)
class Deployment:
    id: str
    release_id: str
    version: str
    digest: str
    signature: bytes
    size: int

    @classmethod
    def from_response(cls, value: dict, device: str) -> Deployment:
        deployment = value["deploymentId"]
        release = value["releaseId"]
        version = value["version"]
        digest = value["sha256"]
        signature = base64.b64decode(value["signature"], validate=True)
        size = value["sizeBytes"]
        if (value["deviceCode"] != device or value["algorithm"] != "termite"
                or value["runtime"] != RUNTIME or not re.fullmatch(ID_PATTERN, deployment)
                or not re.fullmatch(ID_PATTERN, release) or not re.fullmatch(VERSION_PATTERN, version)
                or version.lower() == BASELINE
                or not re.fullmatch(r"[0-9a-f]{64}", digest) or len(signature) != 64
                or type(size) is not int or not 0 < size <= LIMIT):
            raise ValueError("Invalid or incompatible deployment")
        return cls(deployment, release, version, digest, signature, size)


class DeviceApi:
    def __init__(self, origin: str, device: str, password: str):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", device) or not password:
            raise ValueError("Invalid device update credentials")
        origin = validate_upload_origin(origin)
        self.base = f"{origin}/api/device-ingest/{device}/algorithm-deployments"
        self.auth = "Basic " + base64.b64encode(f"{device}:{password}".encode()).decode("ascii")
        self.opener = build_opener(NoRedirect())

    def _open(self, path: str, body: dict | None = None):
        headers = {"Authorization": self.auth, "Accept-Encoding": "identity"}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        return self.opener.open(Request(f"{self.base}/{path}", data=data, headers=headers), timeout=15)

    @staticmethod
    def _response(response) -> dict:
        payload = read_object(response.read(JSON_LIMIT + 1))
        if payload.get("code") != 0 or not isinstance(payload.get("data"), dict):
            raise OSError("Unexpected device API response")
        return payload["data"]

    def pending(self) -> list[dict]:
        with self._open("pending") as response:
            return self._response(response)["items"]

    def report(self, deployment: str, report: dict) -> None:
        with self._open(f"{deployment}/report", report) as response:
            self._response(response)

    def download(self, task: Deployment, path: Path) -> None:
        with self._open(f"{task.id}/package") as response, path.open("wb") as output:
            digest = hashlib.sha256()
            received = 0
            while chunk := response.read(CHUNK_SIZE):
                received += len(chunk)
                if received > task.size:
                    raise ValueError("Downloaded ZIP exceeds declared size")
                output.write(chunk)
                digest.update(chunk)
            if received != task.size:
                raise OSError("Incomplete model download")
            if digest.hexdigest() != task.digest:
                raise ValueError("Model package SHA-256 mismatch")


def verify_signature(task: Deployment, public_key: Path, directory: Path) -> None:
    digest_file = directory / "digest.txt"
    signature_file = directory / "signature.bin"
    digest_file.write_bytes(task.digest.encode("ascii"))
    signature_file.write_bytes(task.signature)
    result = subprocess.run(
        ["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(public_key), "-rawin",
         "-in", str(digest_file), "-sigfile", str(signature_file)],
        capture_output=True, timeout=10, check=False,
    )
    if result.returncode:
        raise ValueError("Ed25519 package signature verification failed")


def extract_release(archive: Path, directory: Path, task: Deployment) -> dict:
    directory.mkdir()
    with zipfile.ZipFile(archive) as bundle:
        names = {"manifest.json", "inference.json", "termite.pt"}
        entries = bundle.infolist()
        if (len(entries) != 3 or set(bundle.namelist()) != names
                or sum(entry.file_size for entry in entries) > LIMIT):
            raise ValueError("Unexpected model ZIP entries or uncompressed size")
        for entry in entries:
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if (entry.is_dir() or entry.flag_bits & 1 or mode not in {0, stat.S_IFREG}
                    or entry.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}):
                raise ValueError("Unsupported ZIP entry")
        for name in ("manifest.json", "inference.json"):
            if bundle.getinfo(name).file_size > JSON_LIMIT:
                raise ValueError(f"{name} is too large")
        manifest = read_object(bundle.read("manifest.json"))
        if (type(manifest.get("schemaVersion")) is not int or manifest != {
                "schemaVersion": 1, "algorithm": "termite", "version": task.version, "runtime": RUNTIME}):
            raise ValueError("ZIP manifest does not match the requested release")
        inference_raw = bundle.read("inference.json")
        validate_params(read_object(inference_raw))
        if not bundle.getinfo("termite.pt").file_size:
            raise ValueError("Empty termite model")
        inference_path = directory / "inference.json"
        with inference_path.open("wb") as output:
            output.write(inference_raw)
            output.flush()
            os.fsync(output.fileno())
        digest = hashlib.sha256()
        with bundle.open("termite.pt") as source, (directory / "termite.pt").open("wb") as output:
            while chunk := source.read(CHUNK_SIZE):
                output.write(chunk)
                digest.update(chunk)
            output.flush()
            os.fsync(output.fileno())
    sync_directory(directory)
    return {"releaseId": task.release_id, "version": task.version,
            "modelHash": digest.hexdigest(), "inferenceHash": hashlib.sha256(inference_raw).hexdigest()}


class ModelUpdates:
    def __init__(self, root: Path, baseline_cfg: dict, password: str, service_factory):
        self.root = root / "output" / "model_updates"
        self.root.mkdir(parents=True, exist_ok=True)
        self.public_key = root / "config.model-update.pub.pem"
        if not self.public_key.is_file() or not shutil.which("openssl"):
            raise RuntimeError("Model updates require a local Ed25519 public key and OpenSSL 3")
        config_path = root / "config.model-update.json"
        config = file_object(config_path) if config_path.is_file() else {}
        if set(config) - {"origin", "mqttPrefix"}:
            raise ValueError("Unsupported model updater configuration")
        self.device = baseline_cfg["device_code"]
        prefix = config.get("mqttPrefix", "tower-inspection/dog")
        if not isinstance(prefix, str) or not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", prefix):
            raise ValueError("Invalid model update MQTT prefix")
        self.topic = f"{prefix}/{self.device}/algorithms/update"
        self.api = DeviceApi(config.get("origin", "https://robot.example.com"), self.device, password)
        self.baseline_cfg = copy.deepcopy(baseline_cfg)
        self.service_factory = service_factory
        self.lock = threading.Lock()
        self.trigger = threading.Event()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="termite-model-updates", daemon=True)
        self.state_file = self.root / "state.json"
        self.state = {}
        if self.state_file.is_file():
            try:
                self.state = file_object(self.state_file)
            except (ValueError, RecursionError):
                LOG.error("Stored model state is unreadable; recovering the baseline")
                self.state_file.replace(self.root / "state.invalid.json")
        self.ready: tuple[Deployment, dict] | None = None
        self.applying: str | None = None
        self._restore()
        self._prune()

    @property
    def active_version(self) -> str:
        return (self.state.get("active") or {}).get("version", BASELINE)

    def _commit(self, **changes) -> None:
        state = {**self.state, **changes}
        write_state(self.state_file, state)
        self.state = state

    def _settings(self, record: dict | None, *, verify=False) -> dict:
        cfg = copy.deepcopy(self.baseline_cfg)
        if record is None:
            return cfg
        if not re.fullmatch(ID_PATTERN, record["releaseId"]):
            raise ValueError("Invalid stored release ID")
        folder = self.root / record["releaseId"]
        weights = folder / "termite.pt"
        parameters = folder / "inference.json"
        if verify and (sha256(weights) != record["modelHash"] or sha256(parameters) != record["inferenceHash"]):
            raise ValueError("Stored release checksum mismatch")
        inference = file_object(parameters)
        validate_params(inference)
        for section, fields in inference.items():
            cfg[section].update(fields)
        cfg["model"]["weights"] = str(weights)
        return cfg

    def _restore(self) -> None:
        active = self.state.get("active")
        try:
            self._settings(active, verify=True)
            return
        except (OSError, ValueError, KeyError, TypeError):
            LOG.error("Stored active termite model is corrupt; recovering prior version")
        previous = self.state.get("previous")
        try:
            self._settings(previous, verify=True)
        except (OSError, ValueError, KeyError, TypeError):
            previous = None
        outbox = self.state.get("outbox")
        if isinstance(outbox, dict) and outbox.get("report", {}).get("status") == "SUCCEEDED":
            outbox = {"deploymentId": outbox["deploymentId"], "report": {
                "status": "ROLLED_BACK", "activeVersion": (previous or {}).get("version", BASELINE),
                "error": "Stored release failed integrity check after restart"}}
        self._commit(active=previous, previous=None, outbox=outbox)

    def _prune(self) -> None:
        with self.lock:
            retained = {item["releaseId"] for item in (self.state.get("active"), self.state.get("previous"))
                        if isinstance(item, dict) and "releaseId" in item}
            if self.ready:
                retained.add(self.ready[0].release_id)
        for path in self.root.iterdir():
            owned = re.fullmatch(ID_PATTERN, path.name) or re.fullmatch(r"staging-[a-z0-9_]{8}", path.name)
            if not owned or path.name in retained:
                continue
            try:
                if path.is_symlink():
                    path.unlink()
                elif path.is_dir():
                    shutil.rmtree(path)
            except OSError:
                LOG.warning("Could not remove obsolete model workspace %s", path.name)

    def initial_service(self):
        return self.service_factory(self._settings(self.state.get("active")))

    def wake(self) -> None:
        self.trigger.set()

    def __enter__(self):
        self.thread.start()
        self.wake()
        return self

    def __exit__(self, *_args):
        self.stop.set()
        self.wake()
        self.thread.join(timeout=1)

    def _report_terminal(self, task: Deployment, status: str, error: str | None = None,
                         record: dict | None = None) -> None:
        report = {"status": status, "activeVersion": record["version"] if record else self.active_version}
        if error:
            report["error"] = error[:512]
        outbox = {"deploymentId": task.id, "report": report}
        changes = {"outbox": outbox}
        if record:
            changes.update(active=record, previous=self.state.get("active"))
        self._commit(**changes)
        self.ready = None
        self.applying = None
        self.wake()

    def _stage(self, task: Deployment) -> dict:
        if shutil.disk_usage(self.root).free < task.size + LIMIT:
            raise OSError(errno.ENOSPC, "Insufficient space to download and unpack a model ZIP")
        with tempfile.TemporaryDirectory(prefix="staging-", dir=self.root) as temporary:
            workspace = Path(temporary)
            archive = workspace / "release.zip"
            self.api.download(task, archive)
            verify_signature(task, self.public_key, workspace)
            record = extract_release(archive, workspace / "payload", task)
            folder = self.root / task.release_id
            with self.lock:
                retained = {item["releaseId"] for item in (self.state.get("active"), self.state.get("previous"))
                            if item is not None}
            if folder.exists():
                if task.release_id in retained:
                    self._settings(record, verify=True)
                    return record
                shutil.rmtree(folder)
            (workspace / "payload").replace(folder)
            sync_directory(self.root)
            return record

    def _sync(self) -> None:
        with self.lock:
            outbox, applying, ready = self.state.get("outbox"), self.applying, self.ready
            version = self.active_version
        if outbox:
            try:
                self.api.report(outbox["deploymentId"], outbox["report"])
            except HTTPError as exc:
                if exc.code not in {404, 409}:
                    raise
                LOG.error("Cloud rejected terminal model report for %s: HTTP %s", outbox["deploymentId"], exc.code)
            with self.lock:
                self._commit(outbox=None)
            self._prune()
            self.wake()
            return
        if applying:
            self.api.report(applying, {"status": "APPLYING", "activeVersion": version})
            return
        if ready:
            return
        for item in self.api.pending():
            if item.get("algorithm") != "termite":
                continue
            task = Deployment.from_response(item, self.device)
            self.api.report(task.id, {"status": "DOWNLOADING", "activeVersion": version})
            try:
                record = self._stage(task)
            except HTTPError as exc:
                if exc.code != 404:
                    raise
                with self.lock:
                    self._report_terminal(task, "FAILED", "Model package is unavailable on the server")
                return
            except (ValueError, zipfile.BadZipFile, RuntimeError, zlib.error) as exc:
                with self.lock:
                    self._report_terminal(task, "FAILED", str(exc))
                return
            except OSError as exc:
                if exc.errno != errno.ENOSPC:
                    raise
                with self.lock:
                    self._report_terminal(task, "FAILED", "Insufficient storage for the model package")
                return
            self.api.report(task.id, {"status": "WAITING_IDLE", "activeVersion": version})
            with self.lock:
                self.ready = task, record
            return

    def _run(self) -> None:
        delay = 120
        while not self.stop.is_set():
            self.trigger.wait(delay)
            self.trigger.clear()
            if self.stop.is_set():
                return
            try:
                self._sync()
                delay = 120
            except (OSError, ValueError, KeyError, TypeError, RecursionError, http.client.HTTPException,
                    subprocess.SubprocessError) as exc:
                LOG.warning("Model update sync will retry (%s)", type(exc).__name__)
                delay = 15

    @staticmethod
    def _self_test(service) -> None:
        from PIL import Image

        # Exercise the actual GPU detector without opening the camera or publishing alarms.
        detector = service.detector
        if detector.model.task != "detect" or len(detector.model.names) != 1:
            raise ValueError("Termite service requires a one-class YOLO detection model")
        detector.detect(Image.new("RGB", (1280, 720)))

    def apply_if_ready(self, idle, current_service):
        with self.lock:
            if self.ready is None or not idle():
                return None
            task, record = self.ready
            self.applying = task.id
        self.wake()
        if current_service is None:
            try:
                current_service = self.initial_service()
                self._self_test(current_service)
            except Exception as exc:
                LOG.warning("Current termite model could not be confirmed: %s", type(exc).__name__)
                current_service = None
        if not idle():
            with self.lock:
                self.applying = None
            return current_service
        try:
            candidate = self.service_factory(self._settings(record))
            self._self_test(candidate)
        except Exception as exc:
            LOG.warning("Model %s did not pass local self-test: %s", task.version, type(exc).__name__)
            with self.lock:
                self.applying = None
                try:
                    self._report_terminal(task, "ROLLED_BACK" if current_service is not None else "FAILED",
                                          f"Local model self-test failed ({type(exc).__name__})")
                except OSError:
                    LOG.exception("Could not persist failed model update")
            return current_service
        with self.lock:
            self.applying = None
            if not idle():
                return current_service
            try:
                self._report_terminal(task, "SUCCEEDED", record=record)
            except OSError:
                LOG.exception("Could not persist active model update")
                return current_service
        LOG.info("Termite model %s is active", task.version)
        return candidate
