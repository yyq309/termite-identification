"""Read-only V3 hardware status gate and a single-camera task runner."""
from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass

LOG = logging.getLogger("termite_edge.follow")
STATES = frozenset({"STOPPED", "STARTING", "SELECTING", "TARGET_SET", "CONFIG_APPLIED",
                    "FOLLOWING", "LOST", "PAUSED", "ERROR"})


@dataclass(frozen=True)
class ActiveTask:
    task_id: str
    generation: int


def _wire_id(value) -> bool:
    return isinstance(value, str) and 1 <= len(value.strip()) <= len(value) <= 64


class FollowGate:
    """Fresh FOLLOWING status grants a short lease. Disconnect clears it immediately."""

    def __init__(self, lease_seconds=15, *, clock=time.time, monotonic=time.monotonic):
        if not math.isfinite(lease_seconds) or not 3 <= lease_seconds <= 60:
            raise ValueError("follow lease must be between 3 and 60 seconds")
        self.lease = lease_seconds
        self.clock = clock
        self.monotonic = monotonic
        self._lock = threading.Lock()
        self._connected = False
        self._token = None
        self._deadline = 0.0
        self._generation = 0
        self._last_order = None
        self._last_tid = None
        self._last_state = None
        self._accepted = 0
        self._idle_deadline = 0.0

    def set_connected(self, connected: bool) -> None:
        with self._lock:
            self._connected = connected
            if not connected:
                self._token = None
                self._last_state = None
                self._idle_deadline = 0.0

    def _expire(self, now: float) -> None:
        if self._token and now >= self._deadline:
            self._token = None
            self._last_state = None
            LOG.warning("FOLLOWING status expired; no fresh hardware update")

    def active(self) -> ActiveTask | None:
        with self._lock:
            self._expire(self.monotonic())
            return self._token

    def accepted_count(self) -> int:
        with self._lock:
            return self._accepted

    def idle(self) -> bool:
        with self._lock:
            return self._connected and self.monotonic() < self._idle_deadline

    def update(self, payload: bytes, *, retained=False) -> bool:
        if retained or len(payload) > 8192:
            return False
        try:
            msg = json.loads(payload)
        except (ValueError, UnicodeError, RecursionError):
            return False
        if not isinstance(msg, dict) or type(msg.get("v")) is not int or msg["v"] != 3:
            return False
        ts, seq, state, tid = (msg.get(k) for k in ("ts", "seq", "st", "tid"))
        if (type(ts) is not int or not 0 < ts < 10**14 or type(seq) is not int
                or not 0 <= seq < 2**63 or not isinstance(state, str) or state not in STATES):
            return False
        if state == "STOPPED":
            if any(msg.get(k) is not None for k in ("tid", "sid", "tgid")):
                return False
        elif not _wire_id(tid):
            return False
        if state == "FOLLOWING" and (
            not _wire_id(msg.get("sid")) or not _wire_id(msg.get("tgid"))
            or msg.get("vis") is not True
        ):
            return False

        with self._lock:
            tick = self.monotonic()
            self._expire(tick)
            age = self.clock() - ts / 1000
            if not self._connected or not -2 <= age < self.lease:
                return False
            order = (ts, seq)
            if self._last_order is not None and (
                order <= self._last_order
                or (tid is not None and tid == self._last_tid and seq <= self._last_order[1])
            ):
                return False
            self._last_order, self._last_tid = order, tid
            self._accepted += 1
            if state != self._last_state:
                LOG.info("Hardware follow state=%s", state)
            self._last_state = state
            self._idle_deadline = tick + self.lease - max(age, 0) if state == "STOPPED" else 0.0
            if state != "FOLLOWING":
                self._token = None
                return True
            if self._token is None or self._token.task_id != tid:
                self._generation += 1
                self._token = ActiveTask(tid, self._generation)
            self._deadline = tick + self.lease - max(age, 0)
            return True


class FollowSubscriber:
    """Subscribe only to the device's real /status topic; never publish."""

    def __init__(self, cfg, device, gate, username, password, *, updates=None):
        import paho.mqtt.client as mqtt

        if username != device or not password:
            raise ValueError("Use this device's existing MQTT credentials")
        self.gate = gate
        self.updates = updates
        self.follow_mid = None
        self.update_mid = None
        self.topic = f"tower-inspection/dog/{device}/person-follow/status"
        self.host, self.port = cfg["host"], int(cfg["port"])
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                  client_id=f"termite-follow-{uuid.uuid4().hex[:12]}",
                                  clean_session=True, protocol=mqtt.MQTTv311)
        self.client.username_pw_set(username, password)
        self.client.tls_set(ca_certs=cfg["ca_file"])
        self.client.reconnect_delay_set(1, 10)
        self.client.on_connect = self._on_connect
        self.client.on_connect_fail = self._on_connect_fail
        self.client.on_disconnect = self._on_disconnect
        self.client.on_subscribe = self._on_subscribe
        self.client.on_message = self._on_message

    def _on_connect(self, client, _userdata, _flags, reason, _properties):
        self.gate.set_connected(False)
        self.follow_mid = self.update_mid = None
        if reason == 0:
            rc, self.follow_mid = client.subscribe(self.topic, qos=1)
            if rc != 0:
                LOG.error("Could not subscribe to follow status (rc=%s)", rc)
            if self.updates:
                rc, self.update_mid = client.subscribe(self.updates.topic, qos=1)
                if rc != 0:
                    LOG.error("Could not subscribe to model updates (rc=%s)", rc)
        else:
            LOG.error("Follow MQTT connection refused: %s", reason)

    def _on_connect_fail(self, _client, _userdata):
        LOG.warning("Follow MQTT connection unavailable; waiting without camera")

    def _on_subscribe(self, _client, _userdata, mid, reasons, _properties):
        accepted = bool(reasons) and not any(reason.is_failure for reason in reasons)
        if self.updates and mid == self.update_mid:
            if accepted:
                self.updates.wake()
            else:
                LOG.error("Broker rejected model update subscription")
            return
        if mid != self.follow_mid:
            return
        self.gate.set_connected(accepted)
        if accepted:
            LOG.info("Subscribed to %s; waiting for fresh hardware status", self.topic)
        else:
            LOG.error("Broker rejected follow status subscription")

    def _on_disconnect(self, _client, _userdata, _flags, reason, _properties):
        self.gate.set_connected(False)
        LOG.info("Follow MQTT disconnected: %s", reason)

    def _on_message(self, _client, _userdata, msg):
        if msg.topic == self.topic:
            self.gate.update(msg.payload, retained=msg.retain)
        elif self.updates and msg.topic == self.updates.topic and not msg.retain:
            self.updates.wake()

    def __enter__(self):
        self.client.connect_async(self.host, self.port, keepalive=10)
        if self.client.loop_start() != 0:
            raise RuntimeError("Could not start follow MQTT subscriber")
        return self

    def __exit__(self, *_args):
        self.gate.set_connected(False)
        try:
            self.client.disconnect()
        finally:
            self.client.loop_stop()


class FollowRunner:
    """Task-agnostic runner: a future navigation adapter can supply active tokens."""

    def __init__(self, gate, service_factory, frames, *, updates=None):
        self.gate, self.service_factory, self.frames = gate, service_factory, frames
        self.updates = updates
        self.service = None

    def run_task(self, task: ActiveTask):
        def still_active():
            return self.gate.active() == task

        if not still_active():
            return
        if self.service is None:
            self.service = self.service_factory()
        if not still_active():
            return
        self.service.reset_observations()
        LOG.info("Follow confirmed; starting termite RGB capture")
        try:
            with closing(self.frames(still_active)) as stream:
                for frame in stream:
                    if not still_active():
                        break
                    self.service.process_frame(frame, should_continue=still_active,
                                               trigger={"kind": "person_follow", "id": task.task_id})
        finally:
            self.service.reset_observations()
            LOG.info("Termite RGB capture stopped")

    def run(self):
        LOG.info("Waiting for FOLLOWING; camera is closed")
        while True:
            task = self.gate.active()
            if task is None:
                if self.updates and self.gate.idle():
                    replacement = self.updates.apply_if_ready(self.gate.idle, self.service)
                    if replacement is not None:
                        self.service = replacement
                time.sleep(0.2)
                continue
            try:
                self.run_task(task)
            except (OSError, RuntimeError) as exc:
                # E.g. USB/SDK error: release the stream and avoid a tight retry loop.
                LOG.error("Termite capture/inference failed (%s); retry only while active",
                          type(exc).__name__)
            if self.gate.active() == task:
                time.sleep(3)
