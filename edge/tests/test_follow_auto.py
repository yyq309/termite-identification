import json
import unittest
from unittest.mock import Mock

from termite_edge.follow import FollowGate, FollowRunner


class FollowGateTests(unittest.TestCase):
    def setUp(self):
        self.wall = 1794440000.0
        self.tick = 100.0
        self.gate = FollowGate(clock=lambda: self.wall, monotonic=lambda: self.tick)
        self.gate.set_connected(True)

    def status(self, state, seq, *, delay=0, tid="task1", sid="video1", **extra):
        msg = {"v": 3, "seq": seq, "ts": round((self.wall - delay) * 1000), "st": state,
               "tid": tid if state != "STOPPED" else None,
               "sid": sid if state != "STOPPED" else None,
               "tgid": "person1" if state != "STOPPED" else None,
               "vis": state == "FOLLOWING"}
        msg.update(extra)
        return json.dumps(msg).encode()

    def advance(self, seconds=1):
        self.tick += seconds
        self.wall += seconds

    def test_only_following_enters_and_transitions_leave(self):
        self.assertFalse(self.gate.update(b'{"v":3,"st":"success","cmd":"start"}'))
        for seq, state in enumerate(("STARTING", "SELECTING", "TARGET_SET", "CONFIG_APPLIED")):
            self.assertTrue(self.gate.update(self.status(state, seq)))
            self.assertIsNone(self.gate.active())
        self.assertTrue(self.gate.update(self.status("FOLLOWING", 4)))
        first = self.gate.active()
        self.advance()
        self.assertTrue(self.gate.update(self.status("FOLLOWING", 5, sid="new-stream")))
        self.assertEqual(self.gate.active(), first)
        for i, state in enumerate(("PAUSED", "LOST", "ERROR", "STOPPED"), start=3):
            self.advance()
            self.assertTrue(self.gate.update(self.status(state, i * 2)))
            self.assertIsNone(self.gate.active())
            self.advance()
            self.assertTrue(self.gate.update(self.status("FOLLOWING", i * 2 + 1)))
            current = self.gate.active()
            self.assertNotEqual(current, first)
            first = current

    def test_lease_stale_duplicate_and_disconnect(self):
        self.assertFalse(self.gate.update(self.status("FOLLOWING", 1), retained=True))
        self.assertFalse(self.gate.update(self.status("FOLLOWING", 1, delay=30)))
        self.assertFalse(self.gate.update(self.status("FOLLOWING", 1, delay=-4)))
        self.assertFalse(self.gate.update(self.status("FOLLOWING", 1, vis=False)))
        self.assertFalse(self.gate.update(self.status("FOLLOWING", 1, sid=None)))
        self.assertTrue(self.gate.update(self.status("FOLLOWING", 1, delay=3)))
        start = self.gate.active()
        self.advance(10)
        self.assertFalse(self.gate.update(self.status("FOLLOWING", 1)))
        self.advance(2)
        self.assertIsNone(self.gate.active())
        self.assertTrue(self.gate.update(self.status("FOLLOWING", 2)))
        self.assertNotEqual(self.gate.active(), start)
        self.gate.set_connected(False)
        self.assertIsNone(self.gate.active())
        self.assertFalse(self.gate.update(self.status("FOLLOWING", 3)))
        self.gate.set_connected(True)
        self.assertIsNone(self.gate.active())
        self.advance()
        self.assertTrue(self.gate.update(self.status("FOLLOWING", 3)))

    def test_late_packet_cannot_restart_and_new_task_can(self):
        self.gate.update(self.status("FOLLOWING", 5))
        self.advance()
        self.gate.update(self.status("STOPPED", 6))
        self.assertFalse(self.gate.update(self.status("FOLLOWING", 7, delay=1)))
        self.assertIsNone(self.gate.active())
        self.advance()
        self.assertTrue(self.gate.update(self.status("FOLLOWING", 0, tid="task2")))
        self.assertEqual(self.gate.active().task_id, "task2")

    def test_runner_releases_camera_on_pause_and_reuses_detector(self):
        self.gate.update(self.status("FOLLOWING", 1))
        task = self.gate.active()
        service = Mock()
        factory = Mock(return_value=service)
        closed = []
        frame = object()

        def frames(active):
            try:
                self.assertTrue(active())
                yield frame
                self.advance()
                self.gate.update(self.status("PAUSED", 2))
                yield object()  # may already be queued when the status changes
            finally:
                closed.append(True)

        runner = FollowRunner(self.gate, factory, frames)
        runner.run_task(task)
        self.assertEqual(closed, [True])
        factory.assert_called_once()
        service.process_frame.assert_called_once()
        args, kwargs = service.process_frame.call_args
        self.assertIs(args[0], frame)
        self.assertFalse(kwargs["should_continue"]())
        self.assertEqual(kwargs["trigger"], {"kind": "person_follow", "id": "task1"})
        runner.run_task(task)
        factory.assert_called_once()

    def test_runner_does_not_open_camera_if_task_exits_during_model_load(self):
        self.gate.update(self.status("FOLLOWING", 1))
        task = self.gate.active()
        frames = Mock()

        def factory():
            self.gate.set_connected(False)
            return Mock()

        FollowRunner(self.gate, factory, frames).run_task(task)
        frames.assert_not_called()


if __name__ == "__main__":
    unittest.main()
