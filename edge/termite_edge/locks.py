"""Per-installation resource locks on the Linux Jetson."""
from contextlib import contextmanager


@contextmanager
def exclusive_lock(path, busy_message):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(busy_message) from exc
        yield
