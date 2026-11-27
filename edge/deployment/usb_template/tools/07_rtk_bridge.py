"""Subscribe to the existing RTK driver; run with ROS-sourced system Python."""
import argparse
import json
import os
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from termite_edge.evidence import fix_sample
from termite_edge.locks import exclusive_lock


def write_samples(path, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump({"samples": list(samples)}, file, allow_nan=False, separators=(",", ":"))
            file.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def bridge(output):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import NavSatFix

    rclpy.init()
    node = rclpy.create_node("termite_rtk_bridge")
    history = deque(maxlen=256)
    write_samples(output, history)
    announced = False

    def on_fix(msg):
        nonlocal announced
        stamp = msg.header.stamp
        received = datetime.now(timezone.utc)
        sample = fix_sample(stamp.sec, stamp.nanosec, msg.status.status,
                            msg.latitude, msg.longitude, received)
        history.append(sample)
        write_samples(output, history)
        if sample["position"] and not announced:
            node.get_logger().info("Valid GNSS fix received and cached")
            announced = True

    subscription = node.create_subscription(NavSatFix, "/gps/fix_raw", on_fix,
                                            qos_profile_sensor_data)
    node.get_logger().info(f"Listening to /gps/fix_raw; cache: {output}")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_subscription(subscription)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "rtk_fix.json")
    output = parser.parse_args().output.resolve()
    with exclusive_lock(output.with_name(output.name + ".lock"), "An RTK bridge already owns this cache"):
        bridge(output)


if __name__ == "__main__":
    main()
