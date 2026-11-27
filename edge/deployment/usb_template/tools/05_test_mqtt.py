"""Send exactly one explicitly-labelled artificial test alarm, only after interactive approval."""
import argparse
from datetime import datetime
from pathlib import Path

from common import ROOT, new_run, write_json
from cloud_common import confirm_and_credentials, forget_credentials, load_cloud_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.mqtt.json")
    parser.add_argument("--send-test-alarm", action="store_true")
    args = parser.parse_args()
    if not args.send_test_alarm:
        parser.error("No action taken. Use --send-test-alarm only when ready to create a labelled cloud test alarm")
    cfg = load_cloud_config(args.config.resolve())
    from termite_edge.alarm import MqttPublisher, new_boot_id
    confirm_and_credentials(cfg, "ONE MANUAL LINK TEST; NOT A REAL TERMITE DETECTION")
    boot = new_boot_id()
    device = cfg["device_code"]
    message_id = f"{device}-termite-test-{boot}-1"
    topic = f"tower-inspection/dog/{device}/alarm"
    payload = {"messageId": message_id, "seq": 1, "deviceCode": device,
               "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
               "version": "1.0", "messageType": "alarm", "alarmType": "TERMITE_DETECTED", "level": "INFO",
               "title": "白蚁告警链路联调测试 非真实识别",
               "content": f"人工触发的MQTT链路测试，不代表发现白蚁。messageId={message_id}。请核验后仅关闭本次测试告警。"}
    folder = new_run("mqtt_link_test")
    result = {"kind": "manual_test_not_real_detection", "topic": topic, "payload": payload,
              "delivery": "not_sent", "backend_ingestion": "not_verified"}
    write_json(folder / "result.json", result)
    try:
        result["delivery"] = MqttPublisher(cfg["mqtt"], device, boot).publish(topic, payload)
    except Exception as exc:
        result["delivery"] = "failed_or_uncertain"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        forget_credentials()
        write_json(folder / "result.json", result)
        print("Result:", folder / "result.json")
        print("messageId:", message_id)
        print("Broker PUBACK is NOT backend ingestion. Verify receipt and the alarm page; do not blindly resend.")


if __name__ == "__main__":
    main()
