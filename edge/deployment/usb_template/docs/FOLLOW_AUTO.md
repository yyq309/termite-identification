# Jetson v5：人员跟随自动启停白蚁识别

这个版本只接人员跟随，导航没有启用。无需修改云端或发布新的运动命令。Jetson 只订阅真机 V3 状态 `tower-inspection/dog/DOG-EXAMPLE-01/person-follow/status`，使用现有设备 MQTT 账号和独立 Client ID。不订阅模拟状态、命令或 ACK。

- 只有新的有效 `st=FOLLOWING` 才启用推理；选人、配置和收到开始指令均不启动。
- `PAUSED`、`LOST`、`STOPPED`、`ERROR`、MQTT 断开或状态过期时结束取帧、停止推理、释放 Gemini335。恢复 `FOLLOWING` 时重新开启；不会混用暂停前后的候选帧。已完成上报的同一事件仍可上传图片。
- 默认状态有效期 15 秒。丢弃过期、乱序、重复和 retained 消息；运行中需不断收到新的硬件状态续期。现场先用下面的观察模式验证真机的持续上报频率。若只在状态变化时发一条，超时后识别会停止；应让硬件补发周期状态或改接已确认的本地状态源，不建议关闭超时保护。
- 只开启序列号 `GEMINI335_SERIAL` 的 Gemini335 彩色流。该进程不启动 RTK、不使用跟随相机、不发送控制指令。仍需现场验证两路相机和推理同时运行时的资源占用。不要同时运行手动白蚁相机测试和自动模式。

## 在原 v4 上升级

退出旧的白蚁识别测试程序。将 `termite_follow_auto_update_20261112.py` 拷贝到 Jetson 桌面，再执行：

```bash
cd ~/Desktop/termite-fixed-YUf2LX/termite-edge
python3 ~/Desktop/termite_follow_auto_update_20261112.py --target .
source .venv/bin/activate
python tools/00_verify_package.py
```

升级不启动任务、不发送告警。原模型、虚拟环境、私有 MQTT 配置、本地输出和 RTK 缓存不变。

## 三步现场联调

1. **只观察，不开相机：**运行 `python tools/08_run_follow_auto.py --observe`，输入已有设备 MQTT 密码。由操作员通过现有界面正常开始、暂停、恢复和结束跟随。观察日志是否先后出现 `FOLLOWING`、`PAUSED`、`FOLLOWING`、`STOPPED`。真机持续跟随时至少观察 30 秒，确认 `active=True` 不因 15 秒超时掉回，且 `accepted_updates_in_5s` 能看到持续的状态更新。完成后 Ctrl+C 退出观察模式。
2. **自动开相机但不上报：**运行 `python tools/08_run_follow_auto.py`。开始跟随后应该出现 `starting termite RGB capture`，暂停或结束时出现 `Termite RGB capture stopped`。默认只保存本地结果到 `output/follow_auto/`。用仿真模型检查识别和红框，同时关注人员跟随画面和响应是否受影响。
3. **确认后才真实上报：**保持已有 RTK 驱动及 `tools/07_rtk_bridge.py` 运行，退出上一步，再运行 `python tools/08_run_follow_auto.py --send-live-alarms`。按提示输入设备号、MQTT 密码及单独的 HTTPS 上传密码。检测到白蚁后仍发送告警、当时定位、同一帧带框图。线上当前规则依然会去重同设备尚未关闭的白蚁告警。

本页命令是手动常驻的联调模式，不会安装开机自启。v6 的正式常驻安装见 [人员跟随服务安装](FOLLOW_SERVICE.md)。
