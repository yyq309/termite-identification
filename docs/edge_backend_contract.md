# 边缘端与告警后端的接口边界

GitHub 同步保存算法源码与模型，不包含整个业务后端。以下接口由部署方已有后端提供，
域名、账号和证书必须在私有部署配置中设置。

## 任务状态

真机 topic 为 tower-inspection/dog/{deviceCode}/person-follow/status。
V3 字段包含 v、seq、tid、sid、ts（Unix 毫秒）、st、tgid、vis。
只以有效 FOLLOWING 进入运行；命令和 ACK 不作为状态依据，不订阅模拟状态。
边缘进程有新鲜度超时、乱序与重连保护。

## 告警与证据

- 设备以 MQTT TLS 发布 tower-inspection/dog/{deviceCode}/alarm。
- messageId 负责传输幂等，findingId 为 32 位小写十六进制发现标识。
  后端应以设备与 findingId 唯一关联告警，不因为另一条告警尚未关闭就丢掉新发现。
- timestamp 和 evidence.capturedAt 对应确认帧；position 使用当时有效的机器狗 WGS84 位置，
  evidence.positionMeasuredAt 是定位测量时间。没有有效定位时明确标 unavailable，不伪造坐标。
- 确认上报后，带框 JPEG 通过设备 Basic 认证上传到
  POST /api/device-ingest/{deviceCode}/termite-events/{messageId}/image。
  图片按原事件关联，不允许覆盖其他事件的照片。MQTT 密码和 HTTPS 上传密码不是同一个配置项。
- Web 沿用登录 Bearer Token：GET /api/alarms、GET /api/alarms/{alarmId}、
  GET /api/alarms/{alarmId}/image；显示已上传的带框图，不触发相机抓拍。
  后端转换地图坐标时应标明坐标系，不能把狗的当前位置覆盖到历史告警上。
- alarm.created 与 alarm.evidence.updated 按 alarmId 更新同一条记录。
  首次告警可能尚无图片，照片稍后到达不应新建第二条卡片。

## 模型更新

deployment/build_model_release.py 生成 manifest.json、inference.json 与 termite.pt 的发布包。
配套后端完成设备授权、版本下发、摘要和 Ed25519 签名。
模型更新模块使用管理员单独部署的公钥校验，并在任务间隙激活；
私钥、公钥部署文件和下载凭据均不随本次源码归档发布。
