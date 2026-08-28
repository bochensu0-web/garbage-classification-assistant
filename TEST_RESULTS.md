# 测试结果

复核日期：2026-08-14  
环境：Windows、Python 3.12、PyTorch 2.13.0+cpu、Node.js

## 自动化测试

执行命令：

```powershell
python run_checks.py
```

实测结果：

- Python：55/55 通过，0 失败、0 跳过
- JavaScript：32/32 通过，0 失败、0 跳过
- 服务健康检查：通过，视觉模块为 `vision`，设备为 CPU
- 安全回归子集：8/8 通过
- Python 语法编译：通过

覆盖范围包括前端异步状态、输入校验、置信度分级、真实模型加载与推理、checkpoint 缓存失效、数据划分与审计、离线问答、RAG 降级、静态文件白名单、目录穿越防护、请求体限额和稳定错误响应。

## 模型与数据复核

- checkpoint：`vision/checkpoints/best_model.pt`
- checkpoint SHA256：`9D0379ECDCE206FC39CFD67F10BB0C1D43967234D7699B95E4A1F03171ECC5AD`
- 独立 test：720 张，四类各 180 张
- 普通推理：Accuracy 87.92%，Macro F1 87.78%
- 水平翻转 TTA：Accuracy 87.92%，Macro F1 87.78%，总体无明显增益
- 数据审计：损坏 0、精确重复组 0、跨划分重复组 0

## 校园场景挑战样本

8 张用户提供的校园场景参考图已保存在 `demo_samples/campus/`，逐张结果见 `demo_samples/campus_results.csv`。按文件名预期类别统计为 4/8 命中，仅用于发现多物体、远景与场景域偏移问题，不作为正式准确率或北京交通大学校园实拍证据。

## 安全边界

提交包不包含 `.env`、API Key、虚拟环境、缓存或原始训练数据。在线问答需要使用者自行配置密钥；未配置时明确降级为 `offline_rules`。
