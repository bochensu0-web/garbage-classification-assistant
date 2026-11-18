# Vision Module Handoff

联系人：苏博晨  
最终更新：2026-08-14

## 模块定位

`vision` 模块接收垃圾图片，返回四分类结果、中文类别、置信度、置信等级、Top-K 与模型版本，供前端展示和知识讲解链路使用。

固定类别顺序：

1. `recyclable` - 可回收物
2. `hazardous` - 有害垃圾
3. `kitchen` - 厨余垃圾
4. `other` - 其他垃圾

类别顺序已经写入 checkpoint，禁止在不重新训练的情况下调整。

## 最终交付状态

- 正式权重：`vision/checkpoints/best_model.pt`
- 权重 SHA256：`9D0379ECDCE206FC39CFD67F10BB0C1D43967234D7699B95E4A1F03171ECC5AD`
- 模型：ResNet18，输入尺寸 224，ImageNet normalization
- checkpoint：epoch 22，best epoch 22，val Accuracy `0.8917`
- 普通 test：Accuracy `0.8792`，Macro F1 `0.8778`
- TTA test：Accuracy `0.8792`，Macro F1 `0.8778`
- 服务模式：依赖与权重可用时为 `vision`；失败时明确降级，不伪装真实 CNN

## 数据集

数据来源为 ModelScope `swift/garbage_competition` 官方 `train` 划分。最终数据共 4,800 张，四类各 1,200 张，随机种子为 42。

```text
train: 每类 840 张，共 3360 张
val:   每类 180 张，共 720 张
test:  每类 180 张，共 720 张
```

最终审计结果：损坏图片 0、非图片文件 0、重复图片组 0、跨划分重复组 0、极端长宽比候选 2。数据集 manifest SHA256：

```text
ec2b4e4229bec49ebd8c9636b9f2715477530fa7d4fee70fba3fcf1519fc8863
```

原始数据与 `vision/data/processed/` 不随提交包分发；提交包保留下载/划分 manifest、审计结果和评估证据。

## 本轮训练事实

本轮从原 `best_model.pt` 继承模型权重，解冻 `layer4` 与分类头继续微调。由于数据分布已经变化，命令使用 `--reset-optimizer`，因此 optimizer/scheduler 从新状态开始，而不是从旧 checkpoint 恢复。

关键配置：

```text
环境：Windows 11 / Python 3.12 / PyTorch 2.13.0+cpu
batch_size: 16
epochs: 30（epoch 27 早停）
best_epoch: 22
learning_rate: 2.5e-5
label_smoothing: 0.05
scheduler: ReduceLROnPlateau
trainable: layer4 + classifier
```

## 评估结果

### Validation

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| recyclable | 0.8571 | 0.8667 | 0.8619 | 180 |
| hazardous | 0.9278 | 0.9278 | 0.9278 | 180 |
| kitchen | 0.9278 | 0.9278 | 0.9278 | 180 |
| other | 0.8539 | 0.8444 | 0.8492 | 180 |

Accuracy `0.8917`，Macro F1 `0.8916`。

### Independent Test（普通推理）

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| recyclable | 0.8258 | 0.8167 | 0.8212 | 180 |
| hazardous | 0.9048 | 0.9500 | 0.9268 | 180 |
| kitchen | 0.9305 | 0.9667 | 0.9482 | 180 |
| other | 0.8494 | 0.7833 | 0.8150 | 180 |

Accuracy `0.8792`，Macro F1 `0.8778`。

混淆矩阵（行是真实类别，列是预测类别）：

```text
               recyclable  hazardous  kitchen  other
recyclable             147          7        6     20
hazardous                3        171        2      4
kitchen                  2          3      174      1
other                   26          8        5    141
```

`recyclable` 与 `other` 仍是主要混淆对。普通推理相对原 checkpoint 在同一新 test 上提升 Accuracy `0.28` 个百分点、Macro F1 `0.26` 个百分点。水平翻转 TTA 对最终 checkpoint 总体指标基本中性，不应表述为本轮额外提升。

## 常用命令

正式训练：

```cmd
python -m vision.train --config vision/configs/train_config.json --data-dir vision/data/processed
```

继续微调并重置优化器：

```cmd
python -m vision.train --resume vision/checkpoints/best_model.pt --reset-optimizer --unfreeze-layer4
```

验证集评估：

```cmd
python -m vision.evaluate --checkpoint vision/checkpoints/best_model.pt --data-dir vision/data/processed --split val
```

独立测试与 TTA：

```cmd
python -m vision.evaluate --checkpoint vision/checkpoints/best_model.pt --data-dir vision/data/processed --split test
python -m vision.evaluate --checkpoint vision/checkpoints/best_model.pt --data-dir vision/data/processed --split test --tta-hflip
```

测试：

```cmd
python -m compileall vision
python -m unittest discover vision\tests -v
```

## 公共接口

```python
from vision.predict import predict_image

result = predict_image(uploaded_file_bytes)
```

支持路径、`bytes`、`bytearray`、PIL 图片和文件对象。结果为 JSON 可序列化字典，包含类别、中文类别、置信度、置信等级、Top-K 与模型版本。

## 当前边界与下一步

1. 当前 test 指标来自 ModelScope 固定划分，不代表校园实拍或所有地区垃圾场景。
2. 新增的 8 张用户提供校园场景参考图中，4 张预测符合文件预期类别。样本规模过小、来源/授权待确认，且多张图片不具单一物体真值，因此只作为挑战样例，不作为准确率证据。
3. 主要短板是污染纸品、沾油包装、复合包装和多物体混投导致的 `recyclable`/`other` 混淆。
4. 下一轮应优先建立经授权的难例训练集和独立 challenge set，并按拍摄对象分组划分，避免连拍泄漏。
5. 只有当 MobileNetV3/EfficientNet-B0 与 ResNet18 的错误具有互补性时，才考虑小模型集成。
6. 一键版必须重新构建后才能包含最新 Python 推理、安全修复和模型权重；单独替换 `_internal` 权重不能更新已编译 EXE 逻辑。
