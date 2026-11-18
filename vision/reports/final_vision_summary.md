# Vision Module Final Summary

负责人：苏博晨  
最终复验日期：2026-08-14

## 最终结论

- 正式模型为 ResNet18 四分类，权重位于 `vision/checkpoints/best_model.pt`。
- 权重 SHA256：`9D0379ECDCE206FC39CFD67F10BB0C1D43967234D7699B95E4A1F03171ECC5AD`。
- checkpoint 元数据已实测：`epoch=22`、`best_epoch=22`、`val_accuracy=0.8917`、`image_size=224`，类别顺序与 ImageNet 归一化参数完整。
- 新数据集共 4,800 张，四类各 1,200 张；按随机种子 42 分层划分为 train/val/test = 3,360/720/720，独立 test 未参与训练和模型选择。
- 最终模型在 720 张独立测试集上的普通推理结果为 Accuracy `0.8792`、Macro F1 `0.8778`。
- 水平翻转 TTA 的 Accuracy 仍为 `0.8792`、Macro F1 为 `0.8778`（精确值 `0.877846`），对总体指标没有实质提升，只改变了可回收物与其他垃圾之间的错误分布。
- 当前最明显短板仍是 `recyclable` 与 `other` 的双向混淆；报告保留这一边界，不将课程项目指标表述为工业级能力。
- `demo_samples/campus/` 新增 8 张用户提供校园场景参考图；最终模型有 4 张预测符合文件预期类别。该小样本不计入正式 test，且来源/授权与单一物体真值均有限制。

## 类别约定

固定类别顺序如下，训练、评估、checkpoint 和前端接口必须保持一致：

1. `recyclable` - 可回收物
2. `hazardous` - 有害垃圾
3. `kitchen` - 厨余垃圾
4. `other` - 其他垃圾

## 数据集与审计

数据来源为 ModelScope `swift/garbage_competition` 官方 `train` 划分，经项目脚本流式下载、标签映射与分层划分。

| Split | recyclable | hazardous | kitchen | other | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 840 | 840 | 840 | 840 | 3,360 |
| val | 180 | 180 | 180 | 180 | 720 |
| test | 180 | 180 | 180 | 180 | 720 |

审计结果：

- 损坏或不可读图片：0
- 非图片文件：0
- 精确重复图片组：0
- 跨划分重复组：0
- 极端长宽比候选：2（均为可读 JPEG，保留并在审计报告中记录）
- 类别映射：正确
- 数据集 manifest SHA256：`ec2b4e4229bec49ebd8c9636b9f2715477530fa7d4fee70fba3fcf1519fc8863`

原始与处理后的训练数据不随提交包分发；提交包保留 manifest、审计报告、训练曲线、评估报告与模型权重，以便核对来源和实验口径。

## 训练策略与可复核事实

本轮不是从零训练，而是在原 ResNet18 checkpoint 权重基础上继续微调：

- 训练环境：Windows 11、Python 3.12、PyTorch 2.13.0+cpu
- 图像尺寸：224
- 优化器：AdamW
- 损失函数：CrossEntropyLoss + label smoothing `0.05` + 类别权重
- 可训练部分：分类头与 `layer4`
- 实际初始学习率：`2.5e-5`
- 调度器：ReduceLROnPlateau
- 续训范围：epoch 18–27；epoch 27 早停
- 最佳 checkpoint：epoch 22，val Accuracy `0.8917`

本轮实际执行参数为：继承模型权重，并使用 `--reset-optimizer` 重置 optimizer/scheduler；没有恢复旧优化器状态。

## 验证集结果

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| recyclable | 0.8571 | 0.8667 | 0.8619 | 180 |
| hazardous | 0.9278 | 0.9278 | 0.9278 | 180 |
| kitchen | 0.9278 | 0.9278 | 0.9278 | 180 |
| other | 0.8539 | 0.8444 | 0.8492 | 180 |

- Accuracy：`0.8917`
- Macro F1：`0.8916`

验证集混淆矩阵（行是真实类别，列是预测类别）：

| Actual \ Predicted | recyclable | hazardous | kitchen | other |
| --- | ---: | ---: | ---: | ---: |
| recyclable | 156 | 8 | 3 | 13 |
| hazardous | 5 | 167 | 3 | 5 |
| kitchen | 5 | 0 | 167 | 8 |
| other | 16 | 5 | 7 | 152 |

## 独立测试集结果（普通推理）

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| recyclable | 0.8258 | 0.8167 | 0.8212 | 180 |
| hazardous | 0.9048 | 0.9500 | 0.9268 | 180 |
| kitchen | 0.9305 | 0.9667 | 0.9482 | 180 |
| other | 0.8494 | 0.7833 | 0.8150 | 180 |

- Accuracy：`0.8792`
- Macro F1：`0.8778`

测试集混淆矩阵（行是真实类别，列是预测类别）：

| Actual \ Predicted | recyclable | hazardous | kitchen | other |
| --- | ---: | ---: | ---: | ---: |
| recyclable | 147 | 7 | 6 | 20 |
| hazardous | 3 | 171 | 2 | 4 |
| kitchen | 2 | 3 | 174 | 1 |
| other | 26 | 8 | 5 | 141 |

## TTA 与基线对照

所有对照均在同一套 720 张新 test 上执行，因此只有下表中的横向比较是可比的。旧数据集测试结果 `78.30% / 78.37%` 使用了不同测试集，不与本轮结果直接比较。

| Checkpoint | 推理方式 | Accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| 原 checkpoint | 普通 | 87.64% | 87.52% |
| 最终 checkpoint | 普通 | 87.92% | 87.78% |
| 原 checkpoint | 水平翻转 TTA | 88.33% | 88.24% |
| 最终 checkpoint | 水平翻转 TTA | 87.92% | 87.78% |

普通推理下，续训带来 Accuracy `+0.28` 个百分点、Macro F1 `+0.26` 个百分点。TTA 对最终 checkpoint 的总体指标基本中性；最终 checkpoint 的选择依据是验证集，而不是根据 test 结果反向挑选模型。

## 错误分析与改进方向

- `kitchen` 表现最好，测试集 F1 为 `0.9482`。
- `hazardous` 测试集 F1 为 `0.9268`，表现稳定。
- `recyclable` 与 `other` 的测试集 F1 分别为 `0.8212` 和 `0.8150`。
- 主要错误为 `other -> recyclable` 26 张和 `recyclable -> other` 20 张，说明污染纸品、沾油包装、复合材料和多物体混投仍是关键难例。
- 下一步应优先补充经授权的真实难例，并建立独立 challenge set；只有在不同模型错误具有互补性时，再考虑 MobileNetV3/EfficientNet-B0 与 ResNet18 的小模型集成。
- 8 张校园场景参考图暴露出明显域外差异：垃圾桶标识、实验室容器和混投画面会使模型关注场景主体而非文件名所指物品，完整结果见 `demo_samples/campus_results.csv`。

## 推理接口

```python
from vision.predict import predict_image

result = predict_image("path/to/image.jpg")
print(result["category"])
print(result["category_zh"])
print(result["confidence"])
```

返回值包含 `category`、`category_zh`、`confidence`、`confidence_level`、`top_k` 与 `model_version`。当前接口模型版本仍为 `resnet18-v1`，具体权重版本以 SHA256 为准。

## 交付证据

```text
vision/checkpoints/best_model.pt
vision/reports/training_history.csv
vision/reports/accuracy_curve.png
vision/reports/loss_curve.png
vision/reports/evaluation.json
vision/reports/classification_report.txt
vision/reports/confusion_matrix.png
vision/reports/test_evaluation.json
vision/reports/test_classification_report.txt
vision/reports/test_confusion_matrix.png
vision/reports/tta/test_evaluation.json
vision/reports/tta/test_confusion_matrix.png
vision/reports/class_distribution.json
vision/reports/duplicate_images.json
vision/reports/modelscope_subset_manifest.csv
vision/reports/modelscope_processed_manifest.csv
vision/reports/modelscope_split_summary.json
```

## 验收状态

- [x] 四分类数据下载、映射与固定划分完成
- [x] 最终数据审计完成，跨划分重复为 0
- [x] ResNet18 续训、早停与 checkpoint 保存完成
- [x] 验证集、独立 test 与 TTA 报告完成
- [x] 模型权重可在 CPU 环境加载并推理
- [x] 前端/后端推理接口与降级状态已封装
- [x] 评估证据、数据 manifest 与模型 SHA256 已保留
- [x] 用户提供校园场景参考图已逐张复测并记录来源边界
- [ ] 最终功能演示视频由团队录制并验收
