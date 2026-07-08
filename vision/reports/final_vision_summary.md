# Vision Module Final Summary

负责人：苏博晨

## 任务目标

视觉模块负责输入一张垃圾图片，输出四分类类别和置信度，供前端展示和大模型讲解模块继续使用。

固定类别顺序：

1. `recyclable` - 可回收物
2. `hazardous` - 有害垃圾
3. `kitchen` - 厨余垃圾
4. `other` - 其他垃圾

## 完成内容

- 下载并整理公开垃圾图片数据集
- 建立 `vision/data/raw/` 和 `vision/data/processed/` 数据结构
- 实现数据检查、类别映射、损坏图片检查和 8:2 分层划分
- 使用 PyTorch 和 torchvision 实现 ResNet18 迁移学习四分类模型
- 支持 CPU 环境训练，默认 `num_workers=0`
- 支持冻结 backbone 和解冻 `layer4` 微调
- 保存 `best_model.pt` 和 `last_model.pt`
- 实现独立评估脚本，输出 accuracy、precision、recall、F1、混淆矩阵
- 实现前端调用接口 `predict_image`
- 完成单元测试和冒烟测试

## 数据集情况

```text
raw: 每类 400 张，共 1600 张
train: 每类 320 张，共 1280 张
val: 每类 80 张，共 320 张
```

数据检查结果：

```text
损坏图片：0
未知目录：0
非图片文件：3 个，已跳过
类别不平衡：无
```

## 正式训练

训练环境：

```text
Windows 11
Python 3.11
PyTorch 2.12.1+cpu
torchvision 0.27.1+cpu
CUDA: False
```

训练策略：

```text
模型：ResNet18
预训练权重：ImageNet
图像尺寸：224
batch size：16
num_workers：0
优化器：AdamW
损失函数：CrossEntropyLoss + class weights
```

阶段一：

```text
冻结 backbone
训练分类头 5 epoch
learning rate = 0.001
最佳 val accuracy = 0.7063
```

阶段二：

```text
加载阶段一最佳 checkpoint
解冻 layer4 微调
learning rate = 0.0001
早停于第 4 epoch
最佳 val accuracy = 0.7500
```

## 最终评估结果

```text
accuracy: 0.7500
```

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| recyclable | 0.7273 | 0.6000 | 0.6575 | 80 |
| hazardous | 0.7590 | 0.7875 | 0.7730 | 80 |
| kitchen | 0.8172 | 0.9500 | 0.8786 | 80 |
| other | 0.6795 | 0.6625 | 0.6709 | 80 |

混淆矩阵：

| Actual \ Predicted | recyclable | hazardous | kitchen | other |
| --- | ---: | ---: | ---: | ---: |
| recyclable | 48 | 7 | 7 | 18 |
| hazardous | 10 | 63 | 2 | 5 |
| kitchen | 1 | 1 | 76 | 2 |
| other | 7 | 12 | 8 | 53 |

分析：

- `kitchen` 类识别效果最好，召回率达到 `0.9500`
- `hazardous` 类表现较稳定，F1 为 `0.7730`
- `recyclable` 和 `other` 存在较多混淆，是后续优化重点
- 当前模型已达到课程项目演示可用水平

## 前端调用方式

```python
from vision.predict import predict_image

result = predict_image("path/to/image.jpg")
print(result["category"])
print(result["category_zh"])
print(result["confidence"])
```

返回示例：

```json
{
  "category": "recyclable",
  "category_zh": "可回收物",
  "confidence": 0.9231,
  "top_k": [
    {
      "category": "recyclable",
      "category_zh": "可回收物",
      "confidence": 0.9231
    }
  ],
  "model_version": "resnet18-v1"
}
```

## 生成文件

模型权重：

```text
vision/checkpoints/best_model.pt
vision/checkpoints/last_model.pt
```

评估报告：

```text
vision/reports/evaluation.json
vision/reports/classification_report.txt
vision/reports/formal_training_history.csv
vision/reports/training_curves.png
vision/reports/confusion_matrix.png
vision/reports/misclassified/
vision/reports/demo_prediction_samples.csv
vision/reports/final_vision_summary.md
```

演示样例：

```text
固定抽取验证集每类前 2 张，共 8 张
预测正确：8 / 8
结果文件：vision/reports/demo_prediction_samples.csv
```

交接文档：

```text
vision/HANDOFF.md
```

## 最终验收清单

- [x] 数据准备完成
- [x] 训练集和验证集划分完成
- [x] ResNet18 迁移学习训练完成
- [x] 最佳模型 checkpoint 已生成
- [x] 独立评估报告已生成
- [x] 混淆矩阵图片已生成
- [x] 推理接口已封装
- [x] 前端可直接调用 `predict_image`
- [x] 单元测试通过
- [x] 数据和模型权重不提交 Git
- [ ] 与前端完成真实联调
- [ ] 准备 5 到 8 张校园实拍演示图
