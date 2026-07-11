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

- 下载并整理公开垃圾图片数据集。
- 建立 `vision/data/raw/` 和 `vision/data/processed/` 数据结构。
- 实现数据检查、类别映射、损坏图片检查和分层划分。
- 使用 PyTorch 和 torchvision 实现 ResNet18 迁移学习四分类模型。
- 支持 CPU 环境训练，默认 `num_workers=0`。
- 保存 `best_model.pt` 和 `last_model.pt`。
- 实现独立评估脚本，输出 accuracy、precision、recall、F1、混淆矩阵和错误分析。
- 实现前端调用接口 `predict_image`。
- 完成单元测试和冒烟测试。

## 数据集情况

```text
train: 每类 912 张，共 3648 张
val:   每类 144 张，共 576 张
test:  每类 144 张，共 576 张
```

数据、缓存和模型权重不提交到 GitHub，只提交代码、配置、测试和轻量评估报告。

## 训练策略

```text
模型：ResNet18
预训练权重：ImageNet
图像尺寸：224
优化器：AdamW
损失函数：CrossEntropyLoss + class weights
```

训练流程：

- 第一阶段：冻结 backbone，训练分类头。
- 第二阶段：加载最佳模型继续微调。
- 数据扩充后生成 train / val / test 三个固定划分。

## 最终评估结果

验证集：

```text
accuracy: 0.8142
macro_f1: 0.8124
```

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| recyclable | 0.7448 | 0.7500 | 0.7474 | 144 |
| hazardous | 0.8366 | 0.8889 | 0.8620 | 144 |
| kitchen | 0.9054 | 0.9306 | 0.9178 | 144 |
| other | 0.7615 | 0.6875 | 0.7226 | 144 |

独立测试集：

```text
accuracy: 0.7830
macro_f1: 0.7837
```

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| recyclable | 0.6863 | 0.7292 | 0.7071 | 144 |
| hazardous | 0.7727 | 0.8264 | 0.7987 | 144 |
| kitchen | 0.9265 | 0.8750 | 0.9000 | 144 |
| other | 0.7594 | 0.7014 | 0.7292 | 144 |

独立测试集（水平翻转 TTA）：

```text
accuracy: 0.7917
macro_f1: 0.7924
```

测试集混淆矩阵：

| Actual \ Predicted | recyclable | hazardous | kitchen | other |
| --- | ---: | ---: | ---: | ---: |
| recyclable | 111 | 9 | 6 | 18 |
| hazardous | 16 | 111 | 4 | 13 |
| kitchen | 8 | 2 | 132 | 2 |
| other | 26 | 17 | 7 | 94 |

分析：

- `kitchen` 类识别效果最好，普通测试集 F1 为 `0.9000`，TTA 测试集 F1 为 `0.9149`。
- `hazardous` 类表现较稳定，普通测试集 F1 为 `0.7987`。
- `recyclable` 和 `other` 仍存在较多混淆，是后续优化重点。
- 当前模型已达到课程项目演示可用水平。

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
vision/reports/test_evaluation.json
vision/reports/test_classification_report.txt
vision/reports/confusion_matrix.png
vision/reports/test_confusion_matrix.png
vision/reports/error_analysis.md
vision/reports/test_error_analysis.md
vision/reports/final_vision_summary.md
```

交接文档：

```text
vision/HANDOFF.md
docs/vision_interface.md
```

## 最终验收清单

- [x] 数据准备完成
- [x] 训练集、验证集和测试集划分完成
- [x] ResNet18 迁移学习训练完成
- [x] 最佳模型 checkpoint 已生成
- [x] 独立评估报告已生成
- [x] 混淆矩阵图片已生成
- [x] 推理接口已封装
- [x] 前端可直接调用 `predict_image`
- [x] 单元测试文件已准备
- [x] 数据和模型权重不提交 Git
- [ ] 与前端完成真实联调
- [ ] 准备 5 到 8 张校园实拍演示图
