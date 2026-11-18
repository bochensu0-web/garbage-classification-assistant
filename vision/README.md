# Vision Module

视觉分类模块负责将输入垃圾图片识别为四个统一类别之一，并向后续前端或大模型模块返回类别和置信度。

## Target Classes

内部接口统一使用英文类别代码，展示时再转换为中文名称：

| Code | 中文名称 |
| --- | --- |
| recyclable | 可回收物 |
| hazardous | 有害垃圾 |
| kitchen | 厨余垃圾 |
| other | 其他垃圾 |

## Directory Structure

```text
vision/
├─ configs/
│  ├─ labels.json
│  ├─ class_mapping.example.json
│  └─ train_config.json
├─ data/
│  ├─ raw/
│  └─ processed/
├─ outputs/
│  ├─ checkpoints/
│  ├─ reports/
│  └─ figures/
├─ tests/
├─ __init__.py
├─ requirements.txt
└─ README.md
```

## Planned Workflow

1. 将原始图片数据集放入 `vision/data/raw/`。
2. 复制 `vision/configs/class_mapping.example.json` 为 `vision/configs/class_mapping.json`。
3. 根据真实原始目录名，人工确认每个目录对应的四分类目标类别。
4. 运行数据准备脚本，将原始图片整理到 `vision/data/processed/`。
5. 使用 PyTorch CPU 训练 ResNet18 四分类模型。
6. 使用独立评估脚本生成真实评估报告。
7. 使用推理接口为前端提供单图预测结果。

## Dataset Preparation

ModelScope 官方流式补充数据（只使用有标签的 `train`，不会下载完整 Parquet）：

```cmd
python -m vision.scripts.download_modelscope_subset --dry-run
python -m vision.scripts.download_modelscope_subset --target-per-class 1200 --seed 42
```

该命令把缓存限制在 `vision/data/downloads/garbage_competition/cache/`，图片保存到
`vision/data/raw/modelscope_garbage_competition/train/<category>/`，并生成可断点续跑的
`vision/reports/modelscope_subset_manifest.csv`。数据集标签必须带官方四大类前缀，未知前缀会停止下载。

对下载子集执行只读质量审计（损坏文件、精确重复、尺寸、模式、低清晰度候选和人工抽样网格）：

```cmd
python -m vision.scripts.audit_modelscope_subset --seed 42
```

审计报告保存在 `vision/reports/garbage_competition_audit.json`、
`vision/reports/garbage_competition_audit.md` 和 `vision/reports/dataset_samples/`。低清晰度和极端比例项目是人工复核候选，不会被脚本自动删除。

使用分层 `70/15/15` 构建训练、验证和独立测试集。先运行 dry-run；正式生成默认拒绝覆盖现有 `vision/data/processed/`：

```cmd
python -m vision.scripts.build_modelscope_splits --dry-run --seed 42
python -m vision.scripts.build_modelscope_splits --force --seed 42
```

本轮每个原始类别 1200 张，输出为每类 840 张 train、180 张 val、180 张 test。正式命令会复制文件并生成
`vision/reports/modelscope_processed_manifest.csv` 与 `vision/reports/modelscope_split_summary.*`。

```cmd
python -m vision.scripts.prepare_dataset --dry-run
python -m vision.scripts.prepare_dataset --force
```

## Smoke Test Training

冒烟测试只跑很少样本和 1 个 epoch，用于确认代码链路，不代表真实模型效果：

```cmd
python -m vision.train --smoke-test --max-train-samples 32 --max-val-samples 16 --batch-size 4
```

冒烟训练会把检查点和报告隔离保存到 `vision/checkpoints/smoke_test/` 与
`vision/reports/smoke_test/`，不会覆盖正式 `best_model.pt`。

## Full Training

正式训练默认使用 CPU 友好的 ResNet18 迁移学习配置。若本机无法下载预训练权重，可追加 `--no-pretrained` 先跑通流程。

```cmd
python -m vision.train --config vision/configs/train_config.json --data-dir vision/data/processed
```

默认使用 AdamW、类别权重、基于验证准确率的 `ReduceLROnPlateau`，先冻结骨干网络，随后只解冻 `layer4` 微调。
每轮记录训练/验证 loss、accuracy、学习率、当前最佳验证准确率和耗时；训练环境可生成最佳权重与中间恢复权重。提交目录只保留
`vision/checkpoints/best_model.pt`、`vision/reports/training_history.csv` 与两张训练曲线，避免重复提交 112MB 权重。

如需续训或加载已有权重继续训练：

```cmd
python -m vision.train --resume vision/checkpoints/best_model.pt --reset-optimizer
```

若要在第二阶段解冻 `layer4` 微调：

```cmd
python -m vision.train --unfreeze-layer4
```

## Evaluation

```cmd
python -m vision.evaluate --checkpoint vision/checkpoints/best_model.pt --data-dir vision/data/processed
```

正式模型确定后，使用从未参与调参的数据进行独立测试评估：

```cmd
python -m vision.evaluate --checkpoint vision/checkpoints/best_model.pt --data-dir vision/data/processed --split test
```

测试报告使用 `test_` 文件名前缀，避免覆盖验证集报告。

评估会生成：

- `vision/reports/evaluation.json`
- `vision/reports/classification_report.txt`
- `vision/reports/confusion_matrix.png`
- `vision/reports/misclassified/`

## Frontend Prediction API

前端可以直接调用公共函数 `predict_image`，输入图片路径、图片字节流或 `PIL.Image.Image`：

```python
from vision.predict import predict_image

result = predict_image("path/to/image.jpg")
print(result["category"])
print(result["category_zh"])
print(result["confidence"])
```

返回值是 JSON 可序列化字典：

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

当最高置信度低于 `0.60` 时，结果会额外包含：

```json
{"warning": "识别结果置信度较低，建议重新拍摄或人工确认"}
```

命令行测试：

```cmd
python -m vision.predict --image path\to\image.jpg --checkpoint vision\checkpoints\best_model.pt
```

## Notes

- 本模块默认支持 Windows 和纯 CPU 环境。
- 路径处理应使用 `pathlib`。
- 不自动下载未知数据集。
- 不提交原始数据、处理后数据或模型权重。
- 正式训练指标和交接结论来自真实训练/评估输出，详见 `vision/reports/` 和 `vision/HANDOFF.md`。
