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

## Notes

- 本模块默认支持 Windows 和纯 CPU 环境。
- 路径处理应使用 `pathlib`。
- 不自动下载未知数据集。
- 不提交原始数据、处理后数据或模型权重。
- 当前 README 不包含准确率或实验结论；这些内容只能由真实训练和评估结果生成。

