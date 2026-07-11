# Garbage Classification Assistant

垃圾分类智能助手小组项目，对应“创新应用综合实训”的环保主题应用。

## 项目概述

本项目目标是构建一个面向校园场景的垃圾分类智能助手：用户上传或拍摄一张垃圾图片后，系统先由视觉分类模块判断其属于可回收物、有害垃圾、厨余垃圾或其他垃圾，再将分类结果交给大模型与 RAG 模块生成可解释、可追问、带规则依据的投放建议，最后由前端统一展示。

一句话定义：拍一张垃圾照片，系统识别类别、解释原因、给出投放建议，并支持继续追问分类规则。

## 团队分工

| 姓名 | 角色 | 负责模块 |
| --- | --- | --- |
| 苏博晨 | A · 视觉负责人 | 数据准备、CNN 微调、分类接口 |
| 林鸿硕 | B · 大模型与 RAG 负责人 | Prompt 设计、知识库、RAG 溯源问答、流程编排 |
| 陈玉熙 | C · 前端与集成负责人 | 界面、联调、测试、文档与答辩 |

## 总体流程

```text
拍照/上传图片
  -> CNN 图像分类（苏博晨）
  -> 大模型讲解 + RAG 溯源问答（林鸿硕）
  -> 前端展示识别结果、讲解和追问（陈玉熙）
```

## 当前仓库结构

```text
.
├─ docs/
│  └─ vision_interface.md          # 给前端/大模型同学的视觉接口说明
├─ vision/
│  ├─ configs/                     # 类别配置、训练配置
│  ├─ reports/                     # 轻量评估报告、曲线、混淆矩阵
│  ├─ scripts/                     # 数据下载、审计、划分、演示样例脚本
│  ├─ tests/                       # 单元测试
│  ├─ dataset.py                   # 数据集读取与划分逻辑
│  ├─ model.py                     # ResNet18 四分类模型
│  ├─ train.py                     # 训练脚本
│  ├─ evaluate.py                  # 评估脚本
│  ├─ predict.py                   # 前端调用的推理接口
│  ├─ HANDOFF.md                   # 视觉模块交接说明
│  └─ README.md                    # 视觉模块说明
├─ .gitignore
└─ README.md
```

以下内容不上传 GitHub：原始数据集、处理后的训练/验证/测试图片、模型权重、下载缓存、临时输出和本地密钥。

## 视觉模块状态

`vision/` 是苏博晨负责的视觉分类模块，输入一张垃圾图片，输出四分类结果和置信度。

当前完成度：核心功能已完成，待前端真实上传组件联调。

已完成内容：

- 数据下载、审计、整理和分层划分。
- ResNet18 迁移学习四分类训练。
- 独立评估脚本，输出 accuracy、precision、recall、F1、混淆矩阵和错误分析。
- 前端可调用接口 `predict_image(image)`。
- 路径、bytes、PIL 图片三种输入形式。
- 单元测试覆盖数据准备、模型构建、checkpoint 和推理输入。

当前处理集规模：

| Split | 每类数量 | 总数 |
| --- | ---: | ---: |
| train | 912 | 3648 |
| val | 144 | 576 |
| test | 144 | 576 |

当前评估结果：

| Split | Accuracy | Macro F1 |
| --- | ---: | ---: |
| val | 81.42% | 81.24% |
| test | 78.30% | 78.37% |
| test + TTA | 79.17% | 79.24% |

说明：`test + TTA` 使用水平翻转测试时增强，适合演示时提高稳定性。主要风险仍是可回收物与其他垃圾混淆；正式演示前需要准备 5 到 8 张校园实拍图片并提前试跑。

## 给队友的接口

视觉接口文档见 [docs/vision_interface.md](docs/vision_interface.md)。

最小调用示例：

```python
from vision.predict import predict_image

result = predict_image(uploaded_file_bytes)
print(result["category"])
print(result["confidence"])
```

最小返回字段：

```json
{
  "category": "recyclable",
  "confidence": 0.9231
}
```

## 运行方式

安装视觉模块依赖：

```bash
pip install -r vision/requirements.txt
```

训练：

```bash
python -m vision.train --config vision/configs/train_config.json --data-dir vision/data/processed
```

评估：

```bash
python -m vision.evaluate --checkpoint vision/checkpoints/best_model.pt --data-dir vision/data/processed --split test
```

命令行预测：

```bash
python -m vision.predict --image path/to/image.jpg --checkpoint vision/checkpoints/best_model.pt
```

## 未完成事项

- 前端真实上传组件联调。
- 大模型讲解接口与 RAG 问答接口接入。
- 准备校园实拍演示图片。
- 汇总最终答辩材料。
