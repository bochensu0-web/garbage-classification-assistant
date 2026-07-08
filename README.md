# Garbage Classification Assistant

垃圾分类智能助手小组项目。

## Project Overview

本项目对应“创新应用综合实训”中的环保主题应用，目标是构建一个面向校园场景的垃圾分类智能助手：用户上传或拍摄一张垃圾图片后，系统先由视觉分类模块判断其属于可回收物、有害垃圾、厨余垃圾或其他垃圾，再将分类结果交给大模型与 RAG 模块生成可解释、可追问、带规则依据的投放建议，最后由前端统一展示。

一句话定义：拍一张垃圾照片，系统识别类别、解释原因、给出投放建议，并支持继续追问分类规则。

## Team

| 姓名 | 角色 | 负责模块 |
| --- | --- | --- |
| 苏博晨 | A · 视觉负责人 | 数据准备、CNN 微调、分类接口 |
| 林鸿硕 | B · 大模型与 RAG 负责人 | Prompt 设计、知识库、RAG 溯源问答、流程编排 |
| 陈玉熙 | C · 前端与集成负责人 | 界面、联调、测试、文档与答辩 |

## Architecture

```
拍照上传                CNN 图像分类            大模型 + RAG             结果与追问
陈玉熙 · 前端  ────→  苏博晨 · 视觉  ────→  林鸿硕 · 大模型  ────→  陈玉熙 · 前端
                         │
                         └── 分类规则知识库（林鸿硕 · 维护）
```

## Modules

### `vision/` — 苏博晨 · 视觉分类模块 ✅ 95%

输入垃圾图片，输出四分类结果和置信度，供前端展示和大模型讲解使用。

**当前状态：** 核心功能已完成，待与前端联调。

**完成内容：**

- 公开垃圾分类数据集下载与整理（4类 × 400张 = 1600张）
- 数据检查与 8:2 分层划分（train 1280 / val 320）
- ResNet18 迁移学习（两阶段训练：冻结 backbone → 解冻 layer4 微调）
- 最终验证集准确率 **75.00%**
- 独立评估脚本（accuracy / precision / recall / F1 / 混淆矩阵 / 误分类样例）
- 前端推理接口封装（见下方接口说明）
- 单元测试覆盖（数据准备、模型、checkpoint、推理）

**未完成：**

- 准备 5~8 张校园实拍演示图
- 与前端完成真实上传组件联调

**文件结构：**

```text
vision/
├── configs/          # labels.json, class_mapping.json, train_config.json
├── data/             # raw/ + processed/ (不提交 Git)
├── checkpoints/      # best_model.pt, last_model.pt (不提交 Git)
├── reports/          # 评估报告、混淆矩阵、训练曲线、误分类样例
├── tests/            # 单元测试
├── scripts/          # 数据准备脚本
├── dataset.py        # Dataset 类与划分逻辑
├── model.py          # ResNet18 四分类模型
├── train.py          # 训练脚本
├── evaluate.py       # 评估脚本
├── predict.py        # 推理接口（前端调用入口）
├── utils.py          # 工具函数
├── requirements.txt
├── README.md
└── HANDOFF.md        # 交接文档
```

### `llm/` — 林鸿硕 · 大模型与 RAG 模块 🔜 待开发

### `frontend/` — 陈玉熙 · 前端与集成模块 🔜 待开发

---

## 接口约定

三人在开发前统一接口格式，各模块开发时先用示例数据自测，中期由陈玉熙统一对接。

### 接口 1：图像分类接口

**提供方：苏博晨 → 调用方：陈玉熙（前端）**

#### Python 函数调用（推荐）

```python
from vision.predict import predict_image

# 输入：图片路径 / bytes / PIL.Image
result = predict_image("path/to/image.jpg")

# 也可以直接传前端上传的字节流
result = predict_image(uploaded_file_bytes)
```

#### 输入格式

| 类型 | 说明 |
| --- | --- |
| `str` / `Path` | 图片文件路径 |
| `bytes` | 图片字节流（前端上传文件直接传入） |
| `PIL.Image.Image` | PIL 图片对象 |

#### 输出格式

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
    },
    {
      "category": "hazardous",
      "category_zh": "有害垃圾",
      "confidence": 0.0452
    },
    {
      "category": "kitchen",
      "category_zh": "厨余垃圾",
      "confidence": 0.0217
    },
    {
      "category": "other",
      "category_zh": "其他垃圾",
      "confidence": 0.0100
    }
  ],
  "model_version": "resnet18-v1"
}
```

#### 最低约定字段

前端和大模型模块最少可以只依赖这两个字段：

```json
{
  "category": "recyclable",
  "confidence": 0.9231
}
```

`category` 为四分类英文代码（`recyclable` / `hazardous` / `kitchen` / `other`），`confidence` 为 0~1 之间的浮点数。

#### CLI 测试（可选）

```cmd
python -m vision.predict --image path\to\image.jpg --checkpoint vision\checkpoints\best_model.pt
```

#### 异常处理

| 异常类型 | 触发条件 |
| --- | --- |
| `CheckpointError` | checkpoint 文件不存在或格式错误 |
| `ImageInputError` | 图片路径不存在、文件损坏、字节流为空、不支持的类型 |

---

### 接口 2：讲解生成接口

**提供方：林鸿硕 → 调用方：陈玉熙（前端）**

前端将分类结果中的 `category` 和 `confidence` 传给大模型模块，生成讲解文本。

| 字段 | 提供方 | 说明 |
| --- | --- | --- |
| `category` | 苏博晨（接口1输出） | 四分类英文代码 |
| `confidence` | 苏博晨（接口1输出） | 0~1 置信度 |

> 详细接口协议由林鸿硕定义，此处只标注 Vision 模块需要传递的字段。

### 接口 3：追问 / RAG 问答接口

**提供方：林鸿硕 → 调用方：陈玉熙（前端）**

与 Vision 模块无直接关系，此处列全仅供团队参考。详细协议由林鸿硕定义。

---

## 四分类类别

| Code | 中文名称 |
| --- | --- |
| recyclable | 可回收物 |
| hazardous | 有害垃圾 |
| kitchen | 厨余垃圾 |
| other | 其他垃圾 |

---

## 里程碑与验收标准

| 里程碑 | 责任人 | 状态 |
| --- | --- | :--: |
| M1 方案与环境就绪 | 三人共同 | ✅ |
| M2 分类模型可用 | 苏博晨 | ✅ |
| M3 问答模块可用 | 林鸿硕 | 🔜 |
| M4 系统联调完成 | 陈玉熙（三人配合） | 🔜 |
| M5 结项交付 | 三人共同 | 🔜 |

---

## Notes

- 原始数据集、处理后的训练/验证数据、模型权重和本地密钥均不提交到 Git。
- 路径处理统一使用 `pathlib`。
- 默认支持 Windows 和纯 CPU 环境。
- 各模块详细说明见各自目录下的 README 或 HANDOFF 文档。
