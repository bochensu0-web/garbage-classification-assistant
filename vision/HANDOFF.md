# Vision Module Handoff

联系人：苏博晨

## 模块定位

`vision` 是垃圾分类智能助手中的视觉分类模块，负责接收垃圾图片并返回四分类结果与置信度，供前端和大模型模块继续使用。

固定类别顺序：

1. `recyclable` - 可回收物
2. `hazardous` - 有害垃圾
3. `kitchen` - 厨余垃圾
4. `other` - 其他垃圾

## 当前完成度

综合项目计划中的视觉模块交付要求，当前完成度约为 95%。

已完成：

- 项目骨架与配置文件
- 四分类标签与类别映射
- 真实数据下载与整理
- 数据检查、损坏图片检查、未知目录检查
- 8:2 分层划分为 ImageFolder 结构
- CPU 友好的 ResNet18 训练流程
- 冒烟训练与 checkpoint 保存
- 独立评估脚本
- 混淆矩阵与分类报告生成
- 前端可调用的 `predict_image` 推理接口
- 单元测试覆盖数据准备、模型构建、checkpoint、预测输入类型
- 正式 ResNet18 迁移学习训练
- 正式验证集评估报告

未完成或需要人工补齐：

- 尚未准备 5 到 8 张校园实拍典型演示图片。
- 尚未与前端做真实上传组件联调。

## 数据与目录

原始数据：

```text
vision/data/raw/
```

处理后数据：

```text
vision/data/processed/train/<category>/
vision/data/processed/val/<category>/
```

当前数据规模：

```text
train: 每类 912 张，共 3648 张
val:   每类 144 张，共 576 张
test:  每类 144 张，共 576 张
```

数据、缓存和模型权重已被 `.gitignore` 忽略，不应提交到 Git。

## 训练命令

冒烟测试，只验证链路：

```cmd
python -m vision.train --smoke-test --max-train-samples 100 --max-val-samples 40 --batch-size 8 --num-workers 0
```

正式训练建议：

```cmd
python -m vision.train ^
  --config vision/configs/train_config.json ^
  --data-dir vision/data/processed ^
  --epochs 10 ^
  --batch-size 16 ^
  --learning-rate 0.001 ^
  --num-workers 0
```

若无法下载预训练权重，可先临时加：

```cmd
--no-pretrained
```

第二阶段解冻 `layer4` 微调：

```cmd
python -m vision.train --unfreeze-layer4 --learning-rate 0.0001
```

## 评估命令

```cmd
python -m vision.evaluate --checkpoint vision/checkpoints/best_model.pt --data-dir vision/data/processed
```

评估输出：

```text
vision/reports/evaluation.json
vision/reports/classification_report.txt
vision/reports/confusion_matrix.png
vision/reports/misclassified/
```

## 正式模型结果

正式模型：

```text
vision/checkpoints/best_model.pt
```

训练方式：

- 第一阶段：ResNet18 预训练权重，冻结 backbone，训练分类头 5 个 epoch，学习率 `1e-3`
- 第二阶段：加载最佳模型继续微调，扩充训练数据并生成独立验证集和测试集评估
- 环境：Windows 11，Python 3.11，PyTorch CPU

验证集指标：

```text
accuracy: 0.8142
macro_f1: 0.8124

recyclable precision=0.7448 recall=0.7500 f1=0.7474 support=144
hazardous  precision=0.8366 recall=0.8889 f1=0.8620 support=144
kitchen    precision=0.9054 recall=0.9306 f1=0.9178 support=144
other      precision=0.7615 recall=0.6875 f1=0.7226 support=144
```

独立测试集指标：

```text
accuracy: 0.7830
macro_f1: 0.7837

recyclable precision=0.6863 recall=0.7292 f1=0.7071 support=144
hazardous  precision=0.7727 recall=0.8264 f1=0.7987 support=144
kitchen    precision=0.9265 recall=0.8750 f1=0.9000 support=144
other      precision=0.7594 recall=0.7014 f1=0.7292 support=144
```

独立测试集指标（水平翻转 TTA）：

```text
accuracy: 0.7917
macro_f1: 0.7924
```

测试集混淆矩阵（行是真实类别，列是预测类别）：

```text
               recyclable  hazardous  kitchen  other
recyclable             111          9        6     18
hazardous               16        111        4     13
kitchen                  8          2      132      2
other                   26         17        7     94
```

结论：

- `kitchen` 最容易识别，普通测试集 F1 为 `0.9000`，TTA 测试集 F1 为 `0.9149`
- `hazardous` 表现较稳定，普通测试集 F1 为 `0.7987`
- `recyclable` 与 `other` 仍有混淆，尤其 `other -> recyclable`
- 当前准确率已达到课程项目演示可用水平，但仍可通过补充校园实拍数据和扩充易混类别继续提升

## 前端调用接口

公共接口：

```python
from vision.predict import predict_image

result = predict_image(uploaded_file_bytes)
```

支持输入：

- `str` 图片路径
- `pathlib.Path`
- `bytes`
- `PIL.Image.Image`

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

最低接口约定字段：

```json
{
  "category": "recyclable",
  "confidence": 0.9231
}
```

## 测试命令

```cmd
python -m compileall vision
python -m unittest discover vision\tests -v
```

当前测试覆盖：

- 类别映射解析
- 未知目录报错
- 固定随机种子划分复现
- 模型输出维度
- backbone 冻结
- checkpoint 保存与加载
- 推理路径输入
- 推理 bytes 输入
- 推理 PIL 输入
- 错误图片输入
- 输出 JSON 字段与置信度范围

## 验收清单

代码与工程：

- [x] 只修改 `vision/`，不改 `llm/` 和 `frontend/`
- [x] 路径使用 `pathlib`
- [x] Windows CPU 环境可运行
- [x] `num_workers` 默认 0
- [x] 数据和权重不提交 Git
- [x] 所有主要脚本支持 `python -m`

数据：

- [x] 四类英文类别固定
- [x] 读取 `class_mapping.json`
- [x] 检查未知目录
- [x] 检查损坏图片
- [x] 生成 train/val ImageFolder 结构
- [x] 输出数据报告

训练：

- [x] ResNet18 四分类模型
- [x] 支持预训练权重
- [x] 支持冻结 backbone
- [x] 支持解冻 `layer4`
- [x] 支持 class weights
- [x] 保存 best/last checkpoint
- [x] checkpoint 保存类别顺序和预处理参数
- [x] 完成正式训练并取得可演示准确率

评估：

- [x] accuracy
- [x] precision / recall / F1
- [x] classification report
- [x] confusion matrix
- [x] 误分类样例保存
- [x] 基于正式模型生成最终评估结论

前端接口：

- [x] `predict_image(image, checkpoint_path=None, top_k=4)`
- [x] 支持路径、bytes、PIL
- [x] JSON 可序列化返回
- [x] 返回类别、中文类别、置信度
- [x] 模型缓存，避免重复加载
- [x] checkpoint 缺失、图片无效等清晰异常
- [ ] 与前端上传组件完成真实联调

答辩材料：

- [x] 有模块 README
- [x] 有交接说明
- [x] 有冒烟测试记录
- [ ] 准备 5 到 8 张校园实拍典型演示图
- [x] 准备正式评估指标和最终混淆矩阵截图
- [x] 准备“准确率不理想时”的降级说明

## 当前风险

1. 当前普通测试集准确率为 `0.7830`，TTA 测试集准确率为 `0.7917`，可演示但仍不是工业级模型。
2. 可回收物与其他垃圾仍有明显混淆。
3. 如果现场演示使用校园实拍图，建议提前用 5 到 8 张图片试跑，避免图像风格差异导致误判。
4. CPU 训练较慢，如需继续提升，优先补充数据和微调 `layer4`，不要直接换 ResNet50。

## 建议下一步

1. 选 5 到 8 张典型校园图片做前端演示。
2. 和前端确认 `predict_image` 返回字段。
3. 做一次端到端联调：上传图片 -> 视觉分类 -> 大模型讲解 -> 前端展示。
4. 最终提交代码文件，不提交 `vision/data/` 和 `vision/checkpoints/`。
