# 最终数据集审计状态

生成时间：2026-08-14（重新下载并重新划分后的最终审计）

## 数据规模

- 数据来源：ModelScope `swift/garbage_competition`（官方 train 划分，流式下载）
- 总计 4800 张，四类各 1200 张
- 划分（随机种子 42）：train 3360（840/类）、val 720（180/类）、test 720（180/类）

## 审计结果（`python -m vision.scripts.audit_dataset`）

- 类别映射正确：是
- 损坏/不可读图片：0
- 非图片文件：0
- 重复图片组：0
- 跨划分重复组：0
- 异常图片（极端长宽比）：2（均为可读 JPEG，非损坏）
- 数据集 manifest SHA256：`ec2b4e4229bec49ebd8c9636b9f2715477530fa7d4fee70fba3fcf1519fc8863`
- 是否适合训练：是（映射正确、无跨划分重复、无空类）

独立 test 集在训练前锁定，未参与模型选择或调参。

两张极端长宽比候选分别位于 `train/other`（600×175）和 `test/kitchen`（480×1539）。审计只将其标记为人工复核候选，没有自动删除或改写数据。

## 随包证据

- `vision/reports/modelscope_subset_manifest.csv`：4,800 条下载记录
- `vision/reports/modelscope_processed_manifest.csv`：处理后划分与来源映射
- `vision/reports/modelscope_split_summary.json` / `.md`：固定划分数量
- `vision/reports/class_distribution.json` / `.md`：类别分布、异常与 manifest hash
- `vision/reports/duplicate_images.json` / `.md`：精确重复与跨划分重复审计

原始图片与 `vision/data/processed/` 不进入最终提交包；上述轻量证据随源码保留。
