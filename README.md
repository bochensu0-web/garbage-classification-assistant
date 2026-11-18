# 智能垃圾分类助手（Garbage Classification Assistant）

[![CI](https://github.com/bochensu0-web/garbage-classification-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/bochensu0-web/garbage-classification-assistant/actions/workflows/ci.yml)

创新应用综合实训项目：打通 **“图片上传 → ResNet18 四分类推理 → 置信度分级校验 → 千问 RAG 知识库讲解与多轮追问 → 离线规则兜底”** 全链路，支持纯 CPU 与本地离线环境稳定运行。

---

## 核心特性

- **真实 CNN 四分类推理（`vision/`）**
  - 基于 PyTorch ResNet18 迁移学习（冻结主干 + 解冻 `layer4` 微调），统一输出 `recyclable`（可回收物）、`hazardous`（有害垃圾）、`kitchen`（厨余垃圾）、`other`（其他垃圾）四类及 Top-K 置信度。
  - 在 ModelScope `swift/garbage_competition` 4,800 张分层数据集（`train` 3,360 / `val` 720 / 独立 `test` 720）上达到验证集 **89.17%** Accuracy，独立测试集 **87.92%** Accuracy / **87.78%** Macro F1。
  - **诚实健康探针**：缺少模型权重或依赖时 `/api/health` 如实报告 `CHECKPOINT_NOT_FOUND` / `DEPENDENCY_MISSING`，绝不伪造模拟分类结果。
- **大模型 + RAG 分类讲解与离线兜底（`llm_service/`）**
  - 在线模式基于通义千问（`qwen-plus`）与 Chroma 本地向量库检索《生活垃圾分类标志》（`00_national_standard.md`）与高频易错问答（`05_faq.md`），输出分类依据、投放步骤与引用来源，支持结合上下文追问（如“沾了油的纸箱还算可回收物吗？”）。
  - 未配置 API Key、向量库未构建或外部接口异常时，自动平滑切换至确定性离线规则引擎（`offline_rules`），保证有来源、可追问、不中断。
- **前端工作台与服务端安全加固（`index.html` / `app.js` / `server.py`）**
  - 原生响应式单页交互，支持拖拽/选图、示例图体验、三级置信度提示（`>=0.80` 高置信度、`[0.60, 0.80)` 中置信度、`<0.60` 低置信度暂缓定性）与快捷追问。
  - 服务端内置静态资源严格白名单（同时覆盖 `GET` 与 `HEAD`）、目录穿越阻断、请求体大小上限校验（图片 `10MB` / 问答 `64KB`）、Pillow 像素炸弹限额与稳定错误码。

---

## 目录结构

```text
garbage-classification-assistant/
├── final_server.py               # 最终统一启动入口（默认监听 127.0.0.1:4175）
├── final_integration.py          # A(视觉) + B(LLM/RAG) + C(Web) 联调适配层
├── integration_backend.py        # 类别映射、置信度校验与降级封装
├── server.py                     # HTTP 服务、API 路由与静态白名单防护
├── index.html / styles.css       # 前端界面与视觉样式系统
├── app.js / logic.js             # 前端状态机、异步防竞态交互与分类规则逻辑
├── assets/                       # 四分类图标与本地化前端静态资源
├── demo_samples/                 # 前端一键体验示例图片
├── vision/                       # A 模块：ResNet18 数据审计、训练、评估、推理与健康检查
│   ├── configs/                  # 标签顺序、类别映射与训练超参配置
│   ├── checkpoints/              # 放置 best_model.pt 正式模型权重（不入 Git）
│   ├── scripts/                  # ModelScope 子集下载、去重审计与 70/15/15 分层划分
│   ├── reports/                  # 训练曲线、混淆矩阵、独立测试与 TTA 评估报告
│   └── tests/                    # 视觉模块单元测试
├── llm_service/                  # B 模块：千问客户端、Chroma 知识库、RAG 与离线规则引擎
│   └── data/raw/                 # 国家标准与常见易混垃圾 FAQ 原始语料
├── tests/                        # 全链路集成测试、安全回归测试与 Node.js 前端行为测试
├── docs/                         # 接口说明、配置指南、数据来源说明与验收报告
├── run_checks.py                 # 一键运行语法检查 + Python 测试 + Node.js 测试 + 健康自检
├── requirements.txt              # 基础运行依赖（视觉推理 + 离线问答）
└── requirements-full.txt         # 完整依赖（含在线 LLM + ChromaDB 向量检索）
```

---

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 仅需视觉分类 + 离线知识问答：
pip install -r requirements.txt

# 如需启用在线通义千问 + Chroma RAG：
pip install -r requirements-full.txt
```

### 2. 准备视觉模型权重（`best_model.pt`）

由于完整训练检查点（含优化器状态约 `112MB`）超出 GitHub 单文件限制，仓库默认不直接提交二进制权重：

1. 将已训练的 `best_model.pt` 放入 `vision/checkpoints/best_model.pt`（详见 [`vision/checkpoints/PLACE_BEST_MODEL_HERE.txt`](vision/checkpoints/PLACE_BEST_MODEL_HERE.txt) 与 [`vision/HANDOFF.md`](vision/HANDOFF.md)）。
2. 运行健康检查确认权重与推理链路正常：
   ```bash
   python -m vision.health
   ```
   *(若需从零复现训练，参见 [`vision/README.md`](vision/README.md)。)*

### 3. （可选）配置在线千问 + 构建 RAG 向量库

```bash
cp llm_service/.env.example llm_service/.env
# 在 llm_service/.env 中填入 DASHSCOPE_API_KEY（或 LLM_API_KEY）
python -m llm_service.knowledge_base
```

不配置 `.env` 时系统默认以 `offline_rules` 模式运行，所有问答与追问功能离线可用。

### 4. 启动服务

```bash
python final_server.py --host 127.0.0.1 --port 4175
```

打开浏览器访问 `http://127.0.0.1:4175/`（Windows 下配置好 `.venv` 与权重后也可直接运行 `start.bat`）。

---

## 自动化测试与验收检查

项目提供统一验证脚本 `run_checks.py`，覆盖字节码编译检查、Python 单元/集成/安全回归测试与 Node.js 前端状态机测试：

```bash
python run_checks.py
```

也可分别执行：

```bash
python -m unittest discover -s tests -p "test_*.py" -v
python -m unittest discover -s vision/tests -p "test_*.py" -v
node --test tests/logic.test.js tests/ui-structure.test.js tests/app-behavior.test.js
```

---

## 文档索引

- 接口契约说明：[`docs/API_REFERENCE.md`](docs/API_REFERENCE.md)
- 环境变量与配置说明：[`docs/CONFIGURATION.md`](docs/CONFIGURATION.md)
- 视觉模块训练与交接：[`vision/README.md`](vision/README.md) · [`vision/HANDOFF.md`](vision/HANDOFF.md) · [`vision/reports/final_vision_summary.md`](vision/reports/final_vision_summary.md)
- 数据集来源与合规说明：[`docs/数据集来源说明.md`](docs/数据集来源说明.md) · [`docs/DATASET_AUDIT_STATUS.md`](docs/DATASET_AUDIT_STATUS.md)
- 完成与测试报告：[`docs/FINAL_COMPLETION_REPORT.md`](docs/FINAL_COMPLETION_REPORT.md) · [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md)

## License

MIT — 见 [`LICENSE`](LICENSE)。
