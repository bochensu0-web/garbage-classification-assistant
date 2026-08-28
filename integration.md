# 角色B 联调文档

> 本文档供角色A（CNN）和角色C（前端）与角色B（LLM+RAG+Agent）联调时使用。

---

## 1. 模块概述

角色B 模块对外暴露一个统一入口函数 `handle()`。所有调用方只需 `import` 并调用该函数即可。

**核心能力：**

| 能力 | 说明 |
|------|------|
| 分类讲解 | 接收 CNN 识别结果，生成"为什么属于该类 + 投放建议" |
| 自由问答 | 用户直接打字提问，RAG 检索后回答 |
| 追问 | 用户看了解释后继续追问（如"那沾了油的呢"），感知对话上下文 |
| 溯源 | 所有回答附带知识库来源出处 |
| 兜底 | API 异常或无关输入时，返回友好提示，不崩溃 |

---

## 2. 环境准备（角色A/C 都需要）

### 2.1 依赖

Python 3.10+，手动安装依赖：

```bash
pip install -r llm_service/requirements.txt
```

### 2.2 API Key

将 `llm_service/.env.example` 复制为 `llm_service/.env`，填入 Key：


模型切换

### 2.3 知识库构建（一次性）

```bash
python -c "from llm_service.knowledge_base import build_knowledge_base; build_knowledge_base('./llm_service/data/raw', './llm_service/data/chroma_db')"
```

构建后生成 `data/chroma_db/` 目录。之后启动无需重新构建。

### 2.4 验证

```bash
python -m unittest tests.test_agent -v
```

6 条测试全部 PASS 即环境就绪。

---

## 3. 接口说明

### 3.1 函数签名

```python
from llm_service.agent import handle
from llm_service.models import LLMResponse

def handle(user_input: str, history: dict | None = None) -> LLMResponse
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `user_input` | `str` | 用户输入文本。CNN 结果或自由提问，见 3.2 |
| `history` | `dict` 或 `None` | 可选。追问时传入上一轮上下文，见 3.3 |

### 3.2 user_input 格式

**场景一：CNN 分类后请求讲解（角色C 负责拼接）**

```python
user_input = f"识别结果：类别为{cnn_category}，置信度{cnn_confidence}，请解释"
```

示例：`"识别结果：类别为塑料瓶，置信度0.95，请解释"`

**场景二：用户自由提问**

直接传入用户原始输入。

示例：`"旧电池属于什么垃圾？"`

### 3.3 history 格式（追问场景）

当用户基于上一轮回答继续追问时，传入 `history`：

```python
history = {
    "category": "纸箱",              # 上一轮的分类结果
    "explanation": "纸箱属于可回收物..."  # 上一轮的回答（前100字即可）
}
```

### 3.4 返回值

```python
@dataclass
class LLMResponse:
    category: str          # 垃圾分类类别
    explanation: str       # 分类解释
    disposal_tips: str     # 投放建议
    sources: list[str]     # 知识库来源文件名
    status: str            # "ok" | "low_confidence" | "fallback"
```

| status | 含义 | 前端处理建议 |
|--------|------|-------------|
| `"ok"` | 正常响应 | 直接展示 |
| `"low_confidence"` | CNN 置信度 < 0.4 | 展示内容前加黄色警告："识别结果可能存在偏差，仅供参考" |
| `"fallback"` | API 异常 | 展示兜底文案即可，无需重试 |


## 4. 调用示例

### 4.1 分类讲解（无追问）

```python
from llm_service.agent import handle

# 角色A 输出 category="塑料瓶", confidence=0.95
# 角色C 拼接字符串后调用
response = handle("识别结果：类别为塑料瓶，置信度0.95，请解释")

print(response.status)         # "ok"
print(response.category)       # "塑料瓶"
print(response.explanation)    # "塑料瓶属于可回收物，材质为PET，回收价值高..."
print(response.disposal_tips)  # "清空液体，压扁后投入可回收物桶..."
print(response.sources)        # ["01_recyclable.md", "05_faq.md"]
```

### 4.2 自由问答

```python
response = handle("旧电池属于什么垃圾？")

print(response.category)       # "有害垃圾/其他垃圾（视类型而定）"
print(response.explanation)    # "纽扣电池、手机电池等含有重金属，属于有害垃圾；普通5号/7号碱性电池已无汞化，多数城市归为其他垃圾..."
print(response.sources)        # ["02_hazardous.md", "05_faq.md", "04_other_waste.md"]
```

### 4.3 追问（完整两轮）

```python
# 第一轮：CNN 分类
r1 = handle("识别结果：类别为纸箱，置信度0.95，请解释")
print(r1.explanation)  # "纸箱属于可回收物，回收价值高..."

# 第二轮：用户追问
r2 = handle(
    "那沾了油的纸箱还算可回收物吗？",
    history={"category": r1.category, "explanation": r1.explanation},
)
print(r2.explanation)  # "沾了油的纸箱属于被污染的纸张，无法回收，应归为其他垃圾..."
```

### 4.4 兜底

```python
# 网络故障或 API 异常
response = handle("塑料瓶是什么垃圾")
# status="fallback", explanation="服务暂时不可用..."

# 无关输入
response = handle("今天天气怎么样")
# status="ok", explanation="抱歉，我只能回答垃圾分类相关问题..."
```


## 5. 联调测试用例

| 编号 | 场景 | 输入 | 期望 |
|------|------|------|------|
| TC1 | CNN 正常分类 | `"识别结果：类别为塑料瓶，置信度0.95，请解释"` | status=ok, category非空, sources非空 |
| TC2 | CNN 低置信度 | `"识别结果：类别为模糊物品，置信度0.25，请解释"` | status=low_confidence |
| TC3 | 自由提问 | `"旧电池属于什么垃圾？"` | status=ok, 回答涉及有害垃圾 |
| TC4 | 易混淆物品 | `"大骨头属于什么垃圾？"` | category包含"其他垃圾" |
| TC5 | 追问 | 先问纸箱，再追问`"那沾了油的呢？"` | 第二轮明确回答"其他垃圾" |
| TC6 | 无关输入 | `"今天天气怎么样"` | 礼貌拒绝，不崩溃 |


## 6. 角色A 特别说明

角色A 无需直接调用本模块。只需在 CNN 推理完成后，将结果传给角色C，由角色C 拼接字符串后调用。

CNN 输出格式约定：
```python
# 角色A 输出
category: str       # 一个中文类别名，如 "塑料瓶"、"旧衣服"
confidence: float   # 0.0 ~ 1.0
```

传给角色C 时直接给原始值即可，无需格式化。


## 7. 角色C 特别说明

### 7.1 调用流程

```
用户操作 → 角色C 判断 → 调用 handle()
                        ├── 图片上传 → CNN 分类 → 拼接字符串 → handle(user_input)
                        ├── 文字输入 → handle(user_input)
                        └── 追问     → handle(user_input, history=上轮上下文)
```

### 7.2 追问状态管理

角色C 需在 Streamlit 的 `session_state` 中维护最近一轮的上下文：

```python
# 每轮 handle() 返回后更新
st.session_state.last_response = {
    "category": response.category,
    "explanation": response.explanation,
}

# 下一轮用户输入时
if st.session_state.get("last_response"):
    response = handle(user_text, history=st.session_state["last_response"])
else:
    response = handle(user_text)
```

