# Prompt 设计说明文档

## 1. 概述

角色B 使用 4 类 Prompt 实现垃圾分类助手的完整问答链路：Router 意图识别 Prompt、RAG System Prompt、分类解释 Prompt、问答/追问 Prompt。所有 Prompt 通过 DeepSeek API 以 JSON 格式交互，Temperature 根据任务类型区分设置。

## 2. Router Prompt

### 设计目的
由 LLM 自主判断用户输入意图，替代代码硬编码的 if-else 路由。这是 Agent 架构的核心。

### 意图类型
| 意图 | 触发条件 | 分发目标 |
|------|---------|---------|
| `explain_category` | 用户提供了 CNN 识别结果 | `generate_explanation()` |
| `answer_question` | 用户提出独立垃圾分类问题 | `answer_question()` |
| `follow_up` | 用户基于前一轮对话追问 | `follow_up_question()` |
| `unknown` | 与垃圾分类无关的输入 | 礼貌拒绝，引导使用 |

### 关键设计决策
- **Temperature = 0.0**：意图识别要求确定性，不允许发散。0.0 保证相同输入每次产生相同路由结果。
- **5 条 Few-shot 示例**：覆盖正常输入、独立提问、追问（带历史）、无关输入、闲聊。追问示例是关键——Router 需要通过"对话历史"前缀识别出这是追问场景。
- **追问识别机制**：当 `history` 参数存在时，Router 在用户输入前拼接 `[对话历史：...]\n用户追问："..."`，触发 `follow_up` 意图。

## 3. RAG System Prompt

### 设计目的
在所有 RAG 生成任务中统一角色锚定、输出规范和防幻觉约束。

### 内容结构
- **角色锚定**："你是生活垃圾分类专家"
- **输出结构**：先归类 → 再原因 → 后建议
- **防幻觉**："知识库不足时诚实说明，不要编造"
- **格式约束**：强制 JSON 输出，字段固定

### 为什么用 System Prompt 而非 User Prompt
System Prompt 让 LLM 在整个对话中保持一致的专家角色。如果只放在 User Prompt 里，LLM 可能在前几轮遵守、后面的追问逐渐偏离角色。

## 4. 分类解释 Prompt

### 设计目的
接收 CNN 输出的 `{category, confidence}`，结合 RAG 检索结果，生成"为什么属于该类 + 投放建议"的自然语言讲解。

### 两个变体
| 变体 | 触发条件 | 差异 |
|------|---------|------|
| `CLASSIFY_EXPLAIN_TEMPLATE` | confidence ≥ 0.4 | 正常解释 |
| `CLASSIFY_EXPLAIN_LOW_CONFIDENCE_TEMPLATE` | confidence < 0.4 | 额外要求 LLM 在解释中说明"结果可能存在偏差" |

### 输入结构
```
[知识库内容] ← RAG 检索结果（含来源标注）
[待解释物品] ← {category: "塑料瓶", confidence: "95%"}
```

## 5. 自由问答 Prompt

### 设计目的
用户直接输入垃圾分类问题（如"旧电池属于什么垃圾"），结合 RAG 检索返回答案。

### 输入结构
```
[知识库内容] ← RAG 检索结果
[用户问题]   ← 原始问题
```

## 6. 追问 Prompt

### 设计目的
支持用户在看到分类解释后继续追问更细节的问题（如"那沾了油的呢"）。

### 输入结构
```
[前一轮对话]
此前分类讨论对象：纸箱
此前回答摘要：纸箱属于可回收物...

[知识库内容] ← RAG 检索结果（以 "上一轮分类对象 + 当前问题" 为检索词）

[用户追问] ← 当前追问原文
```

### 检索增强
追问时检索词为 `{previous_category} {question}`，而非单用 `question`。例如"沾了油的呢"如果单独检索可能返回大量无关内容，加上"纸箱"后精确命中"受污染纸箱"相关片段。

## 7. Temperature 策略

| Prompt | Temperature | 原因 |
|--------|------------|------|
| Router | 0.0 | 意图识别必须确定性，不允许随机波动 |
| 分类解释 | 0.3 | 需要一定灵活性组织自然语言，但不应偏离事实 |
| 问答/追问 | 0.3 | 同上 |

## 8. Fallback 策略

两层兜底：

| 层级 | 场景 | 响应 |
|------|------|------|
| Router 失败 | LLM 不可用 / JSON 解析失败 | `status=fallback`，通用提示文案 |
| RAG 生成失败 | LLM 不可用 | `status=fallback`，通用提示文案 |
| 知识库无匹配 | RAG 检索不相关 | 防幻觉 Prompt 起作用，诚实说"无法确定" |
| 无关输入 | Router 返回 unknown | 礼貌拒绝，引导使用 |
