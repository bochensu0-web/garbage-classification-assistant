# API Reference

## `GET /api/health`

返回前端、视觉模型和问答模块状态。

示例：

```json
{
  "ok": true,
  "services": {
    "frontend": {"ready": true, "mode": "web"},
    "vision": {"ready": true, "mode": "vision", "checkpoint": "vision/checkpoints/best_model.pt"},
    "llm": {"ready": true, "online_ready": true, "rag_ready": true, "mode": "online_rag", "provider": "qwen", "model": "qwen-plus"}
  }
}
```

## `POST /api/classify`

请求体：原始图片字节。  
请求头：`X-Filename` 可选。

成功返回：

```json
{
  "ok": true,
  "result": {
    "key": "recyclable",
    "category": "可回收物",
    "confidence": 0.93,
    "label": "可回收物",
    "bin": "蓝色可回收物桶",
    "tip": "清空残留物，保持干净后投入可回收物桶。",
    "steps": ["清空内容物", "简单冲洗或擦净", "投入可回收物桶"],
    "top_k": [{"category": "recyclable", "category_zh": "可回收物", "confidence": 0.93}],
    "model_version": "resnet18-v1"
  },
  "service": {"mode": "vision"}
}
```

真实模型不可用时返回 `service.mode=error` 并包含 error="VISION_MODEL_UNAVAILABLE"，不得伪装成 CNN。

## `POST /api/explain`

请求：

```json
{
  "result": {"label": "矿泉水瓶", "category": "可回收物", "confidence": 0.93},
  "question": "",
  "history": null
}
```

连续追问：

```json
{
  "question": "瓶盖要拧下来吗？需要清洗吗？",
  "history": {"category": "可回收物", "explanation": "上一轮回答"}
}
```

成功返回：

```json
{
  "ok": true,
  "answer": "...",
  "assistant": {
    "category": "可回收物",
    "explanation": "...",
    "disposal_tips": "...",
    "sources": ["05_faq.md", "00_national_standard.md"],
    "status": "online_rag"
  },
  "service": {"mode": "online_rag"}
}
```

降级返回：

```json
{
  "ok": true,
  "assistant": {"status": "offline"},
  "service": {"mode": "offline_rules"}
}
```
