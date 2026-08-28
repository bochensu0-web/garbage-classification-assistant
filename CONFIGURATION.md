# 配置说明

## 视觉模型

正式权重位置：

```text
vision/checkpoints/best_model.pt
```

健康检查显示 `vision.mode=vision` 时，表示真实 CNN 已成功加载并完成最小推理检查。

## 千问 OpenAI 兼容接口

项目通过 OpenAI SDK 调用阿里云百炼/通义千问兼容接口。

本机临时配置文件：

```text
llm_service/.env
```

最终包只保留模板：

```text
llm_service/.env.example
```

必要字段：

```env
LLM_BACKEND=qwen
LLM_API_KEY=
DASHSCOPE_API_KEY=
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_MODEL=qwen-plus
LLM_MODEL=qwen-plus
```

如果使用百炼工作空间专属域名，把 `LLM_BASE_URL` 改成该工作空间的 OpenAI 兼容地址。

## 模式说明

- `online_rag`：API Key 可用、Chroma 知识库存在，且在线千问 + RAG 可返回答案。
- `offline_rules`：无密钥、在线调用失败、RAG 不可用或异常时使用本地规则。
- `vision`：真实 CNN 推理。
- `error`：真实视觉模型不可用时返回明确错误（VISION_MODEL_UNAVAILABLE），不会伪装成模型结果。

## 密钥安全

- 不要把 `.env` 加入压缩包。
- 不要在 README、测试报告、截图或任何文本输出中写入真实 API Key。
- 本次验收使用过的密钥已经在聊天中明文出现，验收结束后应立即轮换或撤销。
