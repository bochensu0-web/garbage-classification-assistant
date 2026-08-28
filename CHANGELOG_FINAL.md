# Final Changelog

## 2026-07-12

- Added Qwen/OpenAI-compatible configuration support.
- Verified Alibaba Bailian/Qwen `/models` endpoint and `qwen-plus` chat completion.
- Replaced corrupted online prompts with clean UTF-8 Chinese prompts.
- Reworked LLM client error handling for not configured, auth failure, rate limit, timeout, connection and API errors.
- Reworked Agent follow-up context handling.
- Reworked RAG generation statuses to `online_rag` and `online_rag_low_confidence`.
- Updated final health response to expose `online_rag` or `offline_rules` without leaking local secret paths.
- Updated final integration tests for the current service mode contract.
- Added online RAG evidence file without secrets.
- Updated README, configuration guide, API reference, test report, completion report and acceptance checklist.
- Marked current chat-exposed API key as requiring rotation after validation.
