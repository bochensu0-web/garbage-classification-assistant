"""Final A/B/C integration adapter."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import integration_backend as base

logger = logging.getLogger(__name__)


def _online_llm_configured() -> bool:
    try:
        from llm_service.config import LLM_API_KEY

        return bool(LLM_API_KEY)
    except Exception:
        return bool(os.environ.get("LLM_API_KEY") or os.environ.get("DASHSCOPE_API_KEY"))


def _rag_store_exists() -> bool:
    try:
        from llm_service.config import CHROMA_PERSIST_DIR

        return Path(CHROMA_PERSIST_DIR).exists()
    except Exception:
        return False


def classify_image_bytes(image_bytes: bytes, filename: str = "") -> dict[str, Any]:
    return base.classify_image_bytes(image_bytes, filename=filename)


def _response_to_dict(response: Any) -> dict[str, Any]:
    return {
        "category": str(getattr(response, "category", "") or ""),
        "explanation": str(getattr(response, "explanation", "") or ""),
        "disposal_tips": str(getattr(response, "disposal_tips", "") or ""),
        "sources": list(getattr(response, "sources", []) or []),
        "status": str(getattr(response, "status", "fallback") or "fallback"),
    }


def _build_input(result: dict[str, Any] | None, question: str) -> str:
    if question.strip():
        return question.strip()
    result = result or {}
    raw_label = str(result.get("label") or result.get("item_name") or "").strip()
    category = str(result.get("category") or "未知类别")
    confidence = base.clamp_confidence(result.get("confidence"))
    if raw_label and "、" not in raw_label and not raw_label.endswith("等"):
        return f"识别结果：物品名称为{raw_label}，标准类别为{category}，置信度{confidence:.2f}，请解释分类依据和投放建议。"
    return f"识别结果：标准类别为{category}，置信度{confidence:.2f}，请解释分类依据和投放建议。"


def _answer_text(assistant: dict[str, Any]) -> str:
    sources = "参考来源：" + "、".join(assistant["sources"]) if assistant["sources"] else ""
    return "\n\n".join(
        value for value in [assistant["explanation"], assistant["disposal_tips"], sources] if value
    ) or "暂无讲解内容。"


def _service_mode(status: str) -> str:
    if status.startswith("online_rag"):
        return "online_rag"
    if status == "unknown":
        return "unknown"
    return "offline_rules"


def explain_with_llm(
    result: dict[str, Any] | None = None,
    question: str = "",
    history: dict[str, Any] | None = None,
) -> dict[str, Any]:
    user_input = _build_input(result, question)
    try:
        from llm_service.agent import handle

        assistant = _response_to_dict(handle(user_input, history=history))
        if assistant["status"] == "fallback" or (
            history and question.strip() and not assistant["sources"]
        ):
            from llm_service.local_engine import handle_local

            assistant = _response_to_dict(handle_local(user_input, history=history))
    except Exception as exc:
        logger.warning("Online LLM failed, falling back to offline rules: %s", exc)
        from llm_service.local_engine import handle_local

        assistant = _response_to_dict(handle_local(user_input, history=history))

    mode = _service_mode(assistant["status"])
    if mode == "online_rag":
        message = "在线千问 + RAG 已返回结果。"
    elif mode == "unknown":
        message = "该问题与垃圾分类无关，已给出引导。"
    else:
        message = "离线知识规则已返回结果。"
    return {
        "ok": True,
        "answer": _answer_text(assistant),
        "assistant": assistant,
        "status": assistant["status"],
        "service": {"mode": mode, "message": message},
    }


def get_health() -> dict[str, Any]:
    from vision.health import get_vision_health

    has_key = _online_llm_configured()
    has_rag = _rag_store_exists()
    llm_mode = "online_rag" if has_key and has_rag else "offline_rules"
    llm_status = {}
    if has_key:
        try:
            from llm_service.llm_client import get_llm_status

            llm_status = get_llm_status()
            llm_status.pop("base_url", None)
            llm_status.pop("last_error", None)
        except Exception:
            llm_status = {}

    vision_health = get_vision_health(base.VISION_CHECKPOINT)
    if isinstance(vision_health, dict) and vision_health.get("checkpoint"):
        vision_health["checkpoint"] = "vision/checkpoints/best_model.pt"

    return {
        "ok": True,
        "services": {
            "frontend": {"ready": True, "mode": "web"},
            "vision": vision_health,
            "llm": {
                "ready": True,
                "online_ready": has_key,
                "rag_ready": has_rag,
                "mode": llm_mode,
                "provider": "qwen" if has_key else "offline_rules",
                "model": llm_status.get("model", "qwen-plus") if has_key else None,
            },
        },
    }
