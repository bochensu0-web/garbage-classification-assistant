from __future__ import annotations

import json
import logging

from llm_service.config import LLM_ROUTER_TEMPERATURE
from llm_service.llm_client import call_llm
from llm_service.local_engine import handle_local
from llm_service.models import Intent, LLMResponse
from llm_service.prompts import FALLBACK_RESPONSE, ROUTER_SYSTEM_PROMPT, UNKNOWN_RESPONSE

logger = logging.getLogger(__name__)


def classify_intent(user_input: str, history_hint: str = "") -> Intent | None:
    """Call the online router and parse a strict JSON intent."""
    routed_input = user_input
    if history_hint:
        routed_input = f"[对话历史]\n{history_hint}\n\n[用户追问]\n{user_input}"

    messages = [
        {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
        {"role": "user", "content": routed_input},
    ]
    raw = call_llm(messages, temperature=LLM_ROUTER_TEMPERATURE)
    if raw is None:
        logger.warning("Router LLM call failed; using local engine")
        return None

    try:
        data = json.loads(raw)
        return Intent(
            action=str(data.get("action", "")),
            category=str(data.get("category", "")),
            confidence=float(data.get("confidence", 0.0) or 0.0),
            question=str(data.get("question", "")),
        )
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning("Router parse failed: %s raw=%s", exc, raw[:200])
        return None


def _history_hint(history: dict | None) -> str:
    if not history:
        return ""
    category = str(history.get("category") or history.get("previous_category") or "")
    explanation = str(history.get("explanation") or history.get("answer") or "")
    item_name = str(history.get("item_name") or history.get("label") or "")
    return f"上一轮物品：{item_name}；上一轮类别：{category}；上一轮回答：{explanation[:160]}"


def handle(user_input: str, history: dict | None = None) -> LLMResponse:
    """Unified Agent entry point with deterministic offline fallback."""
    intent = classify_intent(user_input, _history_hint(history))

    if intent is None:
        return handle_local(user_input, history=history)

    if intent.action == "explain_category":
        from llm_service.rag import generate_explanation

        return generate_explanation(intent.category, intent.confidence)

    if intent.action == "answer_question":
        from llm_service.rag import answer_question

        return answer_question(intent.question or user_input)

    if intent.action == "follow_up":
        from llm_service.rag import answer_question, follow_up_question

        if history:
            previous_category = str(history.get("category") or history.get("previous_category") or "")
            previous_explanation = str(history.get("explanation") or history.get("answer") or "")
            previous_topic = str(history.get("item_name") or history.get("label") or previous_category)
            return follow_up_question(intent.question or user_input, previous_topic or previous_category, previous_explanation)
        return answer_question(intent.question or user_input)

    if intent.action == "unknown":
        return LLMResponse(
            category="",
            explanation=UNKNOWN_RESPONSE["explanation"],
            disposal_tips=UNKNOWN_RESPONSE["disposal_tips"],
            sources=[],
            status="unknown",
        )

    logger.warning("Unknown intent action: %s", intent.action)
    return LLMResponse(
        category="",
        explanation=FALLBACK_RESPONSE["explanation"],
        disposal_tips=FALLBACK_RESPONSE["disposal_tips"],
        sources=[],
        status="fallback",
    )
