from __future__ import annotations

import json
import logging

from llm_service.config import CHROMA_PERSIST_DIR, CONFIDENCE_THRESHOLD, LLM_TEMPERATURE, RAG_TOP_K
from llm_service.knowledge_base import get_knowledge_base
from llm_service.llm_client import call_llm_with_retry
from llm_service.models import LLMResponse, RAGContext
from llm_service.prompts import (
    CLASSIFY_EXPLAIN_LOW_CONFIDENCE_TEMPLATE,
    CLASSIFY_EXPLAIN_TEMPLATE,
    FALLBACK_RESPONSE,
    FOLLOW_UP_TEMPLATE,
    QA_TEMPLATE,
    RAG_SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)

_vectorstore = None


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = get_knowledge_base(CHROMA_PERSIST_DIR)
    return _vectorstore


def retrieve(query: str, top_k: int = RAG_TOP_K) -> list[RAGContext]:
    vs = _get_vectorstore()
    docs = vs.similarity_search_with_score(query, k=top_k)
    results: list[RAGContext] = []
    for doc, score in docs:
        source = doc.metadata.get("source", "unknown")
        results.append(RAGContext(content=doc.page_content, source=source, similarity=float(score)))
    logger.info("Retrieved %d docs for query=%s", len(results), query[:50])
    return results


def _safe_retrieve(query: str) -> list[RAGContext]:
    try:
        return retrieve(query)
    except Exception as exc:
        logger.warning("RAG retrieval failed for query=%s error=%s", query[:50], exc)
        return []


def _insufficient_response(category: str = "") -> LLMResponse:
    """Return a clear "insufficient knowledge" answer instead of fabricating sources."""
    return LLMResponse(
        category=category,
        explanation="根据现有知识库无法确定该问题的答案，建议参考当地最新官方分类目录。",
        disposal_tips="请以所在地最新分类目录和投放点标识为准。",
        sources=[],
        status="fallback",
    )


def _context_to_str(contexts: list[RAGContext]) -> str:
    if not contexts:
        return "当前知识库没有检索到足够相关的片段。"
    parts = []
    for i, ctx in enumerate(contexts, 1):
        parts.append(f"[{i}] (来源: {ctx.source}) {ctx.content}")
    return "\n\n".join(parts)


def _extract_sources(contexts: list[RAGContext]) -> list[str]:
    seen = set()
    result = []
    for ctx in contexts:
        name = ctx.source.replace("\\", "/").split("/")[-1]
        if name not in seen:
            seen.add(name)
            result.append(name)
    return result


def _build_payload(template: str, **kwargs) -> list[dict]:
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": template.format(**kwargs)},
    ]


def _parse_response(raw: str | None) -> tuple[dict, bool]:
    if raw is None:
        return FALLBACK_RESPONSE, False
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            return FALLBACK_RESPONSE, False
        return data, True
    except json.JSONDecodeError:
        logger.warning("Failed to parse LLM JSON, raw=%s", raw[:200])
        return FALLBACK_RESPONSE, False


def generate_explanation(category: str, confidence: float) -> LLMResponse:
    contexts = _safe_retrieve(category)
    if not contexts:
        return _insufficient_response(category)
    context_str = _context_to_str(contexts)
    is_low = confidence < CONFIDENCE_THRESHOLD
    template = CLASSIFY_EXPLAIN_LOW_CONFIDENCE_TEMPLATE if is_low else CLASSIFY_EXPLAIN_TEMPLATE
    messages = _build_payload(
        template,
        retrieved_context=context_str,
        category=category,
        confidence=f"{confidence:.0%}",
    )
    raw = call_llm_with_retry(messages, temperature=LLM_TEMPERATURE)
    data, ok = _parse_response(raw)
    status = "fallback" if not ok else ("online_rag_low_confidence" if is_low else "online_rag")
    return LLMResponse(
        category=str(data.get("category") or category),
        explanation=str(data.get("explanation", "")),
        disposal_tips=str(data.get("disposal_tips", "")),
        sources=_extract_sources(contexts),
        status=status,
    )


def answer_question(question: str) -> LLMResponse:
    contexts = _safe_retrieve(question)
    if not contexts:
        return _insufficient_response("")
    messages = _build_payload(QA_TEMPLATE, retrieved_context=_context_to_str(contexts), question=question)
    raw = call_llm_with_retry(messages, temperature=LLM_TEMPERATURE)
    data, ok = _parse_response(raw)
    return LLMResponse(
        category=str(data.get("category", "")),
        explanation=str(data.get("explanation", "")),
        disposal_tips=str(data.get("disposal_tips", "")),
        sources=_extract_sources(contexts),
        status="online_rag" if ok else "fallback",
    )


def follow_up_question(question: str, previous_category: str, previous_explanation: str) -> LLMResponse:
    search_query = f"{previous_category} {question}".strip()
    contexts = _safe_retrieve(search_query)
    if not contexts:
        return _insufficient_response(previous_category)
    messages = _build_payload(
        FOLLOW_UP_TEMPLATE,
        retrieved_context=_context_to_str(contexts),
        question=question,
        previous_topic=previous_category,
        previous_explanation=previous_explanation,
    )
    raw = call_llm_with_retry(messages, temperature=LLM_TEMPERATURE)
    data, ok = _parse_response(raw)
    return LLMResponse(
        category=str(data.get("category", "")),
        explanation=str(data.get("explanation", "")),
        disposal_tips=str(data.get("disposal_tips", "")),
        sources=_extract_sources(contexts),
        status="online_rag" if ok else "fallback",
    )
