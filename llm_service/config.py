from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args, **_kwargs):
        return False


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _clean(value: str | None, default: str = "") -> str:
    return (value or default).strip().strip('"').strip("'").strip()


def _int_env(name: str, default: int) -> int:
    try:
        return int(_clean(os.getenv(name), str(default)))
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(_clean(os.getenv(name), str(default)))
    except ValueError:
        return default


LLM_BACKEND = _clean(os.getenv("LLM_BACKEND"), "qwen").lower()

QWEN_COMPATIBLE_BASE_URL = _clean(
    os.getenv("QWEN_BASE_URL") or os.getenv("LLM_BASE_URL"),
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)
QWEN_DASHSCOPE_URL = _clean(os.getenv("DASHSCOPE_BASE_URL"), "https://dashscope.aliyuncs.com/api/v1")
QWEN_WORKSPACE_ID = _clean(os.getenv("QWEN_WORKSPACE_ID") or os.getenv("DASHSCOPE_WORKSPACE_ID"))

_BACKENDS = {
    "qwen": {
        "api_key": _clean(os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY")),
        "model": _clean(os.getenv("LLM_MODEL") or os.getenv("QWEN_MODEL"), "qwen-plus"),
        "base_url": QWEN_COMPATIBLE_BASE_URL,
    },
    "deepseek": {
        "api_key": _clean(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")),
        "model": _clean(os.getenv("LLM_MODEL"), "deepseek-v4-flash"),
        "base_url": _clean(os.getenv("LLM_BASE_URL"), "https://api.deepseek.com/v1"),
    },
}

if LLM_BACKEND not in _BACKENDS:
    LLM_BACKEND = "qwen"

_cfg = _BACKENDS[LLM_BACKEND]
LLM_API_KEY = _cfg["api_key"]
LLM_MODEL = _cfg["model"]
LLM_BASE_URL = _cfg["base_url"].rstrip("/")

LLM_TEMPERATURE = _float_env("LLM_TEMPERATURE", 0.3)
LLM_ROUTER_TEMPERATURE = _float_env("LLM_ROUTER_TEMPERATURE", 0.0)
LLM_TIMEOUT = _int_env("LLM_TIMEOUT", 20)
LLM_MAX_RETRIES = _int_env("LLM_MAX_RETRIES", 2)

EMBEDDING_MODEL = _clean(os.getenv("EMBEDDING_MODEL"), "shibing624/text2vec-base-chinese")
CHROMA_PERSIST_DIR = _clean(os.getenv("CHROMA_DB_PATH"), str(ROOT / "data" / "chroma_db"))
CHROMA_COLLECTION = _clean(os.getenv("CHROMA_COLLECTION"), "garbage_knowledge")

RAG_TOP_K = _int_env("RAG_TOP_K", 5)
CONFIDENCE_THRESHOLD = _float_env("CONFIDENCE_THRESHOLD", 0.6)
