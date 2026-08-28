from dataclasses import dataclass


@dataclass
class CNNResult:
    category: str
    confidence: float


@dataclass
class Intent:
    action: str           # "explain_category" | "answer_question" | "follow_up" | "unknown"
    category: str = ""
    confidence: float = 0.0
    question: str = ""


@dataclass
class RAGContext:
    content: str
    source: str
    similarity: float


@dataclass
class LLMResponse:
    category: str
    explanation: str
    disposal_tips: str
    sources: list[str]   # 引用来源文件名列表
    status: str          # "ok" | "fallback" | "low_confidence"
