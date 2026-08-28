from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
VISION_CHECKPOINT = ROOT / "vision" / "checkpoints" / "best_model.pt"
LLM_ENV = ROOT / "llm_service" / ".env"

CATEGORY_PROFILES: dict[str, dict[str, Any]] = {
    "recyclable": {
        "key": "recyclable",
        "category": "可回收物",
        "label": "可回收物",
        "bin": "蓝色可回收物桶",
        "tip": "清空残留物，保持干净后投入可回收物桶。",
        "steps": ["清空内容物", "简单冲洗或擦净", "投入可回收物桶"],
        "icon": "./assets/icons/recyclable.png",
    },
    "hazardous": {
        "key": "hazardous",
        "category": "有害垃圾",
        "label": "有害垃圾",
        "bin": "红色有害垃圾桶",
        "tip": "保持完整密封，投放到有害垃圾收集点。",
        "steps": ["避免破损泄漏", "单独收纳", "投入有害垃圾桶或回收点"],
        "icon": "./assets/icons/hazardous.png",
    },
    "food": {
        "key": "food",
        "category": "厨余垃圾",
        "label": "厨余垃圾",
        "bin": "绿色厨余垃圾桶",
        "tip": "去除外包装并沥干水分后投放。",
        "steps": ["去除塑料袋等外包装", "沥干多余水分", "投入厨余垃圾桶"],
        "icon": "./assets/icons/food.png",
    },
    "residual": {
        "key": "residual",
        "category": "其他垃圾",
        "label": "其他垃圾",
        "bin": "黑色其他垃圾桶",
        "tip": "难以回收或被污染的物品投入其他垃圾桶。",
        "steps": ["确认不可回收", "避免混入厨余或有害垃圾", "投入其他垃圾桶"],
        "icon": "./assets/icons/residual.png",
    },
}

VISION_TO_FRONTEND_KEY = {
    "recyclable": "recyclable",
    "hazardous": "hazardous",
    "kitchen": "food",
    "food": "food",
    "other": "residual",
    "residual": "residual",
}


def clamp_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, confidence))


def profile_payload(key: str, confidence: float) -> dict[str, Any]:
    profile = dict(CATEGORY_PROFILES[key])
    profile["confidence"] = clamp_confidence(confidence)
    profile["label"] = ""  # 四分类模型不输出具体物品名，交给前端展示类别示例
    return profile


def normalize_vision_result(raw: dict[str, Any], filename: str = "") -> dict[str, Any]:
    raw_key = str(raw.get("category", "")).strip().lower()
    key = VISION_TO_FRONTEND_KEY.get(raw_key)
    if key is None:
        raise ValueError(f"Unsupported vision category: {raw_key}")

    payload = profile_payload(key, clamp_confidence(raw.get("confidence")))
    payload["category"] = str(raw.get("category_zh") or payload["category"])
    payload["top_k"] = raw.get("top_k") if isinstance(raw.get("top_k"), list) else []
    if raw.get("model_version"):
        payload["model_version"] = str(raw["model_version"])
    if raw.get("warning"):
        payload["warning"] = str(raw["warning"])
    return payload


def _call_vision_predictor(image_bytes: bytes) -> dict[str, Any]:
    from vision.predict import predict_image

    return predict_image(image_bytes)


def classify_image_bytes(image_bytes: bytes, filename: str = "") -> dict[str, Any]:
    if not image_bytes:
        return {
            "ok": False,
            "error": "EMPTY_IMAGE",
            "message": "图片内容为空，请重新选择图片。",
        }

    try:
        raw = _call_vision_predictor(image_bytes)
        result = normalize_vision_result(raw, filename)
        return {
            "ok": True,
            "result": result,
            "service": {"mode": "vision", "message": "真实视觉模型已返回结果"},
        }
    except Exception as exc:
        LOGGER.exception("Vision classification failed")
        return {
            "ok": False,
            "error": "VISION_MODEL_UNAVAILABLE",
            "message": "真实视觉模型未能加载，已停止识别。请检查 PyTorch、torchvision、Pillow 和模型权重。",
            "service": {"mode": "error", "message": "视觉模型不可用"},
        }


def _call_llm_handle(user_input: str, history: dict[str, Any] | None = None) -> Any:
    from llm_service.agent import handle

    return handle(user_input, history=history)


def response_to_dict(response: Any) -> dict[str, Any]:
    return {
        "category": str(getattr(response, "category", "") or ""),
        "explanation": str(getattr(response, "explanation", "") or ""),
        "disposal_tips": str(getattr(response, "disposal_tips", "") or ""),
        "sources": list(getattr(response, "sources", []) or []),
        "status": str(getattr(response, "status", "ok") or "ok"),
    }


def build_llm_input(result: dict[str, Any] | None, question: str) -> str:
    if question.strip():
        return question.strip()
    if result:
        category = str(result.get("category") or result.get("label") or "该物品")
        confidence = clamp_confidence(result.get("confidence"))
        return f"识别结果：类别为{category}，置信度{confidence:.2f}，请解释"
    return "请介绍垃圾分类投放建议"


def fallback_answer(result: dict[str, Any] | None, question: str) -> dict[str, Any]:
    category = str((result or {}).get("category") or "该物品")
    tip = str((result or {}).get("tip") or "请按当地垃圾分类要求投放。")
    if question.strip():
        answer = f"关于“{question.strip()}”：当前讲解服务暂未就绪。{category}的基础建议是：{tip}"
    else:
        answer = f"识别为{category}：{tip}"
    return {
        "category": category,
        "explanation": answer,
        "disposal_tips": tip,
        "sources": [],
        "status": "fallback",
    }


def explain_with_llm(
    result: dict[str, Any] | None = None,
    question: str = "",
    history: dict[str, Any] | None = None,
) -> dict[str, Any]:
    user_input = build_llm_input(result, question)
    try:
        response = _call_llm_handle(user_input, history=history)
        assistant = response_to_dict(response)
        answer_parts = [assistant["explanation"], assistant["disposal_tips"]]
        answer = "\n\n".join(part for part in answer_parts if part)
        return {
            "ok": True,
            "answer": answer or "暂无讲解内容。",
            "assistant": assistant,
            "service": {"mode": "llm", "message": "讲解服务已返回结果"},
        }
    except Exception as exc:
        LOGGER.warning("LLM explanation failed; using fallback: %s", type(exc).__name__)
        assistant = fallback_answer(result, question)
        return {
            "ok": True,
            "answer": assistant["explanation"],
            "assistant": assistant,
            "service": {"mode": "fallback", "message": "离线知识规则已返回结果。"},
        }


def get_health() -> dict[str, Any]:
    return {
        "ok": True,
        "services": {
            "frontend": {"ready": True},
            "vision": {
                "ready": VISION_CHECKPOINT.exists(),
                "checkpoint": str(VISION_CHECKPOINT),
            },
            "llm": {
                "ready": LLM_ENV.exists() or bool(os.environ.get("OPENAI_API_KEY")),
                "env": str(LLM_ENV),
            },
        },
    }
