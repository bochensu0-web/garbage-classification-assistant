"""无网络、无 API Key 时使用的轻量垃圾分类知识引擎。

它不冒充大模型：返回状态为 ``offline``，但仍提供可追问、有来源的稳定答案，
保证课堂演示不会因为网络或外部服务故障中断。
"""

from __future__ import annotations

import re

from llm_service.models import LLMResponse


SOURCE_STANDARD = "00_national_standard.md"
SOURCE_FAQ = "05_faq.md"

CATEGORY_GUIDE = {
    "可回收物": {
        "explanation": "可回收物通常具有再利用价值，包括较洁净的纸类、塑料、玻璃、金属和织物等。",
        "tips": "请先清空内容物；有条件时简单清洁、压扁，并投入可回收物桶。",
    },
    "有害垃圾": {
        "explanation": "有害垃圾可能含有重金属或有毒有害物质，需要单独收集和安全处理。",
        "tips": "保持包装完整，避免破损、泄漏或混投，并投入有害垃圾收集容器。",
    },
    "厨余垃圾": {
        "explanation": "厨余垃圾主要是易腐烂的食材废料、剩菜剩饭、果皮和植物残余。",
        "tips": "去除塑料袋等外包装，尽量沥干水分后投入厨余垃圾桶。",
    },
    "其他垃圾": {
        "explanation": "其他垃圾是除可回收物、有害垃圾和厨余垃圾之外，回收价值较低或受污染的生活废弃物。",
        "tips": "确认没有混入有害物或明显厨余后，投入其他垃圾桶。",
    },
}

ITEM_RULES = [
    (("沾油纸箱", "油污纸箱", "污染纸箱", "沾了油"), "其他垃圾", "被油污严重污染的纸张通常失去回收价值。"),
    (("纸箱", "报纸", "纸板", "书本"), "可回收物", "保持干燥、洁净的废纸具有回收价值。"),
    (("塑料瓶", "饮料瓶", "矿泉水瓶", "易拉罐", "玻璃瓶"), "可回收物", "容器材质通常可以再生利用。"),
    (("干净塑料袋", "干净的塑料袋", "清洁塑料袋"), "可回收物", "干净干燥无油污的塑料袋属于可回收塑料制品。"),
    (("塑料袋", "保鲜膜"), "其他垃圾", "薄膜类塑料常受污染且回收利用难度较高。"),
    (("纽扣电池", "充电电池", "手机电池", "蓄电池"), "有害垃圾", "此类电池可能含有重金属或有害电解质。"),
    (("5号电池", "7号电池", "碱性电池"), "其他垃圾", "常见无汞碱性干电池在许多地区按其他垃圾投放；应以当地规则为准。"),
    (("灯管", "荧光灯", "过期药", "药品", "温度计"), "有害垃圾", "该物品可能含有有害化学物质，需要单独安全处理。"),
    (("果皮", "菜叶", "剩饭", "剩菜", "茶叶渣", "蛋壳"), "厨余垃圾", "该物品易腐烂，属于典型厨余垃圾。"),
    (("大骨头", "贝壳", "椰子壳"), "其他垃圾", "质地坚硬、不易快速腐烂，通常不进入厨余处理系统。"),
    (("纸巾", "湿巾", "尿不湿", "陶瓷", "烟头"), "其他垃圾", "该物品受污染或缺乏常规再生利用价值。"),
]


def _parse_confidence(text: str) -> float:
    match = re.search(r"置信度\s*([01](?:\.\d+)?|\.\d+|\d+(?:\.\d+)?%)", text)
    if not match:
        return 1.0
    raw = match.group(1)
    if raw.endswith("%"):
        return max(0.0, min(1.0, float(raw[:-1]) / 100.0))
    return max(0.0, min(1.0, float(raw)))


def _find_category(text: str) -> tuple[str, str] | None:
    # 具体物品规则优先于大类词，避免“沾油纸箱”被误判为可回收物。
    for keywords, category, reason in ITEM_RULES:
        if any(keyword in text for keyword in keywords):
            return category, reason
    for category in CATEGORY_GUIDE:
        if category in text:
            return category, CATEGORY_GUIDE[category]["explanation"]
    aliases = {"recyclable": "可回收物", "hazardous": "有害垃圾", "kitchen": "厨余垃圾", "other": "其他垃圾"}
    lowered = text.lower()
    for alias, category in aliases.items():
        if alias in lowered:
            return category, CATEGORY_GUIDE[category]["explanation"]
    return None


def _is_unrelated(text: str) -> bool:
    unrelated = ("天气", "股票", "写代码", "翻译", "唱歌", "电影", "数学题")
    garbage_terms = ("垃圾", "回收", "投放", "纸", "瓶", "电池", "果皮", "骨头", "药", "灯管")
    return any(word in text for word in unrelated) and not any(word in text for word in garbage_terms)


def handle_local(user_input: str, history: dict | None = None) -> LLMResponse:
    text = (user_input or "").strip()
    history_text = ""
    if history:
        history_text = f"{history.get('category', '')} {history.get('explanation', '')}"

    if not text:
        return LLMResponse("", "请输入垃圾名称、分类问题或上传图片。", "例如：旧电池属于什么垃圾？", [SOURCE_FAQ], "offline")
    if _is_unrelated(text):
        return LLMResponse("", "抱歉，我只能回答垃圾分类和投放相关问题。", "请描述物品名称或询问具体投放方式。", [SOURCE_FAQ], "offline")

    found = _find_category(text)
    if found is None and history_text:
        found = _find_category(f"{text} {history_text}")
    if found is None:
        return LLMResponse(
            "",
            "暂时无法仅凭文字确认该物品的类别，建议补充材质、是否被污染等信息。",
            "请以所在地最新分类目录和投放点标识为准。",
            [SOURCE_STANDARD, SOURCE_FAQ],
            "offline",
        )

    category, reason = found
    guide = CATEGORY_GUIDE[category]
    confidence = _parse_confidence(text)
    status = "low_confidence" if confidence < 0.60 else "offline"
    prefix = "识别置信度较低，以下结论仅供参考。" if status == "low_confidence" else ""
    explanation = f"{prefix}{reason} 因此建议按{category}处理。"
    return LLMResponse(category, explanation, guide["tips"], [SOURCE_STANDARD, SOURCE_FAQ], status)
