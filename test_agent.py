"""Agent fallback-routing tests (offline path, no API key required)."""

import unittest

from llm_service.agent import handle


class AgentOfflineTests(unittest.TestCase):
    def test_category_explanation_falls_back_to_offline_rules(self):
        response = handle("识别结果：类别为可回收物，置信度0.92，请解释")
        self.assertEqual(response.status, "offline")
        self.assertEqual(response.category, "可回收物")
        self.assertTrue(response.explanation)
        self.assertTrue(response.sources)

    def test_low_confidence_explanation_is_flagged(self):
        response = handle("识别结果：类别为厨余垃圾，置信度0.25，请解释")
        self.assertEqual(response.status, "low_confidence")

    def test_free_question_resolves_category(self):
        response = handle("过期药属于什么垃圾？")
        self.assertEqual(response.status, "offline")
        self.assertEqual(response.category, "有害垃圾")

    def test_unrelated_question_is_rejected(self):
        response = handle("今天天气怎么样？")
        self.assertEqual(response.status, "offline")
        self.assertIn("只能回答垃圾分类", response.explanation)

    def test_follow_up_uses_history(self):
        first = handle("识别结果：类别为可回收物，置信度0.95，请解释")
        second = handle(
            "那沾了油的纸箱还算可回收物吗？",
            history={"category": first.category, "explanation": first.explanation},
        )
        self.assertEqual(second.category, "其他垃圾")
        self.assertTrue(second.explanation)


if __name__ == "__main__":
    unittest.main()
