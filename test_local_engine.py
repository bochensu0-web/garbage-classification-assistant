import unittest

from llm_service.local_engine import handle_local


class LocalEngineTests(unittest.TestCase):
    def test_category_explanation(self):
        response = handle_local("识别结果：标准类别为可回收物，置信度0.92，请解释")
        self.assertEqual(response.category, "可回收物")
        self.assertEqual(response.status, "offline")
        self.assertTrue(response.sources)

    def test_oily_cardboard_follow_up(self):
        response = handle_local(
            "那沾了油的呢？",
            history={"category": "可回收物", "explanation": "上一轮识别为纸箱。"},
        )
        self.assertEqual(response.category, "其他垃圾")
        self.assertIn("油污", response.explanation)

    def test_low_confidence(self):
        response = handle_local("识别结果：标准类别为厨余垃圾，置信度0.25，请解释")
        self.assertEqual(response.status, "low_confidence")

    def test_unrelated_question(self):
        response = handle_local("今天天气怎么样？")
        self.assertIn("只能回答垃圾分类", response.explanation)


if __name__ == "__main__":
    unittest.main()
