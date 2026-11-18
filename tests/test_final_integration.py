import base64
import unittest
from unittest import mock

import final_integration


ONE_PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


class FinalIntegrationTests(unittest.TestCase):
    def test_missing_vision_is_explicit_error(self):
        with mock.patch.object(
            final_integration.base, "_call_vision_predictor", side_effect=RuntimeError("missing checkpoint")
        ):
            payload = final_integration.classify_image_bytes(ONE_PIXEL_PNG, "battery.png")
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"], "VISION_MODEL_UNAVAILABLE")
        self.assertEqual(payload["service"]["mode"], "error")

    def test_offline_answer_has_sources(self):
        with mock.patch("llm_service.agent.handle", side_effect=RuntimeError("offline test")):
            payload = final_integration.explain_with_llm(
                result={"label": "塑料瓶", "category": "可回收物", "confidence": 0.93}
            )
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["service"]["mode"], "offline_rules")
        self.assertTrue(payload["assistant"]["sources"])
        self.assertIn("参考来源", payload["answer"])

    def test_follow_up_uses_history(self):
        with mock.patch("llm_service.agent.handle", side_effect=RuntimeError("offline test")):
            payload = final_integration.explain_with_llm(
                question="那沾了油的呢？",
                history={"category": "可回收物", "explanation": "上一轮识别为纸箱。"},
            )
        self.assertEqual(payload["assistant"]["category"], "其他垃圾")
        self.assertEqual(payload["service"]["mode"], "offline_rules")

    def test_uncited_online_follow_up_downgrades_to_offline(self):
        response = mock.Mock(category="", explanation="", disposal_tips="", sources=[], status="online_rag")
        with mock.patch("llm_service.agent.handle", return_value=response):
            payload = final_integration.explain_with_llm(
                question="那沾了油的纸箱呢？",
                history={"category": "可回收物", "explanation": "纸箱属于可回收物。"},
            )
        self.assertEqual(payload["service"]["mode"], "offline_rules")
        self.assertTrue(payload["assistant"]["sources"])

    def test_rag_fallback_status_routes_to_local_engine(self):
        response = mock.Mock(
            category="可回收物",
            explanation="在线大模型暂时不可用，已切换到离线规则模式。",
            disposal_tips="请参考当地垃圾分类官方指南。",
            sources=["00_national_standard.md"],
            status="fallback",
        )
        with mock.patch("llm_service.agent.handle", return_value=response):
            payload = final_integration.explain_with_llm(
                result={
                    "label": "纸张、塑料瓶、金属、玻璃等",
                    "category": "可回收物",
                    "confidence": 0.91,
                }
            )
        self.assertEqual(payload["service"]["mode"], "offline_rules")
        self.assertEqual(payload["assistant"]["status"], "offline")
        self.assertIn("可回收物", payload["assistant"]["explanation"])

    def test_health_reports_probe_mode_without_absolute_llm_paths(self):
        with mock.patch("vision.health.get_vision_health", return_value={"ready": True, "mode": "vision", "device": "cpu"}):
            health = final_integration.get_health()
        self.assertEqual(health["services"]["vision"]["mode"], "vision")
        self.assertEqual(health["services"]["vision"]["device"], "cpu")
        self.assertIn(health["services"]["llm"]["mode"], {"online_rag", "offline_rules"})
        self.assertNotIn("env", health["services"]["llm"])


if __name__ == "__main__":
    unittest.main()
