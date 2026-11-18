import base64
import json
import unittest
from unittest import mock


ONE_PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


class IntegrationBackendTests(unittest.TestCase):
    def test_health_reports_expected_services(self):
        import integration_backend

        health = integration_backend.get_health()

        self.assertIs(health["ok"], True)
        self.assertIn("frontend", health["services"])
        self.assertIn("vision", health["services"])
        self.assertIn("llm", health["services"])
        self.assertIn("ready", health["services"]["frontend"])

    def test_classification_reports_error_when_predictor_is_unavailable(self):
        import integration_backend

        with mock.patch.object(integration_backend, "_call_vision_predictor", side_effect=RuntimeError("missing model")):
            payload = integration_backend.classify_image_bytes(ONE_PIXEL_PNG, filename="battery.png")

        self.assertIs(payload["ok"], False)
        self.assertEqual(payload["error"], "VISION_MODEL_UNAVAILABLE")
        self.assertEqual(payload["service"]["mode"], "error")
        self.assertNotIn("diagnostic", payload)
        self.assertNotIn("missing model", payload["service"]["message"])
        self.assertNotIn("result", payload)

    def test_classification_normalizes_real_vision_result(self):
        import integration_backend

        vision_result = {
            "category": "kitchen",
            "category_zh": "厨余垃圾",
            "confidence": 0.8765,
            "top_k": [{"category": "kitchen", "category_zh": "厨余垃圾", "confidence": 0.8765}],
            "model_version": "resnet18-v1",
        }
        with mock.patch.object(integration_backend, "_call_vision_predictor", return_value=vision_result):
            payload = integration_backend.classify_image_bytes(ONE_PIXEL_PNG, filename="food.png")

        self.assertEqual(payload["service"]["mode"], "vision")
        self.assertEqual(payload["result"]["key"], "food")
        self.assertEqual(payload["result"]["category"], "厨余垃圾")
        self.assertEqual(payload["result"]["confidence"], 0.8765)
        self.assertEqual(payload["result"]["model_version"], "resnet18-v1")

    def test_explanation_falls_back_when_llm_is_unavailable(self):
        import integration_backend

        result = {"category": "可回收物", "confidence": 0.91, "label": "塑料瓶"}
        with mock.patch.object(integration_backend, "_call_llm_handle", side_effect=RuntimeError("missing key")):
            payload = integration_backend.explain_with_llm(result=result, question="")

        self.assertIs(payload["ok"], True)
        self.assertEqual(payload["service"]["mode"], "fallback")
        self.assertNotIn("missing key", payload["service"]["message"])
        self.assertIn("可回收物", payload["answer"])
        self.assertEqual(payload["assistant"]["status"], "fallback")

    def test_server_json_response_helper(self):
        import server

        encoded = server.encode_json({"message": "可回收物"})
        decoded = json.loads(encoded.decode("utf-8"))

        self.assertEqual(decoded["message"], "可回收物")

    def test_server_decodes_header_filename(self):
        import server

        self.assertEqual(server.decode_header_filename("%E7%94%B5%E6%B1%A0.png"), "电池.png")


if __name__ == "__main__":
    unittest.main()
