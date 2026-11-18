"""Security regression tests for static serving and request body limits."""

import unittest

import server


class StaticWhitelistTests(unittest.TestCase):
    def test_serves_frontend_assets(self):
        for path in (
            "index.html",
            "styles.css",
            "app.js",
            "logic.js",
            "assets/icons/recyclable.png",
            "assets/vendor/lucide.min.js",
            "demo_samples/pdf_sample_03_fruit_peels.png",
        ):
            self.assertTrue(server.is_allowed_static(path), path)

    def test_blocks_secrets_and_source(self):
        for path in (
            "llm_service/.env",
            "vision/checkpoints/best_model.pt",
            "integration_backend.py",
            "server.py",
            "docs/FINAL_COMPLETION_REPORT.md",
            "llm_service/data/raw/00_national_standard.md",
        ):
            self.assertFalse(server.is_allowed_static(path), path)

    def test_resolve_static_blocks_secret_and_traversal_paths(self):
        for request in (
            "/llm_service/.env",
            "/vision/checkpoints/best_model.pt",
            "/integration_backend.py",
            "/assets/../llm_service/.env",
        ):
            self.assertIsNone(server.resolve_static(request), request)

    def test_resolve_static_serves_index(self):
        self.assertIsNotNone(server.resolve_static("/"))
        self.assertIsNotNone(server.resolve_static("/index.html"))

    def test_head_requests_enforce_static_whitelist(self):
        import http.client
        import threading

        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.GarbageAssistantHandler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            port = httpd.server_address[1]
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("HEAD", "/server.py")
            resp_blocked = conn.getresponse()
            resp_blocked.read()
            self.assertEqual(resp_blocked.status, 404)

            conn.request("HEAD", "/index.html")
            resp_ok = conn.getresponse()
            body = resp_ok.read()
            self.assertEqual(resp_ok.status, 200)
            self.assertEqual(body, b"")
            conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


class ContentLengthTests(unittest.TestCase):
    def test_valid_length(self):
        self.assertEqual(server.parse_content_length("100", 1000), 100)

    def test_missing_length(self):
        with self.assertRaises(ValueError) as ctx:
            server.parse_content_length(None, 1000)
        self.assertEqual(str(ctx.exception), "LENGTH_REQUIRED")

    def test_invalid_length(self):
        for bad in ("abc", "-1"):
            with self.assertRaises(ValueError):
                server.parse_content_length(bad, 1000)

    def test_too_large(self):
        with self.assertRaises(ValueError) as ctx:
            server.parse_content_length("1001", 1000)
        self.assertEqual(str(ctx.exception), "PAYLOAD_TOO_LARGE")


if __name__ == "__main__":
    unittest.main()
