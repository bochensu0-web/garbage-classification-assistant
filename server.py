from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from integration_backend import classify_image_bytes, explain_with_llm, get_health


ROOT = Path(__file__).resolve().parent
MAX_CLASSIFY_BYTES = 10 * 1024 * 1024
MAX_EXPLAIN_BYTES = 64 * 1024

# 静态资源白名单：只暴露前端文件与演示图，绝不暴露源码、模型权重、.env 或报告。
_ALLOWED_STATIC_FILES = {
    "index.html": "index.html",
    "styles.css": "styles.css",
    "app.js": "app.js",
    "logic.js": "logic.js",
}
_ALLOWED_STATIC_DIRS = ("assets/", "demo_samples/")


def is_allowed_static(rel_path: str) -> bool:
    """Return whether a resolved path (relative to ROOT) may be served."""
    normalized = rel_path.replace("\\", "/")
    if normalized in _ALLOWED_STATIC_FILES:
        return True
    return any(normalized.startswith(prefix) for prefix in _ALLOWED_STATIC_DIRS)


def resolve_static(request_path: str) -> Path | None:
    """Resolve a request path to a whitelisted static file, or None if denied."""
    relative = unquote(request_path.lstrip("/")) or "index.html"
    candidate = (ROOT / relative).resolve()
    if ROOT not in candidate.parents and candidate != ROOT:
        return None
    try:
        rel_to_root = candidate.relative_to(ROOT).as_posix()
    except ValueError:
        return None
    if not is_allowed_static(rel_to_root):
        return None
    if candidate.is_dir():
        candidate = candidate / "index.html"
    return candidate if candidate.is_file() else None


def parse_content_length(raw: str | None, max_bytes: int) -> int:
    """Parse and validate Content-Length; raise ValueError with a stable code."""
    if raw is None:
        raise ValueError("LENGTH_REQUIRED")
    try:
        length = int(raw)
    except (TypeError, ValueError):
        raise ValueError("LENGTH_INVALID")
    if length < 0:
        raise ValueError("LENGTH_INVALID")
    if length > max_bytes:
        raise ValueError("PAYLOAD_TOO_LARGE")
    return length


def encode_json(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def decode_header_filename(value: str) -> str:
    return unquote(value or "")


class GarbageAssistantHandler(BaseHTTPRequestHandler):
    server_version = "GarbageAssistant/1.0"

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self.send_json(get_health(), send_body=False)
            return
        self.serve_static(parsed.path, send_body=False)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self.send_json(get_health())
            return
        self.serve_static(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        limits = {"/api/classify": MAX_CLASSIFY_BYTES, "/api/explain": MAX_EXPLAIN_BYTES}
        max_bytes = limits.get(parsed.path)
        if max_bytes is None:
            self.send_json({"ok": False, "error": "NOT_FOUND"}, status=HTTPStatus.NOT_FOUND)
            return
        try:
            length = parse_content_length(self.headers.get("Content-Length"), max_bytes)
        except ValueError as exc:
            self._send_body_error(str(exc))
            return
        body = self.rfile.read(length) if length > 0 else b""
        if parsed.path == "/api/classify":
            self.handle_classify(body)
        else:
            self.handle_explain(body)

    def _send_body_error(self, code: str) -> None:
        if code == "LENGTH_REQUIRED":
            self.send_json(
                {"ok": False, "error": "LENGTH_REQUIRED", "message": "缺少 Content-Length。"},
                status=HTTPStatus.LENGTH_REQUIRED,
            )
        elif code == "LENGTH_INVALID":
            self.send_json(
                {"ok": False, "error": "LENGTH_INVALID", "message": "Content-Length 非法。"},
                status=HTTPStatus.BAD_REQUEST,
            )
        else:  # PAYLOAD_TOO_LARGE
            self.send_json(
                {"ok": False, "error": "PAYLOAD_TOO_LARGE", "message": "请求体过大。"},
                status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )

    def handle_classify(self, body: bytes) -> None:
        filename = decode_header_filename(self.headers.get("X-Filename", ""))
        payload = classify_image_bytes(body, filename=filename)
        if payload.get("ok"):
            status = HTTPStatus.OK
        elif payload.get("error") == "VISION_MODEL_UNAVAILABLE":
            status = HTTPStatus.SERVICE_UNAVAILABLE
        else:
            status = HTTPStatus.BAD_REQUEST
        self.send_json(payload, status=status)

    def handle_explain(self, body: bytes) -> None:
        try:
            data = json.loads(body.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self.send_json({"ok": False, "error": "INVALID_JSON"}, status=HTTPStatus.BAD_REQUEST)
            return
        payload = explain_with_llm(
            result=data.get("result") if isinstance(data.get("result"), dict) else None,
            question=str(data.get("question") or ""),
            history=data.get("history") if isinstance(data.get("history"), dict) else None,
        )
        self.send_json(payload)

    def send_json(
        self,
        payload: dict,
        status: HTTPStatus = HTTPStatus.OK,
        *,
        send_body: bool = True,
    ) -> None:
        data = encode_json(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if send_body:
            self.wfile.write(data)

    def serve_static(self, request_path: str, *, send_body: bool = True) -> None:
        candidate = resolve_static(request_path)
        if candidate is None:
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        data = candidate.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if send_body:
            self.wfile.write(data)

    def log_message(self, format: str, *args) -> None:
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the garbage classification assistant.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4175)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    # 预热视觉模型，避免首个请求才加载 112MB 权重。
    try:
        from vision.predict import get_predictor

        get_predictor()
    except Exception as exc:  # 缺少 torch / 权重时仍可启动，健康检查会如实报告
        print(f"[warn] 视觉模型预热失败（可继续启动，识别接口会返回错误）：{type(exc).__name__}")
    httpd = ThreadingHTTPServer((args.host, args.port), GarbageAssistantHandler)
    print(f"Garbage Classification Assistant: http://{args.host}:{args.port}/")
    httpd.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
