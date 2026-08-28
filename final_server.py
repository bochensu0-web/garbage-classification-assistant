"""最终启动入口；将原 C 服务路由到最终联调适配层。"""

from __future__ import annotations

import server as c_server
from final_integration import classify_image_bytes, explain_with_llm, get_health


# C 的 HTTP 和静态文件实现保持不变，只替换 A/B 调用端点。
c_server.classify_image_bytes = classify_image_bytes
c_server.explain_with_llm = explain_with_llm
c_server.get_health = get_health


def main() -> int:
    return c_server.main()


if __name__ == "__main__":
    raise SystemExit(main())
