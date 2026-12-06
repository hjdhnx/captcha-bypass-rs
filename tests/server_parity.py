#!/usr/bin/env python3
"""HTTP 服务层对照测试：Rust 版 vs 原 Bun/Elysia 版。

需要两个服务已启动（见 run 脚本）。默认端口：TS=7788，Rust=7789。
"""

from __future__ import annotations

import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
TS = "http://127.0.0.1:7788"
RS = __import__("os").environ.get("RS_URL", "http://127.0.0.1:7789")

results = []


def request(base: str, path: str, method="GET", body=None, headers=None, raw=False):
    url = base + path
    data = None
    hdrs = dict(headers or {})
    if body is not None:
        if isinstance(body, (dict, list)):
            data = json.dumps(body).encode()
            hdrs.setdefault("Content-Type", "application/json")
        else:
            data = body
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = resp.read()
            status = resp.status
            resp_headers = dict(resp.headers)
    except urllib.error.HTTPError as err:
        payload = err.read()
        status = err.code
        resp_headers = dict(err.headers)
    if raw:
        return status, payload, resp_headers
    try:
        parsed = json.loads(payload.decode() or "{}")
    except json.JSONDecodeError:
        parsed = {"_raw": payload[:200].decode(errors="replace")}
    return status, parsed, resp_headers


def check(name: str, path: str, method="GET", body=None, headers=None, ignore=(), compare_order=False):
    ts_status, ts_body, ts_headers = request(TS, path, method, body, headers)
    rs_status, rs_body, rs_headers = request(RS, path, method, body, headers)

    def clean(obj):
        if isinstance(obj, dict):
            return {
                k: clean(v) for k, v in obj.items() if k not in ignore
            }
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        return obj

    ok = ts_status == rs_status and clean(ts_body) == clean(rs_body)
    if compare_order:
        ok = ok and json.dumps(ts_body, ensure_ascii=False) == json.dumps(rs_body, ensure_ascii=False)

    results.append((name, ok))
    if ok:
        print(f"  PASS  {name}  [{ts_status}]")
    else:
        print(f"  FAIL  {name}")
        print(f"        ts [{ts_status}]: {json.dumps(ts_body, ensure_ascii=False)[:260]}")
        print(f"        rs [{rs_status}]: {json.dumps(rs_body, ensure_ascii=False)[:260]}")


def png_b64(name: str) -> str:
    return base64.b64encode((FIXTURES / name).read_bytes()).decode()


def multipart(fields: dict[str, tuple[str | None, bytes, str]]) -> tuple[bytes, dict]:
    """filename 为 None 时按普通文本字段发送。"""
    boundary = "----parityboundary"
    parts = []
    for key, (filename, content, ctype) in fields.items():
        if filename is None:
            disposition = f'Content-Disposition: form-data; name="{key}"'
        else:
            disposition = f'Content-Disposition: form-data; name="{key}"; filename="{filename}"'
        parts.append(
            f"--{boundary}\r\n{disposition}\r\nContent-Type: {ctype}\r\n\r\n".encode()
            + content
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def main() -> int:
    check("health", "/health", ignore=("timestamp",))
    check("404", "/nope")
    check("captcha-ocr-404-on-get", "/captcha/ocr")

    ocr_body = {"type": "text", "bg": png_b64("ocr/text/num_0413.png")}
    check("ocr-json", "/captcha/ocr", "POST", ocr_body, compare_order=True)

    check("ocr-json-math", "/captcha/ocr", "POST", {"type": "math", "bg": png_b64("ocr/math/num_46x8.jpeg")})
    check("ocr-range", "/captcha/ocr", "POST", {**ocr_body, "range": "0123456789"})
    check("ocr-invalid-type", "/captcha/ocr", "POST", {"type": "bogus", "bg": png_b64("ocr/text/num_0413.png")})
    check("ocr-missing-bg", "/captcha/ocr", "POST", {"type": "text"})
    check("ocr-bad-image", "/captcha/ocr", "POST", {"type": "text", "bg": "bm90YW5pbWFnZQ=="})
    check("bad-json", "/captcha/ocr", "POST", b"{oops")

    rotate_body = {"type": "single", "bg": png_b64("rotate/single/tree-cw90.jpg")}
    check("rotate-single", "/captcha/rotate", "POST", rotate_body)
    check("rotate-nox-no-thumb", "/captcha/rotate", "POST", {"type": "nox", "bg": png_b64("rotate/nox/3d_bg-cw85.png")})

    detect_body = {"type": "detect", "bg": png_b64("ocr/text/zh_中国人民很行.png")}
    check("detect", "/captcha/detect", "POST", detect_body, ignore=("target",))

    slide_body = {
        "type": "match",
        "bg": png_b64("slide/bg3.png"),
        "thumb": png_b64("slide/thumb3.png"),
    }
    check("slide-match", "/captcha/slide", "POST", slide_body)
    check("slide-missing-thumb", "/captcha/slide", "POST", {"type": "match", "bg": png_b64("slide/bg3.png")})

    # multipart 上传（文本字段 + 图片文件）
    body, headers = multipart(
        {
            "type": (None, b"text", "text/plain"),
            "bg": ("num.png", (FIXTURES / "ocr/text/num_0413.png").read_bytes(), "image/png"),
        }
    )
    check("ocr-multipart", "/captcha/ocr", "POST", body, headers)

    body, headers = multipart(
        {
            "type": (None, b"match", "text/plain"),
            "bg": ("bg.png", (FIXTURES / "slide/bg3.png").read_bytes(), "image/png"),
            "thumb": ("thumb.png", (FIXTURES / "slide/thumb3.png").read_bytes(), "image/png"),
        }
    )
    check("slide-multipart", "/captcha/slide", "POST", body, headers)

    # CORS
    ts_status, _, ts_headers = request(
        TS, "/captcha/ocr", "OPTIONS", None, {"Origin": "http://x", "Access-Control-Request-Method": "POST"}
    )
    rs_status, _, rs_headers = request(
        RS, "/captcha/ocr", "OPTIONS", None, {"Origin": "http://x", "Access-Control-Request-Method": "POST"}
    )
    keys = ["Access-Control-Allow-Methods", "Access-Control-Expose-Headers", "Access-Control-Max-Age"]

    def lower(d):
        return {k.lower(): v for k, v in d.items()}

    ts_l, rs_l = lower(ts_headers), lower(rs_headers)
    ok = ts_status == rs_status and all(
        ts_l.get(k.lower()) == rs_l.get(k.lower()) for k in keys
    )
    print(f"  {'PASS' if ok else 'FAIL'}  cors-preflight  [{ts_status}/{rs_status}]")
    if not ok:
        print(f"        ts: { {k: ts_headers.get(k) for k in keys} }")
        print(f"        rs: { {k: rs_headers.get(k) for k in keys} }")
    results.append(("cors-preflight", ok))

    passed = sum(1 for _, ok in results if ok)
    print(f"\n结果: {passed}/{len(results)} 通过")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
