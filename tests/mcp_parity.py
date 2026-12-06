#!/usr/bin/env python3
"""MCP 回归测试。

Part A 协议对拍：同一个 mock HTTP 服务下，逐条比较原版 MCP(bun/TS) 与
Rust 版 `captcha-bypass mcp` 的 stdio JSON-RPC 响应。
Part B 端到端：启动真实 Rust HTTP 服务，让 Rust MCP 的 5 个工具跑真实
图片，并与直接调用 HTTP 接口的 `data` 逐字比较。

用法：python3 tests/mcp_parity.py        # 全跑
      python3 tests/mcp_parity.py --protocol-only   # 只跑协议对拍
"""

from __future__ import annotations

import base64
import http.server
import json
import os
import queue
import socketserver
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "captcha-bypass"
ORIG = Path("/tmp/captcha-bypass-main")
FIXTURES = ROOT / "tests" / "fixtures"
MOCK_PORT = 17788
REAL_PORT = 17789

results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail and not ok else ""))


def b64(rel: str) -> str:
    return base64.b64encode((FIXTURES / rel).read_bytes()).decode()


# ── mock HTTP 服务：对任何请求返回同样的 code:0 响应，并记录请求形态 ──────────
mock_records: list[dict] = []


class MockHandler(http.server.BaseHTTPRequestHandler):
    def _handle(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(n) if n else b""
        mock_records.append(
            {
                "method": self.command,
                "path": self.path,
                "auth": self.headers.get("authorization"),
                "body": body.decode("utf-8", "replace"),
            }
        )
        payload = json.dumps(
            {"code": 0, "msg": "ok", "data": {"ok": True, "from": "mock"}}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = _handle
    do_POST = _handle

    def log_message(self, *args):
        pass


class McpClient:
    """极简 stdio MCP 客户端（newline-delimited JSON-RPC）。"""

    def __init__(self, argv: list[str], cwd: Path | None, env_extra: dict):
        env = os.environ.copy()
        env.update(env_extra)
        self.p = subprocess.Popen(
            argv,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.q: queue.Queue[str] = queue.Queue()

        def reader():
            for line in self.p.stdout:
                self.q.put(line.strip())

        threading.Thread(target=reader, daemon=True).start()
        time.sleep(0.6)

    def notify(self, method: str, params=None):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.p.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.p.stdin.flush()

    def request(self, mid: int, method: str, params=None, timeout=30):
        msg = {"jsonrpc": "2.0", "id": mid, "method": method}
        if params is not None:
            msg["params"] = params
        self.p.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                line = self.q.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                break
            try:
                resp = json.loads(line)
            except json.JSONDecodeError:
                continue
            if resp.get("id") == mid:
                return resp
        return {"_timeout": True}

    def close(self):
        try:
            self.p.terminate()
            self.p.communicate(timeout=3)
        except Exception:
            self.p.kill()


def strip_dynamic(obj):
    """health 的 timestamp 每次不同，比较时剔除。"""
    if isinstance(obj, dict):
        return {k: strip_dynamic(v) for k, v in obj.items() if k != "timestamp"}
    if isinstance(obj, list):
        return [strip_dynamic(v) for v in obj]
    return obj


def part_a() -> None:
    print("\n=== Part A: 协议对拍（原版 TS MCP vs Rust MCP） ===")
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", MOCK_PORT), MockHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    env = {
        "BASE_URL": f"http://127.0.0.1:{MOCK_PORT}",
        "TOKEN": "sk-test",
        "TIMEOUT": "12000",
    }
    ts = McpClient(["bun", "run", "packages/mcp/src/index.ts"], ORIG, env)
    rs = McpClient([str(BIN), "mcp"], None, env)

    init_params = {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "parity", "version": "1"},
    }
    ts.request(1, "initialize", init_params)
    rs.request(1, "initialize", init_params)
    ts.notify("notifications/initialized")
    rs.notify("notifications/initialized")

    seq = [
        (2, "tools/list", {}, "工具清单 / schema 逐字一致"),
        (3, "ping", None, "ping"),
        (4, "tools/call", {"name": "health", "arguments": {}}, "health"),
        (5, "tools/call", {"name": "ocr", "arguments": {"type": "text", "bg": "abc"}}, "ocr 默认 action"),
        (6, "tools/call", {"name": "rotate", "arguments": {"type": "single", "bg": "abc"}}, "rotate"),
        (7, "tools/call", {"name": "slide", "arguments": {"type": "match", "bg": "abc", "thumb": "def"}}, "slide"),
        (8, "tools/call", {"name": "detect", "arguments": {"type": "detect", "bg": "abc"}}, "detect"),
        (9, "tools/call", {"name": "captcha_ocr", "arguments": {"type": "text", "bg": "abc"}}, "manifest 别名不存在"),
        (10, "tools/call", {"name": "ocr", "arguments": {"type": "text"}}, "缺 bg 参数校验"),
        (11, "tools/call", {"name": "nope", "arguments": {}}, "未知工具"),
        (12, "tools/call", {"name": "ocr", "arguments": {"type": "bogus", "bg": "abc"}}, "非法 enum"),
        (13, "tools/call", {"name": "slide", "arguments": {"type": "match", "bg": "abc"}}, "缺 thumb"),
        (14, "resources/list", {}, "resources/list"),
        (15, "prompts/list", {}, "prompts/list"),
        (16, "no/such/method", {}, "未知方法"),
    ]

    for mid, method, params, label in seq:
        a = ts.request(mid, method, params)
        b = rs.request(mid, method, params)
        if "_timeout" in a or "_timeout" in b:
            record(f"A/{label}", False, f"超时 ts={a} rs={b}")
            continue
        ok = strip_dynamic(a) == strip_dynamic(b)
        if not ok:
            print(f"        TS : {json.dumps(a, ensure_ascii=False)[:420]}")
            print(f"        RS : {json.dumps(b, ensure_ascii=False)[:420]}")
        record(f"A/{label}", ok)

    # 记录两版实际发出的 HTTP 请求形态（这里必然不同，作为已知差异展示）
    print("\n  --- 捕获的 HTTP 请求（mock 收到）---")
    for rec in mock_records:
        print(f"        {rec['method']} {rec['path']} auth={rec['auth']} body={rec['body'][:160]}")

    ts.close()
    rs.close()
    srv.shutdown()


def wait_http_ready(url: str, timeout=40) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def http_call(path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(
        f"http://127.0.0.1:{REAL_PORT}{path}", data=data, headers=hdrs,
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def part_b() -> None:
    print("\n=== Part B: 端到端（Rust MCP → 真实 Rust HTTP 服务） ===")
    env = os.environ.copy()
    env.update(PORT=str(REAL_PORT), CAPTCHA_ROOT=str(ROOT))
    srv = subprocess.Popen(
        [str(BIN), "server"], env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        if not wait_http_ready(f"http://127.0.0.1:{REAL_PORT}"):
            record("B/服务启动", False, "HTTP 服务未就绪")
            return
        record("B/服务启动", True)

        mcp = McpClient(
            [str(BIN), "mcp"], None,
            {"BASE_URL": f"http://127.0.0.1:{REAL_PORT}", "TOKEN": "", "TIMEOUT": "120000"},
        )
        mcp.request(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "e2e", "version": "1"}})
        mcp.notify("notifications/initialized")

        cases = [
            ("ocr", "ocr", {"type": "text", "bg": b64("ocr/text/num_0413.png")}),
            ("ocr-math", "ocr", {"type": "math", "bg": b64("ocr/math/num_46x8.jpeg")}),
            ("rotate-single", "rotate", {"type": "single", "bg": b64("rotate/single/tree-cw90.jpg")}),
            ("rotate-tiktok", "rotate", {"type": "tiktok", "bg": b64("rotate/tiktok/dog1_bg-cw325.png"), "thumb": b64("rotate/tiktok/dog1_thumb-cw325.png")}),
            ("slide-match", "slide", {"type": "match", "bg": b64("slide/bg0.png"), "thumb": b64("slide/thumb0.png")}),
            ("detect", "detect", {"type": "detect", "bg": b64("ocr/text/zh_中国人民很行.png")}),
            ("health", "health", {}),
        ]

        mid = 10
        for label, tool, args in cases:
            mid += 1
            direct = http_call("/health" if tool == "health" else f"/captcha/{tool}", None if tool == "health" else args)
            resp = mcp.request(mid, "tools/call", {"name": tool, "arguments": args})
            result = resp.get("result", {})
            if result.get("isError") or "_timeout" in resp:
                record(f"B/{label}", False, f"工具报错: {json.dumps(resp, ensure_ascii=False)[:220]}")
                continue
            try:
                via_mcp = json.loads(result["content"][0]["text"])
            except (KeyError, IndexError, json.JSONDecodeError) as e:
                record(f"B/{label}", False, f"解析失败 {e}: {json.dumps(resp, ensure_ascii=False)[:220]}")
                continue
            ok = strip_dynamic(via_mcp) == strip_dynamic(direct.get("data"))
            if not ok:
                print(f"        HTTP: {json.dumps(direct.get('data'), ensure_ascii=False)[:240]}")
                print(f"        MCP : {json.dumps(via_mcp, ensure_ascii=False)[:240]}")
            summary = json.dumps(via_mcp, ensure_ascii=False)[:70]
            record(f"B/{label}", ok, "" if ok else "结果不一致")
            if ok and label in ("ocr", "ocr-math"):
                print(f"        识别结果: {summary}")

        mcp.close()
    finally:
        srv.terminate()
        try:
            srv.communicate(timeout=5)
        except Exception:
            srv.kill()


def main() -> int:
    if not BIN.exists():
        print(f"缺少二进制: {BIN}，请先 cargo build --release")
        return 2
    protocol_only = "--protocol-only" in sys.argv
    if not ORIG.exists():
        print(f"缺少原版源码: {ORIG}，跳过 Part A")
    else:
        part_a()
    if not protocol_only:
        part_b()

    ok = sum(1 for _, o, _ in results if o)
    print(f"\n=== 汇总: {ok}/{len(results)} 通过 ===")
    for name, o, detail in results:
        if not o:
            print(f"  FAIL {name} {detail}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
