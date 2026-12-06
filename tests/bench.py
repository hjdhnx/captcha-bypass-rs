#!/usr/bin/env python3
"""性能对比：Rust 版 vs 原 Bun/TS 版（HTTP 服务模式）。

用法:
    python3 tests/bench.py [--quick]

输出 Markdown 表格，包含冷启动、单并发延迟分位、并发吞吐与常驻内存。
"""

from __future__ import annotations

import base64
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
TS = "http://127.0.0.1:7788"
RS = "http://127.0.0.1:7789"

QUICK = "--quick" in sys.argv


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def post(base: str, path: str, payload: dict, timeout=180):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        base + path, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
            return resp.status
    except Exception:
        return 0


def bench(base: str, path: str, payload: dict, n: int, concurrency: int) -> dict:
    latencies: list[float] = []
    lock = threading.Lock()

    def worker(count: int):
        local = []
        for _ in range(count):
            start = time.perf_counter()
            post(base, path, payload)
            local.append((time.perf_counter() - start) * 1000)
        with lock:
            latencies.extend(local)

    threads = []
    per_thread = max(1, n // concurrency)
    total_start = time.perf_counter()
    for _ in range(concurrency):
        t = threading.Thread(target=worker, args=(per_thread,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - total_start

    latencies.sort()
    count = len(latencies)

    def pct(p: float) -> float:
        idx = min(count - 1, max(0, int(round(p * (count - 1)))))
        return latencies[idx]

    return {
        "n": count,
        "mean": statistics.mean(latencies),
        "p50": pct(0.5),
        "p95": pct(0.95),
        "rps": count / elapsed if elapsed > 0 else 0,
    }


def warmup(base: str, path: str, payload: dict, times=3):
    for _ in range(times):
        post(base, path, payload)


CASES = []


def build_cases():
    CASES.append(
        ("ocr/text", "/captcha/ocr", {"type": "text", "bg": b64(FIXTURES / "ocr/text/num_0413.png")})
    )
    CASES.append(
        ("ocr/math", "/captcha/ocr", {"type": "math", "bg": b64(FIXTURES / "ocr/math/num_46x8.jpeg")})
    )
    CASES.append(
        ("rotate/single", "/captcha/rotate", {"type": "single", "bg": b64(FIXTURES / "rotate/single/person_cw253.jpg")})
    )
    CASES.append(
        (
            "slide/match",
            "/captcha/slide",
            {
                "type": "match",
                "bg": b64(FIXTURES / "slide/bg3.png"),
                "thumb": b64(FIXTURES / "slide/thumb3.png"),
            },
        )
    )
    CASES.append(
        (
            "detect",
            "/captcha/detect",
            {"type": "detect", "bg": b64(FIXTURES / "ocr/text/zh_中国人民很行.png")},
        )
    )
    CASES.append(
        (
            "rotate/tiktok",
            "/captcha/rotate",
            {
                "type": "tiktok",
                "bg": b64(FIXTURES / "rotate/tiktok/dog1_bg-cw325.png"),
                "thumb": b64(FIXTURES / "rotate/tiktok/dog1_thumb-cw325.png"),
            },
        )
    )


def rss_mb(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) / 1024.0
    except Exception:
        return 0.0


def find_pid(port: int) -> int:
    out = subprocess.run(
        ["bash", "-lc", f"ss -ltnp 2>/dev/null | grep ':{port} ' | sed 's/.*pid=\\([0-9]*\\).*/\\1/'"],
        capture_output=True,
        text=True,
    ).stdout.strip().splitlines()
    return int(out[0]) if out and out[0].isdigit() else 0


def main() -> int:
    build_cases()
    rows = []
    for name, path, payload in CASES:
        warmup(TS, path, payload)
        warmup(RS, path, payload)

        heavy = name in ("rotate/tiktok", "slide/match", "detect")
        n1 = (5 if heavy else 20) if QUICK else (10 if heavy else 60)
        nc = (8 if heavy else 64) if QUICK else (16 if heavy else 200)

        ts1 = bench(TS, path, payload, n1, 1)
        rs1 = bench(RS, path, payload, n1, 1)
        tsc = bench(TS, path, payload, nc, 8)
        rsc = bench(RS, path, payload, nc, 8)

        rows.append((name, ts1, rs1, tsc, rsc))
        print(f"done {name}", flush=True)

    print("\n| 场景 | TS p50 (ms) | Rust p50 (ms) | 加速 | TS p95 | Rust p95 | TS rps(C=8) | Rust rps(C=8) | 吞吐提升 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, ts1, rs1, tsc, rsc in rows:
        print(
            f"| {name} | {ts1['p50']:.1f} | {rs1['p50']:.1f} | {ts1['p50']/rs1['p50']:.1f}x | "
            f"{ts1['p95']:.1f} | {rs1['p95']:.1f} | {tsc['rps']:.1f} | {rsc['rps']:.1f} | "
            f"{rsc['rps']/tsc['rps']:.1f}x |"
        )

    ts_pid, rs_pid = find_pid(7788), find_pid(7789)
    if ts_pid and rs_pid:
        print(f"\n常驻内存 RSS: TS {rss_mb(ts_pid):.0f} MB / Rust {rss_mb(rs_pid):.0f} MB")

    return 0


if __name__ == "__main__":
    sys.exit(main())
