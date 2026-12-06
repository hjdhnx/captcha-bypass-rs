#!/usr/bin/env python3
"""Rust 复刻版与原 Bun/TS 实现的端到端对照测试。

用法:
    python3 tests/parity.py            # 跑全部用例
    python3 tests/parity.py --verbose  # 打印每条用例

退出码 0 表示全部一致。
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
RUST_BIN = Path(os.environ.get("RUST_BIN", ROOT / "target" / "release" / "captcha-bypass"))
TS_ROOT = Path(os.environ.get("TS_ROOT", "/tmp/captcha-bypass-main"))

VERBOSE = "--verbose" in sys.argv

CASES: list[dict] = []


def add(name, args, compare="exact"):
    CASES.append({"name": name, "args": args, "compare": compare})


def build_cases():
    text_dir = FIXTURES / "ocr" / "text"
    for p in sorted(text_dir.iterdir()):
        add(f"ocr/text/{p.name}", ["captcha", "ocr", "--type", "text", "--bg", str(p)])

    math_dir = FIXTURES / "ocr" / "math"
    for p in sorted(math_dir.iterdir()):
        add(f"ocr/math/{p.name}", ["captcha", "ocr", "--type", "math", "--bg", str(p)])

    # range 过滤
    add(
        "ocr/text/range-digits",
        ["captcha", "ocr", "--type", "text", "--bg", str(FIXTURES / "ocr/text/num_646686.png"), "--range", "0123456789"],
    )
    add(
        "ocr/math/range",
        ["captcha", "ocr", "--type", "math", "--bg", str(FIXTURES / "ocr/math/num_46x8.jpeg"), "--range", "0123456789*"],
    )

    # base64 / data URI 输入
    raw = base64.b64encode((FIXTURES / "ocr/text/num_0413.png").read_bytes()).decode()
    add("ocr/text/base64-raw", ["captcha", "ocr", "--type", "text", "--bg", raw])
    add(
        "ocr/text/data-uri",
        ["captcha", "ocr", "--type", "text", "--bg", f"data:image/png;base64,{raw}"],
    )

    # 旋转
    for p in sorted((FIXTURES / "rotate" / "single").iterdir()):
        add(f"rotate/single/{p.name}", ["captcha", "rotate", "--type", "single", "--bg", str(p)])
    nox_bg = FIXTURES / "rotate/nox/3d_bg-cw85.png"
    nox_th = FIXTURES / "rotate/nox/3d_thumb-cw85.png"
    add("rotate/nox/3d", ["captcha", "rotate", "--type", "nox", "--bg", str(nox_bg), "--thumb", str(nox_th)])
    for n in (1, 2, 3):
        bg = next((FIXTURES / "rotate/tiktok").glob(f"dog{n}_bg*.png"))
        th = next((FIXTURES / "rotate/tiktok").glob(f"dog{n}_thumb*.png"))
        add(f"rotate/tiktok/dog{n}", ["captcha", "rotate", "--type", "tiktok", "--bg", str(bg), "--thumb", str(th)])

    # 目标检测
    for p in [
        FIXTURES / "ocr/text/zh_中国人民很行.png",
        FIXTURES / "ocr/text/en-num_GRMKPN.jpg",
        FIXTURES / "rotate/tiktok/dog1_bg-cw325.png",
    ]:
        add(f"detect/detect/{p.name}", ["captcha", "detect", "--type", "detect", "--bg", str(p)], "detect")

    add(
        "detect/match/zh",
        [
            "captcha", "detect", "--type", "match",
            "--bg", str(FIXTURES / "ocr/text/zh_中国人民很行.png"),
            "--thumb", str(FIXTURES / "ocr/text/zh_囤敦.png"),
        ],
        "detect",
    )

    # 滑块
    slide_dir = FIXTURES / "slide"
    for i in range(6):
        add(
            f"slide/match/{i}",
            [
                "captcha", "slide", "--type", "match",
                "--bg", str(slide_dir / f"bg{i}.png"),
                "--thumb", str(slide_dir / f"thumb{i}.png"),
            ],
        )
    for i in range(3):
        add(
            f"slide/compare/{i}",
            [
                "captcha", "slide", "--type", "compare",
                "--bg", str(slide_dir / f"cmp_bg{i}.png"),
                "--thumb", str(slide_dir / f"cmp_thumb{i}.png"),
            ],
        )

    # 错误处理
    add("error/ocr-invalid-type", ["captcha", "ocr", "--type", "bogus", "--bg", str(FIXTURES / "ocr/text/num_0413.png")], "code")
    add("error/ocr-missing-file", ["captcha", "ocr", "--type", "text", "--bg", "/nonexistent.png"], "code")
    add(
        "error/slide-invalid-type",
        [
            "captcha", "slide", "--type", "bogus",
            "--bg", str(slide_dir / "bg0.png"), "--thumb", str(slide_dir / "thumb0.png"),
        ],
        "code",
    )


def run_rust(args: list[str]) -> dict:
    proc = subprocess.run(
        [str(RUST_BIN), "cli", *args],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(ROOT),
    )
    return parse_json(proc.stdout)


def run_ts(args: list[str]) -> dict:
    env = dict(os.environ)
    env["LOG_LEVEL"] = "none"
    env["NODE_ENV"] = "production"
    proc = subprocess.run(
        ["bun", "src/index.ts", "cli", *args],
        capture_output=True,
        text=True,
        timeout=900,
        cwd=str(TS_ROOT),
        env=env,
    )
    return parse_json(proc.stdout)


def parse_json(text: str) -> dict:
    text = text.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"_raw": text}


def strip_targets(data):
    if isinstance(data, list):
        return [
            {"coordinate": item.get("coordinate")} if isinstance(item, dict) and "target" in item else item
            for item in data
        ]
    return data


def main() -> int:
    build_cases()
    failures = 0
    passed = 0

    for case in CASES:
        rust = run_rust(case["args"])
        ts = run_ts(case["args"])

        if case["compare"] == "detect":
            r = strip_targets(rust.get("data"))
            t = strip_targets(ts.get("data"))
            ok = rust.get("code") == ts.get("code") and r == t
        elif case["compare"] == "code":
            ok = rust.get("code") == ts.get("code")
        else:
            ok = rust == ts

        if ok:
            passed += 1
            if VERBOSE:
                print(f"  PASS  {case['name']}")
        else:
            failures += 1
            print(f"  FAIL  {case['name']}")
            print(f"        rust: {json.dumps(rust, ensure_ascii=False)[:300]}")
            print(f"        ts  : {json.dumps(ts, ensure_ascii=False)[:300]}")

    total = len(CASES)
    print(f"\n结果: {passed}/{total} 通过, {failures} 失败")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
