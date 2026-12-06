#!/usr/bin/env python3
"""识别能力多样化冒烟：合成各种非常规图像/输入，TS 与 Rust CLI 逐用例对比。

用法: python3 tests/smoke_diverse.py
"""
from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
TS = ["bun", "run", str(Path("/tmp/captcha-bypass-main/src/index.ts"))]
RUST = str(ROOT / "target/release/captcha-bypass")
WORK = Path("/tmp/cb-smoke")
WORK.mkdir(exist_ok=True)

CASES: list[dict] = []


def run(cmd: list[str]) -> tuple[str, int]:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return r.stdout.strip() or r.stderr.strip(), r.returncode


def out_json(text: str):
    try:
        start = text.index("{")
        return json.loads(text[start:])
    except Exception:
        return None


def add(name: str, img: Image.Image | None = None, fmt: str | None = None,
        raw_bytes: bytes | None = None, extra: list[str] | None = None,
        kind_args: list[str] | None = None, mode: str = "exact"):
    CASES.append({"name": name, "img": img, "fmt": fmt, "raw": raw_bytes,
                  "extra": extra or [], "args": kind_args or ["captcha", "ocr", "--type", "text"],
                  "mode": mode})


def build_images():
    rng = __import__("random").Random(42)
    w, h = 160, 60

    def texty(img_mode="RGB", bg=(255, 255, 255)):
        fill = bg[0] if img_mode in ("L", "I;16", "I") else bg
        im = Image.new(img_mode, (w, h), fill)
        mono = img_mode in ("L", "I;16", "I", "P")
        d = ImageDraw.Draw(im)
        gray_line = 200 if img_mode == "I;16" else (200,) * 3
        gray_text = 20 if img_mode == "I;16" else (20,) * 3
        for x in range(0, w, 10):
            d.line([(x, 0), (x, h)], fill=gray_line, width=1)
        for i in range(6):
            x0 = 10 + i * 24
            y0 = 10 + rng.randint(0, 20)
            d.text((x0, y0), rng.choice("ABCDEFG0123456789"), fill=gray_text)
        return im

    # 1. 常规格式
    add("png-rgba", texty("RGB").convert("RGBA"), "png")
    add("png-gray", texty().convert("L"), "png")
    add("png-palette", texty().convert("P"), "png")
    add("png-16bit", texty("I;16"), "png")
    add("jpeg-q40", texty(), "jpeg")
    add("bmp", texty(), "bmp")
    add("gif", texty(), "gif")
    add("tiff", texty(), "tiff")
    add("webp", texty(), "webp")  # Jimp 不支持，预期分歧

    # 2. 特殊尺寸
    add("tiny-1x1", Image.new("RGB", (1, 1), (0, 0, 0)), "png")
    add("wide-1200x8", texty().crop((0, 0, 160, 8)).resize((1200, 8)), "png")
    add("tall-8x1200", texty().crop((0, 0, 160, 8)).resize((8, 1200)), "png")
    add("big-800x800", texty().resize((800, 800)), "png")
    add("odd-137x211", texty().resize((137, 211)), "png")

    # 3. 特殊内容
    add("solid-black", Image.new("RGB", (200, 80), (0, 0, 0)), "png")
    add("solid-white", Image.new("RGB", (200, 80), (255, 255, 255)), "png")
    grad = Image.new("L", (200, 80))
    grad.putdata([int((x + y) / 279 * 255) for y in range(80) for x in range(200)])
    add("gradient", grad.convert("RGB"), "png")
    noise = Image.frombytes("RGB", (160, 60), bytes(rng.randrange(256) for _ in range(160 * 60 * 3)))
    add("random-noise", noise, "png")
    add("full-alpha0", Image.new("RGBA", (160, 60), (255, 0, 0, 0)), "png")
    bars = Image.new("RGB", (160, 60))
    bars.putdata([((x // 8) * 40 % 255,) * 3 for y in range(60) for x in range(160)])
    add("hard-bars", bars, "png")

    # 4. 损坏/非法输入
    add("empty-bytes", raw_bytes=b"")
    add("text-as-image", raw_bytes=b"hello world not an image")
    add("truncated-png", raw_bytes=(WORK / "t.png").read_bytes()[:64] if (WORK / "t.png").exists() else b"\x89PNG\r\n\x1a\nxxxxx")

    # 5. 识别参数多样化
    im = texty()
    add("range-empty", im, "png", extra=["--range", ""])
    add("range-unicode", im, "png", extra=["--range", "汉字ＡＢ１２3"])
    add("range-dup-chars", im, "png", extra=["--range", "0011AABB"])

    # 6. 其他能力同样冒烟
    rot = Image.new("RGB", (200, 200), (30, 30, 30))
    d = ImageDraw.Draw(rot)
    d.ellipse([20, 20, 180, 180], fill=(200, 180, 40))
    d.polygon([(100, 10), (140, 100), (60, 100)], fill=(200, 40, 40))
    add("rotate-synthetic", rot, "png", kind_args=["captcha", "rotate", "--type", "single"])
    add("detect-synthetic", texty(), "png", kind_args=["captcha", "detect", "--type", "detect"], mode="coords")


def bytes_of(case: dict) -> bytes:
    if case["raw"] is not None:
        return case["raw"]
    buf = io.BytesIO()
    case["img"].save(buf, format=case["fmt"])
    return buf.getvalue()


def main() -> int:
    build_images()
    same = diverge = 0
    rows = []
    for c in CASES:
        b64 = base64.b64encode(bytes_of(c)).decode()
        args = c["args"] + (["--bg", b64] if "detect" not in c["args"] else ["--bg", b64]) + c["extra"]
        ts_out, _ = run(TS + ["cli"] + args)
        rs_out, _ = run([RUST, "cli"] + args)
        tj, rj = out_json(ts_out), out_json(rs_out)
        if c["mode"] == "coords":
            tj = coords_only(tj)
            rj = coords_only(rj)
        if tj == rj:
            verdict = "一致"
            same += 1
        else:
            verdict = "分歧"
            diverge += 1
        rows.append((c["name"], verdict, brief(tj), brief(rj)))
        print(f"{c['name']:24} {verdict:4} TS={brief(tj):30} RS={brief(rj)}", flush=True)

    print(f"\n一致 {same} / 分歧 {diverge} / 共 {len(CASES)}")
    return 0


def coords_only(j):
    """detect 结果只比坐标（裁剪图 PNG 字节随编码器不同，像素一致即可）。"""
    if isinstance(j, dict) and isinstance(j.get("data"), list):
        return [{"coordinate": t.get("coordinate")} if isinstance(t, dict) and "target" in t else t
                for t in j["data"]]
    return j


def brief(j) -> str:
    if j is None:
        return "<非JSON>"
    if isinstance(j, dict) and "data" in j:
        d = j["data"]
        if isinstance(d, dict):
            keys = ("code", "formula", "cw", "ccw", "targets")
            for k in keys:
                if k in d:
                    v = json.dumps(d[k], ensure_ascii=False)
                    return v[:28]
        return str(d)[:28]
    return json.dumps(j, ensure_ascii=False)[:28]


if __name__ == "__main__":
    sys.exit(main())
