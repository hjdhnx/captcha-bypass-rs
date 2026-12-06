# captcha-bypass-rs

原项目 [Hiram-Wong/captcha-bypass](https://github.com/Hiram-Wong/captcha-bypass)（Bun/TypeScript）的 **Rust 一比一复刻版**。

目标：接口协议、请求/响应格式、验证码识别逻辑与原版完全一致，同时利用 Rust 获得更低的延迟与内存占用。当前与原版 `v1.1.2` 对齐。

## 功能

| 接口 | 说明 | 实现方式 |
| --- | --- | --- |
| `POST /captcha/detect` | 目标检测（点选/匹配题） | YOLO ONNX + 匈牙利算法匹配 |
| `POST /captcha/ocr` | 文字/数学验证码识别 | dddd_ocr ONNX + CTC 贪心解码 |
| `POST /captcha/rotate` | 旋转验证码 | 单图 ONNX / nox CV 模板匹配 / tiktok 圆环采样 |
| `POST /captcha/slide` | 滑块验证码 | match: Canny + TM_CCOEFF_NORMED；compare: absdiff + 阈值 + 形态学 + 轮廓 |
| `GET /health` | 健康检查 | — |
| `GET /docs` | OpenAPI 文档 | 默认关闭（`OPENAPI_ENABLE=true` 开启） |

统一响应格式 `{code, msg, data}`：成功 `code=0`，业务失败 `code=-1`（HTTP 200），参数/认证错误 400/401/404/500。支持 JSON 与 multipart 两种请求体，图片支持 base64 / data URI / URL / 本地路径，可选 `Authorization: Bearer` 鉴权。

三种接入方式全部编译进**同一个二进制**：`server`（HTTP）、`cli`（脚本）、`mcp`（AI Agent，见 [MCP 接入](#mcp-接入同一二进制)）。

## 构建

```bash
# ONNX Runtime（静态库）由 ort 的 download-binaries 特性在首次构建时自动下载并链入，
# 产物为单文件独立二进制，无需系统安装 onnxruntime，也无需 ORT_DYLIB_PATH
cargo build --release

./target/release/captcha-bypass server          # 默认端口 7788
./target/release/captcha-bypass server --port 7789
./target/release/captcha-bypass cli captcha ocr --type text --bg ./1.png
```

`models/` 目录需包含原版模型文件（`detect.onnx`、`ocr_dddd.onnx/json`、`ocr_pp.onnx/json`、`rotate.onnx`），查找顺序：`CAPTCHA_ROOT` 环境变量 → 可执行文件目录 → 当前工作目录。全部配置项与原版一致，通过环境变量（或 `.env`）覆盖，参见 `crates/core/src/config.rs`。

### Android arm64 交叉编译

ORT 静态库 + libc++ 全部链入二进制，产物（约 25MB，strip 后）仅依赖 Android 设备自带的 bionic（`libc/libdl/libm/liblog`），拷到设备即可运行。已验证 52/52 功能对拍与 HTTP 服务模式。

```bash
# 需要 Android NDK r27+（链接器与 libc++ 静态链接已在 .cargo/config.toml 配置）
export ANDROID_NDK_HOME=/opt/android-ndk-r27c
export PATH="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin:$PATH"
export CC_aarch64_linux_android=aarch64-linux-android24-clang
export AR_aarch64_linux_android=llvm-ar
cargo build --release --target aarch64-linux-android
# 产物：target/aarch64-linux-android/release/captcha-bypass

# 设备上运行（Termux / adb shell），无需任何外部 so
./captcha-bypass server --port 7788
```

### Windows x86_64 交叉编译（MSVC 静态版）

在 Linux 上用 `cargo-xwin` + clang/lld-link 交叉编译 `x86_64-pc-windows-msvc`，ORT 1.31.0 静态链入，产物为 **27MB 的 `captcha-bypass.exe`**。已归档于 `dist/windows-x64/`。

```bash
# 一次性环境（SDK 下载较慢，走微软 CDN）
cargo install cargo-xwin --locked
RUSTUP_DIST_SERVER=https://rsproxy.cn rustup target add x86_64-pc-windows-msvc
cargo xwin env --target x86_64-pc-windows-msvc >/dev/null   # 触发 Windows SDK/CRT 下载

# pyke 的 Windows ORT 静态库（1.31.0，DirectML 编译版，内含 onnxruntime.lib 与 DirectML.dll）
curl -fL -o /tmp/ort-win.tar.lzma2 \
  "https://cdn.pyke.io/0/pyke:ort-rs/ms@1.31.0/x86_64-pc-windows-msvc+directml.tar.lzma2"
python3 -c "import lzma,tarfile,io; d=open('/tmp/ort-win.tar.lzma2','rb').read(); \
  r=lzma.decompress(d,format=lzma.FORMAT_RAW,filters=[{'id':lzma.FILTER_LZMA2,'dict_size':1<<26}]); \
  tarfile.open(fileobj=io.BytesIO(r)).extractall('/opt/ort-win')"
# 包里只有 DirectML.dll，需从 DLL 生成导入库；并补 SDK 里大小写不匹配的 PathCch.lib
printf 'LIBRARY DirectML.dll\nEXPORTS\n    DMLCreateDevice\n    DMLCreateDevice1\n' > /opt/ort-win/DirectML.def
llvm-dlltool -d /opt/ort-win/DirectML.def -D /opt/ort-win/DirectML.dll \
  -l /opt/ort-win/DirectML.lib -m i386:x86-64
SDK=/root/.cache/cargo-xwin/xwin/sdk/lib/um/x86_64
ln -sf pathcch.lib "$SDK/PathCch.lib"

# 编译（也可 WITH_WIN=1 ./scripts/setup-env.sh 一键完成）
eval "$(cargo xwin env --target x86_64-pc-windows-msvc)"
unset RUSTFLAGS   # cargo-xwin 的空 RUSTFLAGS 会覆盖 target-specific flags
export ORT_LIB_LOCATION=/opt/ort-win
export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS="$CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS -C link-arg=DirectML.lib"
cargo build --release --target x86_64-pc-windows-msvc --bin captcha-bypass
```

**部署**：`captcha-bypass.exe` 与 `DirectML.dll` 同目录，`models/` 放二进制同目录或工作目录（路径规则同上）。exe 还依赖 Windows 自带的 UCRT 与 **VC++ 2015-2022 运行库**（`MSVCP140.dll`/`VCRUNTIME140.dll`，多数机器已随其他软件安装）。

**与 Linux/Android 静态版的差异**：pyke 的 Windows 预编译 ORT 一律带 DirectML，且 lld-link 不支持 MSVC 的 `/DELAYLOAD`，因此 `DirectML.dll` 会进入导入表、需随附；程序只使用 CPU EP，不会真正调用 DML（在 wine 下会打印一行 `Failed to create DXGI factory.`，识别结果不受影响）。若需完全无外部 DLL，只能改用 ONNX Runtime 官方 CPU 版动态库或自行重编 ORT。

**验证**：wine 9.0 下 `--version`、CLI OCR 正常；HTTP 服务模式 6 个场景（ocr/text、ocr/math、rotate/single、detect、slide/match、rotate/tiktok）与 Linux 版**逐字一致**。注意 Windows 命令行有 32767 字符上限，大图不能直接走 CLI 的 `--bg` 参数，应走 HTTP 或文件接口。

### ORT / SVE 兼容性说明

验证过程中发现 onnxruntime 1.24.x 的 MLAS SVE 内核（`elementwise_sve_asm.S`，使用 FEXPA 做 exp 近似）对 rotate 模型（MobileNetV3 风格，Sigmoid/Pow 等 elementwise 算子）会产生错误输出，而 NEON 内核结果与 x86_64 完全一致。该问题在 QEMU 模拟（`-cpu max`，SVE 开启）下可复现：

- **无 SVE 的设备**（绝大多数 ARMv8.x 手机）：已验证 52/52 对拍全部正确；
- **ARMv9 旗舰（暴露 SVE2 的内核，如天玑 9000 系）**：rotate 接口可能返回错误角度。静态链入后无法像动态链接那样运行时更换 so，规避方式需重新编译 ORT（cmake 选项 `onnxruntime_USE_SVE` 默认 OFF）或等上游修复后升级。

该问题源于 ORT 上游，本复刻的推理前后处理与识别逻辑不受影响。

## MCP 接入（同一二进制）

原版 `packages/mcp` 是独立的 Node 包（`.mcpb`，需 node ≥ 20）；本版把它**编译进同一个 `captcha-bypass` 可执行文件**，作为 `mcp` 子命令启动，无需额外文件、无需 Node/Bun。它不含模型推理，只是通过 HTTP 代理到一个已运行的服务：

```bash
# 1) 先启动服务
./captcha-bypass server --port 7788

# 2) MCP 客户端把 command 指向同一个二进制（stdio 传输）
```

通用 `mcpServers` 配置（Codex / Cherry Studio / Claude Desktop 等）：

```json
{
  "mcpServers": {
    "captcha-bypass": {
      "command": "/absolute/path/to/captcha-bypass",
      "args": ["mcp", "--base-url", "http://127.0.0.1:7788"],
      "env": { "TOKEN": "sk-xxx", "TIMEOUT": "120000" }
    }
  }
}
```

| 配置 | CLI 参数 | 环境变量 | 默认值 |
| --- | --- | --- | --- |
| 服务地址 | `--base-url` | `BASE_URL` | `127.0.0.1:7788`（未带协议时自动补 `http://`） |
| 认证令牌 | `--token` | `TOKEN` | 空；服务端 `AUTH_KEYS` 启用时必填，按 `Authorization: Bearer` 发送 |
| 单次请求超时 | `--timeout` | `TIMEOUT` | `120000` ms |

工具名、标题、描述、入参 JSON Schema 与原版 `tools/list` **逐字一致**：`detect`、`ocr`、`rotate`、`slide`、`health`（`ocr.action` 默认 `onnx`，全部标注 `readOnlyHint`）。stdio 采用 newline-delimited JSON-RPC，日志只写 stderr，不污染协议流。

### 与原版 MCP 的差异

原版 `packages/mcp/src/executor/request.ts` 把工具参数展开进 axios config 的顶层未知字段，且 `method` 默认 `GET`，实测发出的请求是 `GET /captcha/ocr`（无 query、无 body），参数全部丢失 —— 除 `health` 外四个识别工具在真实服务上必然失败（服务端只接受 POST + JSON body）。本版：

- **协议层完全对齐**：`initialize` / `tools/list` / `ping` / 参数校验 / 未知工具 / 未知方法 / 错误文案等 15 条用例与原版逐字一致；
- **转发层按服务端真实 API 修正**：`ocr` / `rotate` / `slide` / `detect` 改为 `POST /captcha/*` + JSON body，`health` 保持 GET，工具真正可用；
- 默认地址未带协议时自动补 `http://`（原版会当相对路径而请求失败）。

> 验证：`python3 tests/mcp_parity.py` → **23/23**（15 条协议对拍 + 8 条端到端真实识别，含 `0413`、`46*8=368`）。Windows 版在 wine 下 `initialize` / `tools/list` / `health` 与 Linux 版逐字一致。

## 架构

```
src/main.rs             入口：server / cli / mcp 子命令
crates/core
  ├─ ort.rs             onnxruntime 会话池 + CTC 解码 + 匈牙利算法
  ├─ cv.rs              纯 Rust 图像学：灰度/高斯/Canny/膨胀/模板匹配/仿射/连通域
  ├─ image.rs           解码嗅探 + Jimp 2-pass 缩放算法精确移植
  ├─ captcha/           detect / ocr / rotate / slide 四类识别管线
  ├─ ai.rs              LLM 兜底（openai / anthropic / google / ollama）
  ├─ api.rs / response.rs / format.rs / config.rs / logger.rs
crates/server           axum HTTP 服务（路由 / CORS / 鉴权 / multipart）
crates/cli              clap 子命令
crates/mcp              MCP stdio 服务（手写 JSON-RPC，无新依赖；编入同一二进制）
tests/                  parity.py（CLI）· server_parity.py（HTTP）· mcp_parity.py（MCP）· bench.py（性能）
```

关键移植细节（均以原实现逐字节对拍验证）：

- **Jimp 缩放**：完整移植 Grant Galitz 两遍缩放器（缩小用 alpha 加权面积平均，放大用端点复制线性插值，f32 中间缓冲，`Math.round = floor(x+0.5)`）。
- **OpenCV 行为对齐**：RGBA2GRAY 浮点系数 `0.299R+0.587G+0.114B`；`GaussianBlur(3×3, σ=0)` 用二项核 `[1,2,1]/4` + `BORDER_REFLECT_101`；Canny 为 OpenCV 4.x `canny.simd.hpp` 的精确移植（L1 梯度、TG22 整数 NMS、8 连通滞回）。对拍结果与 cv2 4.13 `ndiff=0`。
- **matchTemplate 性能**：AVX2 手写向量化（8 路浮点，保持与标量一致的逐元素「乘后加」舍入顺序，结果位级相同）+ rayon 按输出行分块并行，纯 Rust 反超 opencv.js WASM；无 AVX2 的机器自动回退标量路径，行为不变。
- **响应键序**：200 为 `{code,data,msg}`，业务失败为 `{code,data:null,msg}`，4xx/5xx 为 `{code,msg,data:null}`，与 Elysia 序列化顺序一致（`serde_json preserve_order`）。

## 测试与性能

三个对拍脚本逐用例同时运行 Rust 与原 TS 版并 diff JSON 输出：

```bash
python3 tests/parity.py         # CLI 对拍：52/52 通过
python3 tests/server_parity.py  # HTTP 对拍：18/18 通过（含 CORS/multipart/错误码）
python3 tests/mcp_parity.py     # MCP 对拍：23/23 通过（15 协议 + 8 端到端）
python3 tests/bench.py          # 性能对比
```

`mcp_parity.py` 的 Part A 用同一个 mock HTTP 服务同时启动原版 TS MCP 与 Rust MCP，逐条 diff stdio 响应；Part B 启动真实 HTTP 服务，让 MCP 五个工具跑真实图片并与直接 HTTP 调用的 `data` 比对。

功能对拍覆盖：全部 demo 图 OCR 文本/数学、字符范围过滤、base64/dataURI 输入、rotate 三种模式、detect 检测与匹配（坐标级比较）、6 组滑块 match + 3 组 compare、错误码路径。OCR 输出与原版逐字符一致（含 `３１ｃb76`、`KE4á` 等识别怪癖），rotate 角度与 detect 坐标完全一致。

### 性能对比（HTTP 服务模式，同机对测）

| 场景 | TS p50 (ms) | Rust p50 (ms) | 延迟加速 | TS rps(C=8) | Rust rps(C=8) | 吞吐提升 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ocr/text | 86.1 | 7.8 | 11.1x | 11.8 | 163.2 | 13.8x |
| ocr/math | 83.2 | 7.5 | 11.1x | 12.1 | 169.2 | 14.0x |
| rotate/single | 228.0 | 18.8 | 12.1x | 4.4 | 62.3 | 14.1x |
| detect | 239.5 | 22.3 | 10.7x | 4.2 | 63.3 | 15.2x |
| slide/match | 5.2 | 2.6 | 2.0x | 216.6 | 791.1 | 3.7x |
| rotate/tiktok | 678.8 | 6.9 | **98.2x** | 1.5 | 465.1 | 316.8x |

- ONNX 推理路径（ocr / rotate / detect）p50 延迟约 **11~12x**（默认 `ORT_INTRA_THREADS=4` 多线程推理 + 全量图优化），并发吞吐约 **14~15x**。
- slide/match 通过 AVX2 手写向量化 + rayon 行级并行实现纯 Rust 反超 opencv.js（2.0x；matchTemplate 5.7ms → 1.2ms，膨胀 1.5ms → 0.8ms）。
- rotate/tiktok：原逐角度整图 warpAffine（180+5 次）改为仅在 540 个采样点处做位级等价的双线性插值，**161ms → 6.9ms（约 24x，对 TS 达 98x）**，结果逐位一致。
- AI-OCR 兜底（`action:"ai"`，OpenAI/Anthropic/Google/Ollama）已用 mock LLM 服务端到端验证：文字/数学（LaTeX 规整 + 求值）/异常透传行为与 TS 原版逐字一致。
- 常驻内存 RSS：TS 668 MB / Rust 480 MB（约 -28%）。
- 调优建议：低延迟场景保持默认 `ORT_INTRA_THREADS=4`；极致吞吐（高并发、p95 敏感）可设为 `1`，单请求延迟换更高的并发稳定性。

## 已知差异

- **MCP 转发行为**：原版 MCP 用 GET 且丢弃参数（实质不可用），本版改为 POST + JSON body；协议层逐字一致，详见 [与原版 MCP 的差异](#与原版-mcp-的差异)。另：原版 `packages/skills`（纯 Markdown 技能文档）未复刻，非运行时功能。
- `/docs` 为简化的 OpenAPI JSON，未复刻 Scalar UI。
- PNG 编码器字节与 Jimp/pngjs 不同（像素内容一致），detect 裁剪图经像素级比对一致。
- AI-OCR 兜底已实现并经 mock LLM 端到端对拍：5 种 provider（openai / openai-response / anthropic / google / ollama）的请求路径、鉴权方式、响应解析与原版逐字一致（已修正原版 `formatApiHost` 死代码导致的差异——本版与原版 SDK 行为对齐，`AI_BASE_URL` 原样使用，不自动补 `/v1`）。
- **图像格式为原版超集**：额外支持 WebP 解码（原版 Jimp 不支持，会报错）。多样化冒烟（28 例：9 种格式 / 特殊尺寸 / 特殊内容 / 损坏输入 / 参数边界）26 例与原版逐字一致。
- **嗅探通过但数据损坏的图片**错误信息不同（原版为 Jimp 内部错误串，本版为 image-crate 详情）；错误码 `-1`、`data:null` 行为一致。
- 新增环境变量 `ORT_POOL_SIZE`（默认 2）：ONNX 会话池大小；`ORT_INTRA_THREADS`（默认 4）：单次推理的 intra-op 线程数，0 表示交由 onnxruntime 决定。两者均为 Rust 版独有。

## 能力扩展（原版不具备）

- **ddddocr 引擎**：原版仓库自带 `ocr_dddd.onnx` 但预处理只支持 3 通道（切 dddd 必然报错）。本版支持 `OCR_SHAPE` 1 通道灰度输入（ITU-R 601-2 亮度，对齐 PIL `convert('L')`），配置见 `.env.example` 的 dddd 段落。实测中文/数字/字母均能识别，部分图比 pp 引擎更准，可按验证码类型选用。
- **构建环境持久化**：`scripts/setup-env.sh` 一键重建（Rust 工具链 + cargo 国内镜像 + Android NDK r27c），`models/` 与 `public/` 已自包含于仓库（约 161MB），整个项目目录拷走即可在任意 Linux x86_64 机器重建构建能力。
