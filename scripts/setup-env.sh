#!/usr/bin/env bash
# captcha-bypass-rs 编译环境一键重建脚本
#
# 用途：在全新 Linux x86_64 机器（或沙箱重置后）恢复完整构建环境。
# 网络策略：默认全部走国内镜像（rsproxy/gh-proxy），可按需切换官方源。
#
# 用法：
#   ./scripts/setup-env.sh                    # 完整环境（Rust 工具链 + Android NDK）
#   ./scripts/setup-env.sh --no-ndk          # 仅 x86_64 构建环境
#   WITH_WIN=1 ./scripts/setup-env.sh --no-ndk  # 额外准备 Windows 交叉编译环境
# 注：Windows SDK 由 cargo-xwin 从微软 CDN 下载，不走国内镜像（耗时较长）。
set -euo pipefail

NO_NDK=false
[[ "${1:-}" == "--no-ndk" ]] && NO_NDK=true
WITH_WIN="${WITH_WIN:-0}"

echo "==> 1/4 Rust 工具链（rsproxy 镜像）"
if ! command -v rustup >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://rsproxy.cn/rustup-init.sh | sh -s -- -y
    source "$HOME/.cargo/env"
fi
export RUSTUP_DIST_SERVER=https://rsproxy.cn
export RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup
rustup target add aarch64-linux-android
rustup component add llvm-tools-preview 2>/dev/null || true

echo "==> 2/4 cargo 镜像源（rsproxy sparse index）"
mkdir -p ~/.cargo
cat > ~/.cargo/config.toml <<'EOF'
[source.crates-io]
replace-with = 'rsproxy-sparse'

[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"

[registries.rsproxy]
index = "sparse+https://rsproxy.cn/index/"

[net]
git-fetch-with-cli = true
EOF

echo "==> 3/4 依赖预取（生成/校验 Cargo.lock）"
cd "$(dirname "$0")/.."
cargo fetch

if [[ "$NO_NDK" == "true" ]]; then
    echo "==> 跳过 Android NDK"
else
    echo "==> 4/4 Android NDK r27c（dl.google.com 直连，失败时走 gh-proxy）"
    NDK_DIR="${ANDROID_NDK_HOME:-/opt/android-ndk-r27c}"
    if [[ ! -d "$NDK_DIR" ]]; then
        TMP_ZIP=$(mktemp -u /tmp/ndk-XXXX.zip)
        URL="https://dl.google.com/android/repository/android-ndk-r27c-linux.zip"
        curl -fsSL -o "$TMP_ZIP" "$URL" \
            || curl -fsSL -o "$TMP_ZIP" "https://gh-proxy.com/$URL"
        unzip -q "$TMP_ZIP" -d "$(dirname "$NDK_DIR")"
        rm -f "$TMP_ZIP"
    fi
    export ANDROID_NDK_HOME="$NDK_DIR"
    echo "    NDK 就绪：$ANDROID_NDK_HOME"
fi

echo
echo "==> 验证构建"
cargo build --release
if [[ "$NO_NDK" == "false" ]]; then
    export ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-/opt/android-ndk-r27c}"
    export PATH="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin:$PATH"
    export CC_aarch64_linux_android=aarch64-linux-android24-clang
    export AR_aarch64_linux_android=llvm-ar
    cargo build --release --target aarch64-linux-android
fi


if [[ "$WITH_WIN" == "1" ]]; then
    echo "==> [Windows] 准备 x86_64-pc-windows-msvc 交叉编译环境"
    command -v cargo-xwin >/dev/null 2>&1 || cargo install cargo-xwin --locked
    RUSTUP_DIST_SERVER=https://rsproxy.cn rustup target add x86_64-pc-windows-msvc
    cargo xwin env --target x86_64-pc-windows-msvc >/dev/null   # 首次触发 SDK/CRT 下载
    SDK=/root/.cache/cargo-xwin/xwin/sdk/lib/um/x86_64
    [[ -e "$SDK/PathCch.lib" ]] || ln -sf pathcch.lib "$SDK/PathCch.lib"   # 大小写敏感文件系统

    if [[ ! -f /opt/ort-win/onnxruntime.lib ]]; then
        URL="https://cdn.pyke.io/0/pyke:ort-rs/ms@1.31.0/x86_64-pc-windows-msvc+directml.tar.lzma2"
        curl -fsSL -o /tmp/ort-win.tar.lzma2 "$URL"
        mkdir -p /opt/ort-win
        python3 - <<'PY'
import io, lzma, tarfile
d = open('/tmp/ort-win.tar.lzma2', 'rb').read()
r = lzma.decompress(d, format=lzma.FORMAT_RAW,
                    filters=[{'id': lzma.FILTER_LZMA2, 'dict_size': 1 << 26}])
tarfile.open(fileobj=io.BytesIO(r)).extractall('/opt/ort-win')
PY
        rm -f /tmp/ort-win.tar.lzma2
    fi
    if [[ ! -f /opt/ort-win/DirectML.lib ]]; then
        printf 'LIBRARY DirectML.dll\nEXPORTS\n    DMLCreateDevice\n    DMLCreateDevice1\n' > /opt/ort-win/DirectML.def
        llvm-dlltool -d /opt/ort-win/DirectML.def -D /opt/ort-win/DirectML.dll \
            -l /opt/ort-win/DirectML.lib -m i386:x86-64
    fi

    eval "$(cargo xwin env --target x86_64-pc-windows-msvc)"
    unset RUSTFLAGS   # cargo-xwin 的空 RUSTFLAGS 会覆盖 target-specific flags
    export ORT_LIB_LOCATION=/opt/ort-win
    export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS="$CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS -C link-arg=DirectML.lib"
    cargo build --release --target x86_64-pc-windows-msvc --bin captcha-bypass
    mkdir -p dist/windows-x64
    cp target/x86_64-pc-windows-msvc/release/captcha-bypass.exe dist/windows-x64/
    cp /opt/ort-win/DirectML.dll dist/windows-x64/
    echo "    Windows 产物：dist/windows-x64/（exe + DirectML.dll 须同目录）"
fi

echo
echo "==> 完成。快速自检："
echo "   ./target/release/captcha-bypass --version"
echo "   ./target/release/captcha-bypass mcp --help   # MCP 子命令（同一二进制）"
echo "   ORT_DYLIB_PATH 无需设置（ORT 已静态链入）"
echo "   models/ 已自包含，无需额外下载"
