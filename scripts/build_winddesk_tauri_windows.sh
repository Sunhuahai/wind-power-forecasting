#!/bin/bash
# Cross-build the Windows x64 Tauri 2 shell with the isolated toolchain under runs/winddesk15/cross.
# Requires local Rust >=1.92 (installed with rustup-init into cross/rustup), Tauri crates in cross/cargo,
# and the verified WebView2Loader.dll.lib from webview2-com-sys in the cargo registry.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
C="${WINDDESK_CROSS_DIR:-$ROOT/runs/winddesk15/cross}"
TOOLCHAIN="${WINDDESK_RUST_TOOLCHAIN:-$C/rustup/toolchains/1.92.0-x86_64-unknown-linux-gnu}"
export RUSTUP_HOME="$C/rustup" CARGO_HOME="$C/cargo"
export CARGO_TARGET_DIR="$C/target-tauri"
export PATH="$TOOLCHAIN/bin:$C/tc/bin:$C/links:$PATH"
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER="$C/links/x86_64-pc-windows-gnu-tauri"
export RUSTFLAGS="--remap-path-prefix=$ROOT=/src --remap-path-prefix=$HOME=/build ${RUSTFLAGS:-}"
cd "$ROOT/deploy/winddesk/tauri"
cargo build --release --target x86_64-pc-windows-gnu --offline
file "$CARGO_TARGET_DIR/x86_64-pc-windows-gnu/release/winddesk-champion.exe"
