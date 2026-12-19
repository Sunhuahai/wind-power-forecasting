# WindDesk 增强版 Windows Tauri 2 外壳（源码）

目标：在 Windows x64 上用 Tauri 2 WebView 承载现有 WindDesk 1.5 Web 资源与本地 Python sidecar；
Rust 负责进程生命周期与调度入口，Python sidecar 保留原服务兼容和主力算法推理。
本目录只是外壳源码，**未在 Linux 上交叉构建**；需要用 Windows WebView2 + Rust/Tauri CLI 构建，
不得把 `WindDesk-Champion-compat-win-x64.zip`（原版 Python/Web 启动器兼容版）宣称为 Tauri 构建。

## 已验证的 Linux 交叉构建（本地隔离工具链）

已在 `runs/winddesk15/cross` 内安装 Rust 1.92.0（不改全局），并补齐本机 `x86_64-w64-mingw32-windres`/`dlltool` 与 WebView2Loader 导入库，实际执行：
`scripts/build_winddesk_tauri_windows.sh`（等价 `cargo build --release --target x86_64-pc-windows-gnu`）。
产物为 PE32+ Windows GUI `winddesk-champion.exe`（5.2 MB），导入表包含 `WebView2Loader.dll` 与标准 Windows 系统 DLL；
已打包 `WindDesk-Tauri-win-x64.zip`（同包含兼容版 `WindDesk-Champion.exe` sidecar、`WebView2Loader.dll` 与启动脚本）。
外壳会自动查找同目录 sidecar，无需环境变量。**尚未在 Windows 真机启动验收，未签名，未做 NSIS 安装器**；运行需要 WebView2 Runtime。

## Windows 构建步骤

1. 安装 Rust stable、Node.js、Microsoft C++ Build Tools、WebView2 Runtime 与 `cargo install tauri-cli --version "^2"`。
2. 兼容版 ZIP 仅含内嵌完整 Python 运行时的 `WindDesk-Champion.exe`，并不存在 `python/` 或独立 `server.py`。
   推荐设置 `WINDDESK_SIDECAR_EXE=<解压目录>/WindDesk-Champion.exe`，外壳会以 `--demo --no-browser --port 0`
   启动内嵌服务并解析回显回环地址。也可运行 `scripts/build_winddesk_sidecar.py` 解包出 `server.py`、`atlas/`、`web/`、
   `models/`、`portable/` 与运行时目录，再用 `WINDDESK_PYTHON` 指定完整 CPython（不含 `python.exe` 时仍用 `WINDDESK_SIDECAR_EXE`）。
3. 在本目录执行 `cargo tauri build`，产物为 NSIS 安装包；也可用
   `WINDDESK_SIDECAR_EXE=... cargo tauri dev` 验证回环服务拉起。

当前限制：本机 Linux 环境未配置 WebView2/Windows 链接器，只完成源码级实现与配置核对；
Tauri 产物需在 Windows 真机构建后复查窗口、进程退出、杀软与安装目录权限。
