# WindDesk 增强版 Windows Tauri 2 外壳（源码）

目标：在 Windows x64 上用 Tauri 2 WebView 承载现有 WindDesk 1.5 Web 资源与本地 Python sidecar；
Rust 负责进程生命周期与调度入口，Python sidecar 保留原服务兼容和主力算法推理。
本目录只是外壳源码，**未在 Linux 上交叉构建**；需要用 Windows WebView2 + Rust/Tauri CLI 构建，
不得把 `WindDesk-Champion-compat-win-x64.zip`（原版 Python/Web 启动器兼容版）宣称为 Tauri 构建。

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
