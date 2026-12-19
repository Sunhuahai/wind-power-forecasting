# Wind Atlas 跨平台客户端

2026-12-19 交付的 Rust 独立桌面客户端：本地回环 HTTP 服务 + 浏览器航电风格界面，覆盖超短期滚动、日前、七日中期和 Open-Meteo 气象自动下载。Windows 原版 WindDesk 1.5 继续独立维护，二者按“独立配套版 + 可选启动入口”并存。

## 定位与数据边界

- **只读模型，不训练**：运行时只读取与可执行文件同目录（macOS `.app` 可在 `Contents/Resources`）的 `models.json`。模型由 `src/windpower/fleet/desktop_models.py` 仅在训练窗（2023-12-11 至 2025-10-18）拟合导出，未读取测试集，也未使用 `--unlock-test`。内部试用包包含该模型；不含真实 SCADA、原始站点库或 `.env`。
- **研究模型口径**：超短期为 24 个提前量、每个 60 棵树的轻量滞后树（最近 12 个十分钟总功率，单位 MW）；日前/中期为逐提前日的风速梯度树 + 风速样条曲线（各 180 棵树，输出小时均值 MW）。它们与历史回放中的 V7 / V33 融合模型不同，不是正式考核结果。
- **气象来源**：运行时自动从 Open-Meteo `gfs_global` 获取当前日期起 8 天逐小时风速/风向（北京时间 UTC+8，m/s、度）。滚动试算没有固定 GFS 18Z 批次证明，受 Open-Meteo 非商用条款约束；页面与输出不显示站点名、经纬度，不替代 WindDesk 原有严格 GFS 18Z `request.json` 采集流程。
- **输入约束**：
  - 超短期：CSV 首行 `time,power_mw`，北京时间 `YYYY-MM-DD HH:MM`，连续 10 分钟、严格递增、不晚于当前时间，功率 0–52.16 MW，至少 12 行，取最后 12 行；与训练期重叠或首行/格式错误会被拒绝。`scada.csv` 跟随超过 30 分钟未更新时暂停自动滚动并显示原因。
  - 七日/日前：192 个小时必须从接收日 00:00 起连续对齐，时区偏移 28800、单位 m/s 与 °；缺测、越界、错序、跨日或旧日期快照会被拒绝。
- **弱网与旧快照**：正常每 6 小时检查更新，失败后 15 分钟重试；失败或断网时保留已有旧快照并标记过期（状态“旧快照 · 等待重试”/模式“旧快照 · 查看日期”）。启动缓存会校验日期、7 天结构、24 点长度与数值有限性，损坏缓存按无快照处理。暂停状态写入用户目录 `paused` 文件并跨重启保留。
- **本地安全**：仅监听 `127.0.0.1` 随机端口；校验 `Host` 与 POST 的 `Origin`、`Content-Type: text/plain`；响应含 `X-Frame-Options: DENY`、`CSP`、`no-store`；页面内“退出程序”调用同源 POST `/quit` 结束服务。

## 界面与功能

- 三页签：超短期（实测跟随/文件试算、持续性基线、24 个十分钟点、CSV 导出）、日前、七日中期（逐日切换、树/样条双曲线、风速读数、每日电量、CSV 导出）。
- 侧栏：气象状态、最近接收时间、立即更新、自动下载开关、分段平均功率、口径与模型说明；底部退出按钮。
- 超短期支持页面文本框、文件导入以及用户目录 `WindAtlas/scada.csv` 自动跟随（Linux/macOS 为 `$HOME/WindAtlas`，Windows 为 `%LOCALAPPDATA%\WindAtlas`，可用 `WIND_ATLAS_HOME` 覆盖）。
- CLI：`--once` 立即下载并保存快照；`--no-browser` 不打开浏览器；`--week <forecast.json> [--bench] [--at "YYYY-MM-DD HH:MM:SS"]`；`--ultra <scada.csv> [--bench] [--at ...]`；`--help`。

## 验证记录（本机 Linux x64 实测）

| 项目 | 结果 |
|---|---|
| Rust 单元测试 | `cargo test --offline --locked`：10 passed（模型数值、单位/错序/过期/缺测、CSV 连续性/越界/训练期重叠、快照新鲜度、回环鉴权、状态序列化与 scada 元数据指纹） |
| Python 测试 | `uv run pytest -q` 全量通过；新增超短期滑窗因果/缺口测试与 WindDesk 启动路径测试 |
| 数值一致性 | 用仓库原有 `wind_inference.curves` 与 `_tree` 对照最终 Linux x64 二进制：七日 7 天 × 24 h × 2 模型、超短期 24 点，最大绝对差 **0 MW** |
| 真采集 | `--once` 在独立 `WIND_ATLAS_HOME` 成功从 Open-Meteo GFS Global 取到 7 个目标日（含来源/非商用提示），耗时约 1.3–2.2 s（含网络） |
| 性能（Linux x64，500 次 `--bench`，含输入解析） | `--week` 均值约 **0.75 ms**；`--ultra` 均值约 **24–27 µs**；服务启动到打印地址约 51 ms；`/state` 中位 0.37 ms、`/ultra` POST 中位 0.27 ms；常驻 RSS 约 5.5 MB |
| Linux arm64 | 通过 `qemu-aarch64-static` 运行 `--week`/`--ultra`，输出与 x64 逐字节一致（qemu 下 500 次超短期约 158 µs，仅供兼容性检查） |
| 浏览器回归 | 系统 Chrome + Playwright：桌面 1440×980 与手机 390×844 无横向溢出，控制台错误 0、失败请求 0；三页签、算法切换、日期切换、悬浮读数、CSV 导入/导出列顺序、`scada.csv` 自动跟随、自动开关、旧快照离线提示、退出程序全部通过 |
| 安全/异常 | 错误 Host/Origin/Content-Type 被拒绝；`scada.csv` 过期/损坏/缺列提示正确；断网旧快照保留、手动同步后仍可响应；损坏缓存与暂停状态重启处理正确 |
| 交叉编译产物 | Linux x64/arm64 静态 musl；macOS x64/arm64 Mach-O 并用 `llvm-lipo` 合并通用 `.app`；Windows x64 PE32+，导入表仅 KERNEL32/ntdll/WS2_32 与标准 UCRT API 集 |
| 实机边界 | Linux x64 已实际运行；Linux arm64 仅 qemu 验证；Windows 与 macOS 仅交叉编译与格式/依赖检查，尚未在真机启动验证 |

### 2026-12-19 服务交互与等待时延优化

- 服务端 `/state` 改为按状态修订号 + 秒级时间缓存，并使用借用字段一次性序列化，避免每次轮询复制完整 `Value` 后再序列化两次；本地环回 1000 次请求中位由 0.178 ms 降至 0.082 ms。
- 主循环空闲超时由 300 ms 调整为 1000 ms（上下文切换 3.2 次/秒 → 0.8 次/秒，空闲 CPU 均约 0.00%）；`scada.csv` 以长度 + 修改时间指纹每秒检查，文件未变化时不再重复解析和推理。
- 页面轮询改为自适应：任务进行中 250 ms、超短期实测跟随 1 s、其余 5 s，隐藏页暂停，并在恢复可见或切换页签时立即刷新；`/sync` 触发后保持短时快速轮询。用本机挂起代理模拟采集结束并复测：采集完成后界面脱离“接收中”等待 3793 ms → 224 ms；`scada.csv` 写入到超短期界面更新两次实测 4940/15013 ms → 785/999 ms（服务端可见更新 4.9/10.0 s → 约 1 ms–1.03 s，两轮均值约 0.5 s）。
- 气象下载 curl 增加 `--compressed`；预测数值与 Python 参考实现最大绝对差仍为 **0 MW**（七日 7 天 × 24 h × 2 模型、超短期 24 点），浏览器回归、安全与异常测试全部通过。上述代理测试衡量的是轮询等待时延，不代表公网下载耗时提升。

## WindDesk 原版与启动入口

- 原 Windows `WindDesk-Atlas-win-x64.zip` 与 `WindDesk-Atlas-source.zip` 保留不动；其原版工作区、三任务历史回放、严格 GFS 18Z 导入、报表、备份与示例库继续由原版提供。
- 新 Rust 客户端为独立配套版：原版未迁移的功能包括原版 XGB-B/ET-1 实时日前计算、历史数据库/批次管理、Excel 报表、校准与备份、原版三任务验证回放界面；这些仍请使用 WindDesk 原版。Rust 版增加了自动滚动气象下载、近实时超短期 `scada.csv` 跟随、中期七日、跨平台打包。
- 仓库扩展已预留可选联动：`winddesk_extension.py` 的 `action=launch` 只从固定位置（`atlas/desktop/` 或 WindDesk 同目录 `WindAtlas/`）查找 `wind-atlas.exe` 与 `models.json`，不接受浏览器传入路径；`deploy/winddesk/atlas.js` 增加“启动 Wind Atlas 桌面端”按钮；`scripts/build_winddesk_extension.py` 新增 `--desktop-dir` 将桌面包并入 WindDesk。未带 `--desktop-dir` 重新打包时原版功能保持不变。

## 文件与命令

- 核心源码：`src/windpower/fleet/desktop/`（`Cargo.toml`、`Cargo.lock`、`src/main.rs`、`src/model.rs`、`index.html`）、`src/windpower/fleet/desktop_models.py`。
- 辅助脚本：`scripts/check_winddesk_desktop.py`（Python 对照）、`scripts/package_winddesk_desktop.py`（分平台与源码打包）。
- 常用命令（项目根目录）：

```bash
cd src/windpower/fleet/desktop && cargo test --offline --locked
uv run pytest -q
uv run python scripts/check_repository.py
uv run python scripts/check_winddesk_desktop.py \
  --binary <path>/wind-atlas --models <path>/models.json \
  --forecast <forecast.json> --ultra <scada.csv>
```

- 交付包位于 `周进展/2026-W51（12-14～12-20）/归档/本地交付/`：`WindAtlas-linux-x64.zip`、`WindAtlas-linux-arm64.zip`、`WindAtlas-windows-x64.zip`、`WindAtlas-macos-universal.zip`、`WindAtlas-source.zip`（均由 `.gitignore` 忽略，不入库）。每个包含 `SOURCE_COMMIT` 与 `SHA256SUMS`；内部试用包仅附模型与启动脚本，不含真实 SCADA/原始站点数据。
