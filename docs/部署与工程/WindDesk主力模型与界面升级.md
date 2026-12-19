# WindDesk 1.5 主力模型接入与界面升级

2026-12-19。最终范围以用户最新指令为准：**仅维护 Windows x64 WindDesk 1.5 原软件增强版**；以现有 WindDesk-1.5 源码、界面、批次、数据、模型与考核逻辑为基础，不交付独立 Wind Atlas 浏览器替代。Linux 仅用于开发、训练和验算，不产出 macOS/Linux 新包，不覆盖旧包，不动线上网站。

## 1. 三任务 Champion 与验证复现

| 任务 | 注册 Champion | 配置 | 冻结验证表现（原生 10 分钟研究代理） |
|---|---|---|---|
| 超短期 10–240 分钟 | `v7_us_01_ifs_spatial_3x3_rolling` | `configs/experiments/v7_us_01_ifs_spatial_3x3_rolling.json` | 75.219%、139/161 达标日、RMSE 4227.3 kW |
| 日前 D+1 | `v38_d1_01_season_upwind_timexer` | `configs/experiments/v38_d1_01_season_upwind_timexer.json` | 62.156%、97/162 达标日、RMSE 7369.7 kW |
| 中期 D+4（同时输出 D+1～D+7） | `v33_med_01_d4_oof_weights` | `configs/experiments/v33_med_01_d4_oof_weights.json` | 57.298%、143/162 达标日、RMSE 8279.8 kW |

- 原训练窗为 2023-12-11 至 2025-10-18（验证 2025-10-20 至 2026-04-19）；未读取测试集，未使用 `--unlock-test`，`manifest.test_unlocked=false`，`official_site_accuracy=null`。
- 本机没有发现可独立分发的三套已保存权重文件，因此按原配置、原训练窗与原算力路径重新训练并推理验证；具体数值对账见 `runs/winddesk15/champion_verify/verification-report.json`。
- 实际点对点复跑结果（逐点比较 `predictions.parquet` 的 `turbine/valid_at/lead/actual_kw/prediction_kw`，同一共同样本）：

验证结果（2026-12-19 本机 GPU 复跑）：V7、V38、V33 分别复跑 109.3s/389.9s/392.4s（原配置 expanding/static，全部仅 validation，`test_unlocked=false`），最大绝对差均为 **0 kW**，逐点一致。单日新数据推理探针（V7，目标 2025-10-20，仅改验证窗口为单日、训练窗不变）与冻结预测同目标日 34,560 点比较最大绝对差 **0.000597 kW（0.6 W）**，实测差 0，掩码无不一致；该微小差异来自不同预测批次的浮点 GEMM 舍入（同量级可解释），不是精度/口径变化，完整验证复跑为 0。

| 任务 | 共同验证点 | 输出覆盖日 | 最大绝对差 kW | 实测最大差 kW | 掩码不一致 | 结论 |
|---|---:|---:|---:|---:|---:|---|
| 超短期 V7 | 6,289,920 | 182 | 0.0 | 0.0 | 0 | 与冻结预测逐点一致 |
| 日前 V38 | 262,080 | 182 | 0.0 | 0.0 | 0 | 与冻结预测逐点一致 |
| 中期 V33 | 1,834,560 | 182 | 0.0 | 0.0 | 0 | 与冻结预测逐点一致 |


## 2. 新数据推理与输入门槛

- `src/windpower/fleet/champion_runtime.py` 注册三套 Champion、独立校准、推荐前向比较、模型选择/降级与验证点对点比较。
- `scripts/champion_infer.py --task <ultra_short|day_ahead|medium_term> --target <YYYY-MM-DD> --out <dir>` 会生成只改验证目标日（保留原训练窗与原冻结测试切点）的临时配置，调用原实验入口实际训练并推理目标日，输出 `comparison.json`。已实跑 V7 `--target 2025-10-20`，结果为上述 0.000597 kW 单日对照。
- **V7 原始输入与因果边界**：运行时输入可选 `target_day` 覆盖目标日，但必须晚于冻结验证基线日；特征构造仅对每个起报取 `lag≥1` 的历史功率/机舱风速与起报时刻已发布的气象/参考风，实测测试已验证把起报时刻之后的未来功率/机舱实测扰动为零后，该起报特征逐位不变。固定历史验证（2025-10-20 验证切片）与可输入的新日期预测在 UI/元数据中分别标注；实时新日期仍需外部原始 NWP→18 通道气象特征切片与逐机 SCADA 输入构建器，当前未接入全量实时采集，不能把固定验证切片当作实时预测。
- **可携带权重推理（V7 已端到端打通）**：`scripts/export_champion_artifacts.py` 从原训练窗训练并导出 `weights.npz`（NumPy allow_pickle=False）+ `stats.npz`（wind/physical 标准化器、容量）+ `metadata.json`（结构、lags、horizons、alpha、时间/单位 schema）+ 输入切片，并写入 SHA-256 `manifest.json`。运行时 `windpower.fleet.champion_portable` 只加载经可信来源/校验和确认的制品，拒绝任意反序列化；在**未连接数据库、无训练流程、无 PyTorch** 的进程中，仅靠 NumPy 从带时间戳的合法输入切片完成 V7 推理（约 0.3–0.5 s），输出 34,560 个验证目标点；与冻结 `predictions.parquet` 逐点最大差 **0.000732 kW**（约 0.7 W，NumPy/Torch 浮点舍入），无缺失点。输入配方：连续十分钟北京时间 `power/nacelle/gfs_reference/ifs_reference` 历史（含最大 144 步滞后）与起报时刻 `weather` 特征切片；无需实时现场 SCADA 或训练库，但新业务日期仍需对应来源切片与权限。
- **限制（如实记录）**：V38 日前与 V33 中期目前仅完成原配置验证复跑与逐点 0 kW 对齐，尚未导出可携带权重/变换与输入切片；未做 ONNX 转换。缺可携带制品时界面明确降级为后备并禁止宣称主力可用，不能把“完整复跑验证”当作在线可交付推理。Python sidecar 保持数值一致优先。
- 输入状态会检查对应快照与本地数据库覆盖：本机验证窗输入齐备；当前 2026-12 七源气象缓存只有近期 NWP，且逐机 SCADA 归档止于 2026-10-19（测试期锁定），因此当前/次日真实场站新数据推理会明确提示缺输入，不能把冻结验证快照当作实时输入。
- 缺输入/权重不可用时的降级：保留原 WindDesk 的轻量 GFS 梯度树/样条试算作为后备，界面明示“面板实际采用=轻量 GFS 后备试算（未调用主力）”“可携带权重未导出/覆盖日期”“降级原因/数据时间”；V7 可携带推理完成后才显示“可携带主力推理完成”。没有历史样本时不输出虚假概率。
- 交付演示模式与截图脱敏：`atlas.js` 检测 `/api/workspace` 的 `demo=true` 时仅对页面文本做展示遮罩（真实站名→示范风电场，机号→机组01…，坐标→已隐藏），不改内部数据库/台账/API 数据；真实内部台账保持原值。

## 3. 七源采集与状态

复用现有 `windpower sync-nwp`、`weather_delivery` 与 `nwp_sync`：P0 `ifs_oper_12z`/`aifs_single_12z`/`aifs_single_18z` 与 P1/P2 `gfs_18z`/`gefs_18z`/`ifs_ens_00z`/`aifs_ens_12z`，按起报、实际接收、D−1 08:45 截止与 `Last-Modified` 校验；`aigfs_12z` 仍为 `experimental/skipped`。本机 2026-12-19 `sync-nwp --health`：P0 21/21 槽位齐备、`p0_healthy=true`；最新账本 222 个槽位 `ok`。断网/缺源测试由仓库既有 `tests/test_nwp_sync.py` 等合成用例覆盖，输入缺源时 `champion_runtime.input_status` 返回可操作提示。

## 4. 模型管理与界面

- 顶部任务分段：超短期/日前/中期；工作模式分段：预测试算/验证回放，严格分离。
- 主算法紧凑分段芯片：主力、对照/基线、后备；界面显示简洁中文名称，不显示版本号。
- 主图：实测绿色粗线、预测蓝色实线、对照虚线/点线；同一时刻悬停读数给出所有曲线 MW 值；统一 MW/MWh。
- 侧栏：实际采用模型、降级/后备原因、数据时间、独立校准（样本不足不输出概率）、推荐前向依据与是否自动切换、输入/采集缺源提示及本机批次。
- 校准口径按每算法自身验证完整日历史达标频率（V7 139/161、V38 97/162、V33 143/162）；这是历史验证研究代理，不是本次预测正确概率。
- 前向推荐比较（仅使用此前至少 30 个完整日选择候选）：V7 131 个共同日相对固定主力 −0.114 pp，V38 132 日 0 pp，V33 132 日 −0.454 pp；结果均未超过固定主力，界面明确提示不自动切换。
- 面板状态口径：日前面板默认示例明确标为“轻量 GFS 后备试算（未调用主力）”，模型卡“面板实际采用/可携带权重/状态”三行与之一致；未导出可携带权重时显示“降级：当前展示轻量后备”，输入卡区分“验证目标日切片（固定历史验证，当前选中日期）”与“当前实时采集 D+1 七源账本（尚未接入实时特征切片）”；顶栏统一显示“验证目标日 / 目标结果日 / 数据时间”，随选中任务与日期同步；只有实际运行 V7 可携带推理后才显示“可携带主力推理完成”及 144 点预测曲线/电量/峰值/验证最大差。布局将批次卡移至左列下方，减少左列空白。页签芯片不再出现“导入温和 GFS”等错误文案。
- 演示脱敏：`atlas.js` 识别 `/api/workspace` 的 `demo=true` 仅遮罩 DOM 显示（站名→示范风电场、机号→机组01…、坐标→已隐藏），API/数据库/内部台账不改；交付截图中已复核不含真实场站名、机号与坐标。
- UI/侧栏实测：Linux Chrome/Playwright 1366×768（以及对应 Windows 125%/150% 缩放的 1093×614、911×512 等效视口），浅色/深色主题、三任务回放、日前面板试算、V7 可携带推理（34560 点/144 点曲线）、悬停读数、侧栏完整、导航切换，控制台错误 0、失败请求 0、横向溢出 0；截图在 `runs/winddesk15/screenshots/champion-*.png`（本机脱敏截图，仅本地交付）。Windows 真机与真实 100%/125%/150% 系统缩放尚未启动验证，需在 Windows 复核。

## 5. 桌面与交付形态

- **Windows 兼容版**（实际构建）：`WindDesk-Champion-compat-win-x64.zip`。它复用现有 WindDesk 1.5 的 Python/Web 启动器与 `server.py`、独立工作区，叠加新的 `atlas.js/atlas.css`、`winddesk_extension.py` 与安全模型目录 `champion_catalog.json`；不含新的独立浏览器跳转。它**不是 Tauri WebView 构建**。
- **Tauri 2 Windows x64 外壳实际交叉构建成功**：在隔离 `runs/winddesk15/cross/rustup` 安装 Rust 1.92.0（不改全局），使用本机 `llvm-windres`/`dlltool`（映射为 mingw 工具名）与 `webview2-com-sys` 的 `WebView2Loader.dll.lib` + `deploy/winddesk/tauri/scripts/link-windows-gnu.sh`，执行 `scripts/build_winddesk_tauri_windows.sh` / `cargo build --release --target x86_64-pc-windows-gnu` 成功，产出 **PE32+ Windows GUI x86-64** `winddesk-champion.exe`（5.2 MB），导入表含 `WebView2Loader.dll` 与标准 Windows DLL。Rust 外壳支持自动发现同目录 `WindDesk-Champion.exe`（兼容版内嵌 CPython sidecar）或用 `WINDDESK_SIDECAR_EXE` 指定；普通用户双击即可启动本地回环服务并由 WebView2 打开页面，退出时结束 sidecar；无需 Python/Node/开发环境。产物已打入 `WindDesk-Tauri-win-x64.zip`（含 sidecar 与 `WebView2Loader.dll`）。**尚未在 Windows 真机启动验收/未签名/未生成 NSIS 安装器**；运行依赖 Windows 10/11 与 WebView2 Runtime（wry 运行时要求，不等同于普通 CLI 链接）。
- **原版 sidecar 一键构建**：兼容版 ZIP 只有内嵌完整运行时的 `WindDesk-Champion.exe`；运行 `python scripts/build_winddesk_sidecar.py` 可一键解包出 `server.py`、`web/`、`atlas/`、`models/`、`portable/`、`python314.dll/Lib/DLLs` 与启动脚本，用于检查/移植（不会修改用户工作区）。
- 源码包：`WindDesk-Champion-source.zip`（不含真实 SCADA、权重、演示库、`.env`、凭据或坐标）。旧 `WindDesk-Atlas-*.zip`、旧 Mac/Linux `WindAtlas-*` 包保留不覆盖。
- 原有 WindDesk 旧功能（历史回放、批次、模型仓库、数据目录、备份、设置、原 GFS 18Z 轻量预测）继续保留；三套 Champion 需要完整训练/验证归档和 PyTorch sidecar，不满足时仅明示降级，不伪造完成状态。

## 6. 复核命令

```bash
# Rust 核心（性能优化与安全边界）
cd src/windpower/fleet/desktop && cargo fmt -- --check && cargo test --offline --locked

# Python 合同、UI/数据边界、Champion 验证/校准/降级
uv run pytest -q tests/test_champion_runtime.py tests/test_winddesk_extension.py
uv run pytest -q
uv run python scripts/check_repository.py

# 七源采集健康与计划
uv run windpower sync-nwp --health
uv run windpower sync-nwp --dry-run --sources gfs18

# Champion 验证逐点复跑比对（需要先跑 run-exp 生成 rerun 目录）
uv run python scripts/verify_champions.py --rerun-root runs/winddesk15/champion_verify

# 单日新数据推理（验证窗内；仅用训练窗训练）
uv run python scripts/champion_infer.py --task ultra_short --target 2025-10-20 \
  --out runs/champion_jobs/v7-20251020

# 本地打包（需已恢复的 WindDesk candidate 与 .NET 工具链）
uv run python scripts/package_winddesk_champion.py
```

## 7. 已知未完成/阻塞

1. V7 超短期已完成可携带权重/标准化变换/状态导出与无数据库/无训练/无 PyTorch 的 NumPy 端到端推理（34,560 点对冻结验证最大差 0.000732 kW）；V38 日前与 V33 中期仍仅完成验证复跑 0 kW 对齐，尚未导出可携带制品（受本轮工时限制仍未完成，UI 明确显示降级）；三套均未做 ONNX 转换。
2. 当前未授权新日期的实时逐机 SCADA 与多源历史对齐缓存缺失，实时路径只能给出可操作缺源提示并降级到原软件模型。
3. Windows 兼容版 EXE 已用 .NET 编译器交叉构建并校验嵌入清单/资源，但未在 Windows 真机启动；Tauri 2 `cargo check --target x86_64-pc-windows-gnu` 已实际尝试（日志 `runs/winddesk15/tauri_check_online.log`），需 Windows WebView2 与系统链接库才能最终生成窗口程序。
4. macOS/Linux 新版本与旧 WindAtlas 新包按最新范围不产出；旧包保持原样。

## 8. 双 UI 风格版本（2026-12-19 追加）

按用户最新指令提供两个独立启动入口、共用同一 Tauri 2 内核/sidecar/后端/模型/数据口径/权限/分析与批次的 Windows x64 包，保留旧包不覆盖：

- **原版风格 `WindDesk-Tauri-OriginalStyle-win-x64.zip`**：从 `runs/winddesk15/original/web` 原版浅色蓝白界面、原始左侧导航、综合驾驶舱、机组概览、功率预测与原有暗色主题出发，仅新增 `deploy/winddesk/ui-original/champion-inline.js/.css` 在原综合驾驶舱/功率预测页内原位嵌入紧凑的“主力模型与可信度”面板（算法选择、独立校准、推荐前向、验证输入与实时采集区分、可携带 V7 推理入口）。不再使用上一版独立“风迹算法”大面板作为主界面，原版导航与 12 个原功能入口完整保留。
- **网页风格 `WindDesk-Tauri-WebStyle-win-x64.zip`**：入口 `/atlas.html` 直接复用 `deploy/fleet-dashboard/screen.css` 与 `instruments.js` 的黑色航电三栏布局、顶栏、功率折线、细弧仪表、白色方块条、单色风速/误差热力矩阵与交互，直接调用本机 WindDesk `/api/atlas` 与 `/api/workspace`，并保留顶部“原版界面 ↗”返回完整原版工作台。`deploy/winddesk/ui-atlas/` 仅放布局适配与 API 绑定，不复制算法或数据。
- 两个外壳统一读取 `WINDDESK_UI=atlas` 或同目录 `ui_mode_atlas` 标记切换入口；`WINDDESK_PROFILE=workspace` 时 sidecar 启动不传 `--demo` 以使用本机工作区，默认仍为独立历史示例库并仅对 DOM 显示做站名/机号/坐标脱敏（API/数据库/内部台账不改）。每个 ZIP 分别提供“历史示例”默认启动脚本与“（本机工作区）”可选启动脚本；两包共用同一内核，建议同一时间只启动一个入口以避免历史库写入竞争。
- 复核（Linux Chrome/Playwright，最新构建 candidate）：1366×768、1093×614、911×512 三尺寸下控制台错误 0、失败请求 0、横向溢出 0；两版演示页面均不含真实站名/机号/坐标；原版导航（综合驾驶舱/功率预测/…/系统设置 12 项）与明暗主题切换通过；网页风格 V7 可携带推理实跑 34,560 点、最大差 0.0007 kW，显示“可携带主力推理完成”且明确区分固定验证切片与当前实时采集未接入。截图：`runs/winddesk15/screenshots/compare-original-*.png`、`compare-web-*.png`、`compare-original-forecast-1366x768.png`、`compare-original-dark-1366x768.png`、`compare-web-ultra-portable-1366x768.png`。
- 当前交付包（本轮构建时）：`WindDesk-Tauri-OriginalStyle-win-x64.zip` SHA-256 `32e4cc128e9821d1c80a994c11ec00e1774844399b99678e199ffb967fb9c9c8`；`WindDesk-Tauri-WebStyle-win-x64.zip` SHA-256 `1cd8b026f169156f18206521d837c13a588a0d72ed9fc1d8763867a1cc9eabe4`；位于 `周进展/2026-W51（12-14～12-20）/归档/本地交付/`。仍为 Linux 交叉构建的 PE GUI，未在 Windows 真机启动验收、未签名；运行时依赖 WebView2 Runtime。
