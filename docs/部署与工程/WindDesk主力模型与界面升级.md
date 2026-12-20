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
- **2026-12-20 更新（详见第 9 节）**：V38 日前与 V33 中期均已实际完成 train-only 融合权重/模型参数/标准化/融合状态导出与 NumPy 无库推理；V38 目标验证日 2026-04-19 共 1,440 点最大差 0.0061 kW，V33 同目标日 D+1～D+7 共 10,080 点最大差 0.0317 kW（各提前日均 <0.032 kW），site wind 局部修正复算差 0.0；仍为单目标日固定验证切片，未做 ONNX 转换。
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

1. V7/V38/V33 均已导出可携带权重/标准化/融合状态并完成 NumPy 无数据库/无训练/无 PyTorch 独立推理（详见第 9 节）；V38/V33 当前固定验证目标日为 2026-04-19，V33 覆盖全部 7 个提前日，新目标日仍需运行导出脚本构建对应因果输入切片；三套均未做 ONNX 转换。
2. 当前未授权新日期的实时逐机 SCADA 与多源历史对齐缓存缺失，实时路径只能给出可操作缺源提示并降级到原软件模型。
3. Windows 兼容版 EXE 已用 .NET 编译器交叉构建并校验嵌入清单/资源，但未在 Windows 真机启动；Tauri 2 `cargo check --target x86_64-pc-windows-gnu` 已实际尝试（日志 `runs/winddesk15/tauri_check_online.log`），需 Windows WebView2 与系统链接库才能最终生成窗口程序。
4. macOS/Linux 新版本与旧 WindAtlas 新包按最新范围不产出；旧包保持原样。

## 8. 双 UI 风格版本（2026-12-19 追加）

按用户最新指令提供两个独立启动入口、共用同一 Tauri 2 内核/sidecar/后端/模型/数据口径/权限/分析与批次的 Windows x64 包，保留旧包不覆盖：

- **原版风格 `WindDesk-Tauri-OriginalStyle-win-x64.zip`**：从 `runs/winddesk15/original/web` 原版浅色蓝白界面、原始左侧导航、综合驾驶舱、机组概览、功率预测与原有暗色主题出发，仅新增 `deploy/winddesk/ui-original/champion-inline.js/.css` 在原综合驾驶舱/功率预测页内原位嵌入紧凑的“主力模型与可信度”面板（算法选择、独立校准、推荐前向、验证输入与实时采集区分、可携带 V7 推理入口）。不再使用上一版独立“风迹算法”大面板作为主界面，原版导航与 12 个原功能入口完整保留。
- **网页风格 `WindDesk-Tauri-WebStyle-win-x64.zip`**：入口 `/atlas.html` 直接复用 `deploy/fleet-dashboard/screen.css` 与 `instruments.js` 的黑色航电三栏布局、顶栏、功率折线、细弧仪表、白色方块条、单色风速/误差热力矩阵与交互，直接调用本机 WindDesk `/api/atlas` 与 `/api/workspace`，并保留顶部“原版界面 ↗”返回完整原版工作台。`deploy/winddesk/ui-atlas/` 仅放布局适配与 API 绑定，不复制算法或数据。
- 两个外壳统一读取 `WINDDESK_UI=atlas` 或同目录 `ui_mode_atlas` 标记切换入口；`WINDDESK_PROFILE=workspace` 时 sidecar 启动不传 `--demo` 以使用本机工作区，默认仍为独立历史示例库并仅对 DOM 显示做站名/机号/坐标脱敏（API/数据库/内部台账不改）。每个 ZIP 分别提供“历史示例”默认启动脚本与“（本机工作区）”可选启动脚本；两包共用同一内核，建议同一时间只启动一个入口以避免历史库写入竞争。
- 复核（Linux Chrome/Playwright，最新构建 candidate）：1366×768、1093×614、911×512 三尺寸下控制台错误 0、失败请求 0、横向溢出 0；两版演示页面均不含真实站名/机号/坐标；原版导航（综合驾驶舱/功率预测/…/系统设置 12 项）与明暗主题切换通过；网页风格 V7 可携带推理实跑 34,560 点、最大差 0.0007 kW，显示“可携带主力推理完成”且明确区分固定验证切片与当前实时采集未接入。截图：`runs/winddesk15/screenshots/compare-original-*.png`、`compare-web-*.png`、`compare-original-forecast-1366x768.png`、`compare-original-dark-1366x768.png`、`compare-web-ultra-portable-1366x768.png`。
- 两个 ZIP 位于 `周进展/2026-W51（12-14～12-20）/归档/本地交付/`；最终构建哈希以 `runs/winddesk15/champion_package/package-report.json` 及最终交付报告为准（后续加入 V38/V33/V7 模拟实时输入后已重新构建）。仍为 Linux 交叉构建的 PE GUI，未在 Windows 真机启动验收、未签名；运行时依赖 WebView2 Runtime。


## 9. V38/V33 可携带融合推理与 V7 模拟实时起报（2026-12-20）

### 9.1 V38 日前（目标验证日 2026-04-19）

- 命令：`WINDPOWER_TORCH_PYTHON=$PWD/.venv-torch/bin/python OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/export_champion_artifacts.py --task day_ahead --target 2026-04-19 --output runs/champion_portable/day_ahead`。
- 导出内容（`format=numpy_fleet_npz_v1`，`test_unlocked=false`，`manifest` SHA-256 校验）：train-only OOF 融合权重（corrected `[0.4869,0.5131]`、reference `[0.9056,0.0944]`）、LightGBM 逐机树完整展开（corrected 40 维特征/10 机、reference 29 维/10 机）、每分支 5 seed DayTransformer PyTorch state_dict 转为 `allow_pickle=False` NumPy 权重、Transformer 训练窗 weather/history 标准化 center/scale、训练容量、局部风场 `site_wind` deviation-only LightGBM 权重与 36 小时特征切片、equal 0.5 局部融合状态、目标日输入切片。
- 无库推理：`champion_portable.predict_artifact` 仅用 NumPy 树遍历、LayerNorm/MHA/Exogenous Cross-Attention 与融合状态；未连接 DB、未调用训练、未加载 PyTorch。与冻结 `runs/v38_d1_01_season_upwind_timexer/predictions.parquet` 目标日比较：**1,440 点，最大绝对差 0.006089 kW**（6.1 W；浮点舍入，非口径变化），无缺失点；site wind 单独 NumPy 复算与输入切片内嵌局部通道差 **0.0**。

### 9.2 V33 中期（目标验证日 2026-04-19，D+1～D+7）

- 命令：`uv run python scripts/export_champion_artifacts.py --task medium_term --target 2026-04-19 --output runs/champion_portable/medium_term`（同样需要 `WINDPOWER_TORCH_PYTHON` 与单线程 BLAS）。
- 导出内容：7 个提前日各自的 train-only OOF 融合权重、LightGBM 逐机树、5 seed Transformer 权重与标准化、lead4 额外 reference 分支与局部 site-wind 修正/equal 融合状态；全部打包为 `numpy_fleet_npz_v1` 可信清单。
- 独立推理对冻结 `runs/v33_med_01_d4_oof_weights/predictions.parquet` 目标日 10,080 点（7×144×10）：总体最大绝对差 **0.031667 kW**；各提前日最大差：D+1 0.016837、D+2 0.007530、D+3 0.015217、D+4 0.008126、D+5 0.023615、D+6 0.031667、D+7 0.014935 kW；lead4 site wind 差 **0.0**。

### 9.3 V7 模拟实时起报（历史逐机 SCADA+NWP，无未来值）

- 新增 `scripts/build_v7_live_input.py`：仅允许验证窗内目标日；从历史逐机 SCADA 与 seven-source/rolling NWP 归档按真实起报时刻构建输入，起报时刻之后的 `power`/`nacelle`/`gfs_reference`/`ifs_reference` 写入 NaN，气象特征保持 publication-causal（`public_at <= issue`）。示例：2025-10-21 12:00 生成 `runs/champion_portable/ultra_short/input_live_issue.npz`。
- V7 无库推理该单次起报输出 **240 点**（24 步 × 10 机），与冻结 V7 验证集同 issued_at 12:00 行比较最大差 **0.000366 kW**；起报后数组全为 NaN。该切片已纳入 V7 可信 manifest 和兼容/原版目录，封装进 WinDesk Windows sidecar；UI 在超短期预测试算的日期选择中提供“2025-10-21（模拟实时起报 12:00）”，明确标注“历史逐机 SCADA+NWP 因果输入、未来 24 步、无未来实测、未接入现场实时 SCADA”，不等同生产实时预测。
- WinDesk 打包 fallback（强制不导入 `windpower`、仅用兼容/原版 `atlas/champion_portable.py` 与 `champion_catalog.json`）已实跑 V7 固定验证（34,560 点，0.000732 kW）、V7 模拟实时起报（240 点，0.000366 kW）、V38（1,440 点，0.006089 kW）、V33（10,080 点，0.031667 kW）均完成并回传正确 series/mode；Tauri 外壳与两者共用该后端。

### 9.4 测试与 UI 复核

- `uv run pytest -q`：477 passed、36 skipped；`uv run python scripts/check_repository.py`：exit 0；`src/windpower/fleet/desktop`：`cargo fmt -- --check` 与 `cargo test --offline --locked` 10 passed。
- Playwright 复核（打包 candidate + 模拟 packaged fallback）：WebStyle 的 V38/V33 预测试算均显示“可携带主力推理完成”，超短期 2025-10-21 模拟实时起报显示“未来 24 步、无未来实测”；OriginalStyle 原位面板完成 V7 模拟起报、V38 与 V33 运行并显示最大差；1366×768、1093×614、911×512 控制台错误 0、失败请求 0、横向溢出 0、脱敏文本无真实站名/机号/坐标。新增截图：`runs/winddesk15/screenshots/compare-web-dayahead-portable-1366x768.png`、`compare-web-medium-portable-1366x768.png`、`compare-web-ultra-live-1366x768.png`、`compare-original-ultra-live-1366x768.png`、`compare-original-dayahead-portable-1366x768.png`。
- 边界：仍为 Linux 交叉构建/验证，未在 Windows 真机启动验收；未接入现场实时 SCADA 生产新日期；V38/V33 当前只导出目标验证日 2026-04-19 的固定切片（V33 含 7 个提前日），换目标日需重跑导出脚本；未生成 ONNX。

## 10. 性能与代码整理（2026-12-20 追加）

- 以 `3f0acd9` 为优化前基线，按同机、同数据、同视口（1366×768）和同一打包 candidate fallback 做 3 次复测取中位数：V7/V38/V33 首次推理分别约 400/497/1869 ms → 96/159/526 ms，重复推理命中内容寻址缓存约 8–14 ms，4 路混合并发 3.05 s → 27 ms，8 路回放并发 214 ms → 23 ms；两版 Tauri ZIP 各约减少 8 MB（约 -6%）。原版风格首屏 JS 堆 203 MB → 84 MB、冷启动约 454 ms → 271 ms；风迹风格图表悬停 120 次事件 20.7 ms → 10.2 ms、任务切换 57 ms → 50 ms。
- 逐点核对保持相同 validation 样本与 `test_unlocked=false`：优化前后最大差 V7 固定 0.001221 kW、V7 模拟实时 0.000475 kW、V38 0.000046 kW、V33 0.000154 kW，均在既有测试阈值内；报告与复现命令见 `docs/部署与工程/WindDesk性能与代码整理基准.md`。
- 新增新命名包（保留旧包不覆盖）：`WindDesk-Tauri-OriginalStyle-win-x64-Perf.zip`、`WindDesk-Tauri-WebStyle-win-x64-Perf.zip`、`WindDesk-Champion-compat-win-x64-Perf.zip`、`WindDesk-Champion-source-Perf.zip`；实际 SHA-256 与 `SOURCE_COMMIT` 以最终构建的 `runs/winddesk15/champion_package/package-report.json` 为准。
- 仍为 Linux 交叉构建与 Linux Chromium 等效验证，未在 Windows 真机启动/计时；V38/V33 固定验证日、未接入生产实时 SCADA、未生成 ONNX 的边界不变。已知取舍：常驻 RSS 约 +11 MB（有界 LRU 缓存），风迹首屏 JS 堆约 +0.6 MB（热力/竞态状态）。

## 11. WebStyle 全功能统一黑航电（2026-12-20 追加）

- 用户明确要求 Windows 风迹 WebStyle 版全流程统一为 `deploy/fleet-dashboard` 黑色航电视觉，同时完整对齐原版增强版功能，不得依赖跳回蓝白原版或仅提供占位/链接。原第 8 节中“顶部原版界面链接返回完整原版工作台”的旧实现已被本节取代。
- 当前实现：`deploy/winddesk/ui-atlas/atlas.html` 改为完整 WindDesk 1.5 页面骨架，原位承载综合驾驶舱、功率预测、批次对比、自动运行、广西考核、双目标验证、整月验证、模型评估、风机/数据/模型管理、系统设置与冠军模型面板；脚本复用原版 `engine.js/ui.js/batch.js/records.js/workbench.js/windows.js/demo.js/live.js/app.js/import.js/safety.js/champion-inline.js` 及按需 `validate15.js/month.js/lab.js`，不复制算法或数据。`atlas-full.css` 在 `body.atlas-full` 下把表单、表格、弹窗、图表与图表文字统一为黑底、`#38bdf8` 蓝、等宽数字与 uppercase micro 标题；`atlas-app.js` 仅提供顶栏时钟/徽章/帮助/全屏/刷新、显示脱敏、逐机脱敏别名搜索兼容与数据试算异步切换修正。已移除“原版独立入口”跳转链接。
- 功能盘点与逐项映射见 `docs/部署与工程/WindDesk界面功能一致性.md`。新增 `scripts/verify_winddesk_webstyle.py`，在隔离临时工作区实际启动 candidate sidecar 并用 Linux Chromium/Playwright 对 1366×768、1093×614、911×512 三视口遍历 12 个导航入口，检查导航/控件不截断、无横向溢出、无浅色背景残留、无控制台/失败请求/HTTP≥400、正文脱敏；并实点帮助弹窗、机组跳转、一键预测、自选时间新建批次、历史回放/逐点/CSV/对照/新样本试算、批次对比与 Excel、自动运行启动/暂停、广西考核修正计算、双目标/整月/模型评估筛选与导出、逐机别名/容量搜索、SCADA+GFS 导入/质检/特征/试算/保存、模型包导出/改版导入/评分/应用、冠军 V7 固定与模拟实时/V38/V33 推理、设置保存/备份/还原/退出。
- 本次回归实跑（临时隔离 demo candidate，Linux 等效）：`passed=true`；下载 11 个文件均非空；V7 固定 34,560 点最大差 0.0007 kW、V7 模拟实时 240 点 0.0004 kW、V38 1,440 点 0.0061 kW、V33 10,080 点 0.0317 kW；三视口 12 页全部通过，控制台错误 0、失败请求 0、HTTP≥400 0；脱敏截图位于 `runs/winddesk15/screenshots/webstyle-full-*.png`（如 `webstyle-full-dashboard-1366x768.png`、`forecast-1366x768.png`、`data-1366x768.png`、`settings-1366x768.png`），完整记录在 `runs/winddesk15/bench/webstyle_full_verify.json`。
- 仍为 Linux 交叉构建与 Linux Chromium 等效验证，**未在 Windows 真机/WebView2 启动验收、未签名**；V38/V33 仍仅覆盖固定验证目标日 2026-04-19，V7 模拟实时仅验证窗历史切片，未接入生产实时 SCADA、未生成 ONNX；仅 validation、`test_unlocked=false`、`official_site_accuracy=null`。Windows WebStyle 重新打包文件名/哈希/`SOURCE_COMMIT` 以 `runs/winddesk15/champion_package/package-report.json` 与最终提交为准。


## 12. 主审 54baed3 修复清单合并（2026-12-20 追加）

- **P1 延迟/错序回放与数据加载**：当前风迹全功能版不再包含旧独立 `atlas-app.js` 回放实现，统一复用并加强共享脚本：`records.js` 增加请求序号、注册表刷新序号与过期错误丢弃；`ui.js` 的 `mode()` 增加序号防止慢资源覆盖后选任务；`app.js` 按需脚本失败仅在当前页面提示。`scripts/verify_winddesk_webstyle.py` 新增真实浏览器 JS 竞态回归：90 ms 旧批次 vs 5 ms 新选择、旧请求失败不覆盖新结果、慢 80 ms 日前模式 vs 快 15 ms 超短期模式，全部通过。
- **P1 冠军面板跨任务/日期/模型隔离**：`deploy/winddesk/ui-original/champion-inline.js` 以提交时 `task + model + target_day + fixed/live` 上下文保存 job_id、轮询、结果与错误；轮询校验返回 job_id，仅更新提交上下文，当前面板只显示匹配上下文的任务/结果/错误。真实浏览器回归覆盖 V7 提交后切日前、V7 模拟实时提交后切固定验证日、V38 提交后切基线模型，切走期间不串结果、切回原上下文可恢复；共享原版风格页同代码复核通过。
- **P2 脱敏与时钟**：显示遮罩改为脏节点处理（仅新增子树、变更文本节点、相关属性；预编译机号模式），移除 `atlas-app.js` 重复整页扫描；时钟只更新两个文本节点。2.3 s 时钟 tick 回归记录 `walks=0`（约 960 元素页面），动态插入真实站名/机号仍被正确遮罩。
- **P2 回放 JSON 缓存复测**：f8801a5 已实现按文件 stat 缓存（LRU 4）取代每次解析；本次补充文件更新失效与超过 4 文件淘汰测试并通过。实测 `ultra.json` 冷解析 `21.64 ms`，热身 2 次后 30 次 `dispatch` 中位 `0.0137 ms`（均值 `0.0143 ms`、最大 `0.0233 ms`），对比主审 54baed3 的 `21.55 ms`。
- **Rust sidecar 有界启动与清理**：新增 `deploy/winddesk/tauri/src/sidecar.rs`，首行读取 `recv_timeout` 默认 15 s（`WINDDESK_STARTUP_TIMEOUT_MS`，0.5–120 s 限幅）；超时、空行/无回环地址、URL 解析失败及窗口创建失败均调用 `stop_child` 终止并回收子进程。`rustc --test sidecar.rs` 2 项通过（120 ms 超时 <2 s 且子进程已回收）；`scripts/build_winddesk_tauri_windows.sh` 交叉构建成功产出 PE32+ x86-64 GUI。
- 交付包：新命名 `WindDesk-Tauri-WebStyle-win-x64-FullFix.zip`；旧 `WindDesk-Tauri-WebStyle-win-x64-Perf.zip`、`WindDesk-Tauri-WebStyle-win-x64-Full.zip` 及原版包均保留不覆盖。SHA-256、文件大小与 `SOURCE_COMMIT` 以最终 `runs/winddesk15/champion_package/package-report.json` 与汇报为准。
- 仍为 Linux Chromium/Playwright 等效与 Windows 交叉构建验证，未在 Windows 真机/WebView2 启动验收；数据边界（仅 validation、固定验证切片、无生产实时 SCADA、无 ONNX）不变。


## 13. 3f0acd9 复核补充：便携推理提前量、口径文案与去重（2026-12-20 追加）

- **全部已输出提前量可选并复用结果**：`winddesk_extension.py` 新增 `_series_by_lead_from_csv`，便携推理 CSV 一次解析后同时生成默认曲线与 `series_by_lead` 全部已输出提前量。固定验证下 V7 超短期提供 10–240 分钟 24 档（默认 60 分钟）、V33 中期提供 D+1～D+7（默认 D+4）、V38 日前仅 lead 0；切换提前量只在前端复用已返回的计算结果重绘曲线，不重新提交/运行推理。V7 模拟单次起报保持 24 步完整曲线，不按提前量拆分。共享 `champion-inline.js` 在 OriginalStyle 与 WebStyle 两版均新增曲线、提前量下拉、峰值/电量/点数展示；`champion_runtime.run_portable_inference` 同步输出相同 `series_by_lead` 契约。
- **“导出时验证最大差”统一口径**：`max_abs_diff_kw` 来自导出制品 `validation_reference`（`comparison_source=export_validation_reference`）。两版 `champion-inline.js` 结果标签统一显示“导出时验证最大差 X kW”并附注“不是本次推理的独立实测”；修复 `fmt` 对 `null/undefined/空串` 的处理，缺失值统一显示“—”，不会以 0 显示。回归用请求拦截移除 `max_abs_diff_kw`，两版均验证标签为“导出时验证最大差 —”且未出现 0 kW。
- **`_linear` 去重**：3f0acd9 中 `champion_portable.py:141,356` 重复定义覆盖问题已在 f8801a5 合并为单一定义；本轮新增静态回归断言源码仅含一个 `def _linear(`；三种算法独立数值验证与既有测试保持通过。
- **新增测试/回归数据**：`pytest` 覆盖全部 lead 过滤、V33 D1/D4/D7 差异、模拟单次起报 24 步、缺失参考值为 None、打包分支返回 `comparison_reference_label` 与 `series_by_lead`；浏览器端到端回归新增 `V7 fixed 24 options default 60→70`、`V33 7 options default 4→1`、`V7 live 24 steps`、`missing_diff`、`original_style` 双 UI 检查，切换提前量时 `champion_infer` 请求计数不增加。
- **交付**：新包 `WindDesk-Tauri-WebStyle-win-x64-FullLeadFix.zip`；旧 `-Perf.zip`、`-Full.zip`、`-FullFix.zip` 均保留不覆盖。Windows 真机/WebView2 未验证、仅 validation、固定验证切片、无生产实时 SCADA、无 ONNX 的边界不变。


## 14. 原版外置候选模型恢复、6+4 兼容与旧库隔离（2026-12-20 追加）

- **来源与提取范围**：从用户原版附件 `6b853491-98cc-4fce-a052-e780e8227c03-59893526-618f-422c-a638-0ca892fbf7c6-zip.zip` 仅提取 `WindDesk-1.5/候选模型/` 的 4 个原始文件到本地忽略目录 `runs/winddesk15/original/候选模型/`（不入 git）；未提取原版 zip 中其他 CSV、示例或 exe。
  | 文件 | 大小 bytes | SHA-256 |
  |---|---:|---|
  | `day-R3.wdmodel` | 1,099,952 | `f942cd740c8ff6c121301f773a7aa63d8d850e157cbe57fdae917ee6eedf5bbb` |
  | `ET-Local-R2.wdmodel` | 1,069,198 | `b9c89d8ea4658690c9c908a0ac7cfa3ebc2a8871060a3b2cc507ca13f1d5780f` |
  | `ultra-R3.wdmodel` | 12,126,602 | `afe71dcdd575052ace9c237219963f2fef3c0545e0ed01d56694790ff7f74a81` |
  | `XGB-Residual-R2.wdmodel` | 12,284,496 | `cace4340da6627bff594f32a625aa1bab77e1a4e171c9350c42e591e2d308e5c` |
- **打包恢复**：`scripts/package_winddesk_champion.py` 新增 `load_candidate_models()` 与 `--candidate-models-dir`（默认 `runs/winddesk15/original/候选模型`），严格校验目录仅含上述 4 个 `winddesk-model-1` 文件并核对 `sha256`；两版 Tauri Windows 包根目录均原样写入 `候选模型/<4 文件>`（及 `SHA256SUMS`），不嵌入 sidecar、不入 git，不自动登记、不改默认值。后续 `--only all` 的兼容版也带同目录；源码包保持纯代码。新包命名 `WindDesk-Tauri-OriginalStyle-win-x64-Models.zip`、`WindDesk-Tauri-WebStyle-win-x64-Models.zip`，旧包全部保留不覆盖。
- **6+4 兼容实测**：
  - 原版 `predictor.Model` 结构校验：内置 6 个（`XGB-B`、`GX-ultra-R4`、`GX-ultra-R5`、`ET-1`、`GX-day-R4`、`GX-day-R5`）+ 外置 4 个（`GX-day-R3`、`ET-Local-R2`、`GX-ultra-R3`、`XGB-Residual-R2`）全部通过，manifest 与 `sha256` 一致。
  - 浏览器模型管理回归（隔离临时工作区）：初始系统 6 个内置模型、默认超短期 `XGB-B` / 日前 `ET-1`；通过“模型管理”页登记 4 个候选 `.wdmodel` 后注册表 10 条；逐个导出 4 个候选包与原始文件内容一致；分别切换日前 `GX-day-R3`、超短期 `GX-ultra-R3` 为默认再恢复 `ET-1` / `XGB-B`，初始与最终默认值一致；OriginalStyle 页面共享注册表同样显示 10 条。系统 6 个模型文件与原始发布包字节一致，未改变任何内置版本或默认值。
- **旧库隔离**：`deploy/winddesk/server.py` 沿用独立目录 `%LOCALAPPDATA%\WindDesk-Atlas\workspace.sqlite3` 与 `%LOCALAPPDATA%\WindDesk-Atlas-History\workspace.sqlite3`；旧版为 `%LOCALAPPDATA%\WindDesk\workspace.sqlite3` 与 `%LOCALAPPDATA%\WindDesk-History-1.5\workspace.sqlite3`。回归在临时 `LOCALAPPDATA` 预置旧库哨兵文件，完整运行服务/UI/模型登记切换后旧库哈希与目录内容均未变化，新库只写入 `WindDesk-Atlas-History`。
- **手动迁移说明**（写入两版包内 `使用说明.txt`）：先完全退出新旧两版程序和 sidecar 并备份旧库；再把旧 `WindDesk\workspace.sqlite3` 复制到 `WindDesk-Atlas\workspace.sqlite3`（历史示例从 `WindDesk-History-1.5` 复制到 `WindDesk-Atlas-History`）；启动增强版确认模型与批次正常；切勿同时运行新旧两版写同一迁移副本，可删除新目录恢复初始状态，旧库不动。
- 边界不变：Linux 交叉构建与 Chromium 等效验证，未在 Windows 真机/WebView2 启动验收；仅 validation、固定验证切片、无生产实时 SCADA、无 ONNX。


## 15. 保留 12 模块并恢复原风迹航电三栏预测主视图（2026-12-20 追加）

- **布局与入口**：保留 `/atlas.html` 的 12 个完整功能模块与全部既有修复；新增独立可达的黑色航电三栏预测主视图 `/atlas-cockpit.html`（`deploy/winddesk/ui-atlas/atlas-cockpit.html` + `atlas-cockpit-app.js`，复用 `atlas-screen.css` 与 `atlas-instruments.js`）。`/atlas.html` 顶栏新增“航电三栏主视图”入口 `#waCockpit`，三栏页顶部“完整功能 12 模块 ↗”返回 `/atlas.html`，两页均为黑底航电视图，不跳转 `/index.html` 蓝白界面。原三栏布局完整恢复：任务切换（日前/超短期/中期七日）、验证回放日期与提前量控制、风速时钟/场站摘要、左侧验证日均/当前试算摘要、中间功率曲线/弧仪表/图例/图下统计、右侧模型可信度/可携带推理/本机批次、底部逐小时风速或绝对误差热力图与页脚口径说明。
- **推理曲线与提前量**：`atlas-cockpit-app.js` 消费后端 `series`、`series_by_lead`、`leads`、`default_lead`、`live_steps`；固定验证下 V7 超短期 24 档默认 60 分钟、V33 中期 D+1～D+7 默认 D+4、V38 日前仅单一曲线，切换下拉只重用已返回结果并重绘，不重新提交 `champion_infer`；V7 模拟实时起报保留单次 24 步完整曲线；界面统一显示“导出时验证最大差”并注明为导出参考值而非独立实测。提交按 `task+model+target_day+fixed/live` 上下文隔离，校验轮询返回的 `job_id`，切换任务/模型/日期时延迟返回结果不会污染其他面板，切回原上下文可恢复。
- **回归实测**（`scripts/verify_winddesk_webstyle.py` 的 `cockpit_suite` / `cockpit_view`，隔离临时工作区、Linux Chromium/Playwright 等效）：
  - 入口：`/atlas.html` 点击 `#waCockpit` 到 `/atlas-cockpit.html`；1366×768 下左/中/右三栏并排且无横向溢出；黑底 `rgb(0,0,0)`、正文脱敏无真实站名/机号/坐标；1093×614 与 911×512 无横向溢出、控制台错误 0、失败请求 0、HTTP≥400 0。
  - 验证回放与热力图：默认日前验证回放渲染曲线与 168 个逐小时误差热力色块，悬停色块更新读数；超短期回放 60→70 分钟、中期回放 D+4→D+2 重新加载曲线，热力图保持。
  - 推理曲线：V7 固定 24 档默认 60→70 复用结果且曲线变化（导出时验证最大差 0.0007 kW）；V7 模拟实时 24 步（0.0004 kW，无拆分下拉）；V38 1,440 点（0.0061 kW）；V33 7 档默认 D+4→D+1 复用结果（0.0317 kW）且 `champion_infer` 请求计数不增加。
  - 任务隔离：V7 提交后立即切日前，延迟返回的超短期结果不显示在日前面板；切回超短期恢复已运行曲线与下拉。
- **交付与边界**：WebStyle 新包命名 `WindDesk-Tauri-WebStyle-win-x64-Cockpit.zip`（含外置 `候选模型/` 4 文件）；旧 `WindDesk-Tauri-WebStyle-win-x64-Models.zip` 与全部旧包保留不覆盖；`WindDesk-Tauri-OriginalStyle-win-x64-Models.zip` 保留。仍为 Linux 交叉构建与 Chromium 等效验证，未在 Windows 真机/WebView2 启动验收、未签名；仅 validation、`test_unlocked=false`、固定验证切片、无生产实时 SCADA、无 ONNX。


## 16. EnergyFix：可携带推理电量显式步长、中期日单位与重打两版（2026-12-20 追加）

- **P1 根因与修复**：旧 `champion-inline.js` 把非 `hourly_mean` 可携带功率统一按 0.25 h 积分，而 V7 实际每点 10 分钟，导致默认 60 分钟 144 点电量由 305.5 误报为 458.3 MWh、模拟实时 24 点由 56.3 误报为 84.4 MWh（高估 50%）。`winddesk_extension._curve_step_metadata` 与 `champion_runtime._curve_step_metadata` 为每条曲线显式输出 `step_minutes`/`step_hours`：V7 固定与模拟单次起报每点 10 分钟（1/6 h，与提前量无关）；日前/中期 `hourly_mean` 每点 1 h。两版共享 `champion-inline.js` 及恢复的 `atlas-cockpit-app.js` 统一通过 `step_hours`（缺省由 `step_minutes/60`）积分，缺失/未知/非正步长返回 null 并显示 “— MWh”，不回退 0.25 h；原生 WindDesk `ui.js` 的 15 分钟预测保持 `×0.25 h`。
- **中期/日前单位修正**：后端超短期曲线继续输出 `lead_minutes` + `lead_unit=minute`；日前/中期曲线改输出 `lead_days` + `lead_unit=day`，不再把中期提前日误写为 `lead_minutes`；两版界面下拉/单曲线标签统一按分钟或 `D+0`～`D+7` 显示。
- **实际包曲线验证**：`scripts/verify_winddesk_webstyle.py` 捕获真实 `champion_job` 结果并按后端步长计算期望电量，与两版及三栏界面显示值比对：V7 固定默认 60 分钟 144 点 **305.5 MWh**（切 70 分钟 305.6），模拟实时 24 步 **56.3 MWh**，V38 1,440 样本/24 小时点 **68.3 MWh**，V33 D+4 24 小时点 **67.5 MWh**（切 D+1 后 81.3 MWh）；同时断言 V7 `step_minutes=10, step_hours=1/6`、V38/V33 `step_minutes=60, step_hours=1`、V33 `lead_days=4, lead_unit=day` 且无 `lead_minutes`。
- **恒功率与缺步长回归**：新增 `constant_power_energy` 套件，在 WebStyle、OriginalStyle 与 `atlas-cockpit.html` 三视图分别用 10 MW×4 点注入：显式 10 分钟步长显示 **6.7 MWh**、显式 1 小时步长显示 **40.0 MWh**、缺失/未知步长显示 **— MWh**（不显示 0 或按 0.25 h 误算）；两版与三栏均无报错/脱敏通过。
- **重打两版**：`WindDesk-Tauri-OriginalStyle-win-x64-EnergyFix.zip`、`WindDesk-Tauri-WebStyle-win-x64-EnergyFix.zip`（均含外置 `候选模型/` 4 文件与相同 sidecar 电量修复；旧 `-Models.zip`、`-Cockpit.zip` 等全部保留不覆盖）；实际大小/SHA-256/`SOURCE_COMMIT` 以 `runs/winddesk15/champion_package/package-report.json` 与最终汇报为准。仍为 Linux 交叉构建与 Chromium 等效验证，未在 Windows 真机/WebView2 启动验收；仅 validation、固定验证切片、无生产实时 SCADA、无 ONNX。


## 17. 统一 WindDesk 客户端与体积优化（2026-12-20 追加）

- **统一交付架构**：在 `atlas.html` 中用同一个完整功能 DOM 同时承载经典蓝白与风迹黑色完整 12 模块（共享 `ui.js/app.js/records.js/live.js/champion-inline.js` 等全部功能脚本），由 `unified.css` 与 `winddesk-client.js` 原地切换 `body.ui-classic` / `body.atlas-full` 及 CSS 启停，移动同一个 `#nav`，保留页面 hash、任务、日期、输入、批次、已运行推理结果；切换期间不重新加载页面、不重跑任务。恢复的航电三栏保留为按需加载、切走仅隐藏的保活 iframe `#cockpitFrame`，保留其任务/日期/结果；风迹内部仍保留“完整功能 12 模块 ↔ 航电三栏主视图”切换。
- **三处顶栏与持久偏好**：经典顶栏 `#classicUiSwitch`、风迹顶栏 `#waUiSwitch`、航电三栏顶栏 `#cockpitUiSwitch` 均有紧凑“风迹航电 / WindDesk 经典”切换；三栏→古典/风迹通过 `postMessage` 与父页通信。`server.py` 新增 `/api/ui-preference`（GET/POST）读写 `DB.parent/ui_preference.json`，演示库（`WindDesk-Atlas-History`）与本机工作区（`WindDesk-Atlas`）目录隔离；首次默认 `atlas/console`，随机端口重启后记住上次 `ui` 与 `atlas_view`（`localStorage` 仅在 `file:` 离线预览回退）。
- **Tauri 统一程序**：`deploy/winddesk/tauri/src/main.rs` 统一打开 `/atlas.html`、窗口标题 `WindDesk 1.5 增强版`，同一 Tauri 主程序/同一内嵌 sidecar 服务两套界面，无需重启；`index.html` 仅作兼容重定向。新增统一启动 `.cmd`（历史示例/本机工作区各一），旧双包全部保留不覆盖。
- **体积优化**：统一包消除两套页面重复（单页面/单份功能脚本；未使用的旧 `atlas.js/atlas.css` 不装入运行载荷；`index.html` 改为极小重定向）；`demo12.seed` 改用 zstd 压缩 `demo12.seed.zst`（首次演示启动流式解压，实测解压约 0.07–0.08 s，内容字节一致）；`build_exe` 嵌入式 payload.zip 压缩从 level 2 提到 level 9；其余候选模型 6+4、V7/V38/V33 portable 权重、历史数据与离线能力完整保留。
- **自动化回归**（`scripts/verify_winddesk_webstyle.py`，Linux Chromium/Playwright 等效）：`passed=true`；三入口互切/原地换肤/状态保留/跨随机端口重启/演示-工作区偏好隔离/推理中切换（350 ms 延迟）均通过；新增 `unified_client_suite`，三视口两套皮肤 12 页审计通过；旧有 11 下载、模型 6+4、能量步长 305.5/56.3/68.3/67.5 MWh、三栏热力图/回放/推理/任务隔离、脱敏与竞态回归全部保持；截图位于 `runs/winddesk15/screenshots/`（`unified-classic-*.png`、`unified-cockpit-1366x768.png`、`webstyle-full-*.png`）。
- **体积与启动对照**（相对单个 `WindDesk-Tauri-WebStyle-win-x64-EnergyFix.zip`，详见 `docs/部署与工程/WindDesk统一客户端与打包优化.md`）：ZIP 约 139,077,587 → 约 126.4 MB bytes（约 -9.10%；精确字节/哈希以 `runs/winddesk15/champion_package/package-report.json` 为准），解压体积约 155,526,239 → 142,803,406 bytes（约 -8.18%）；实测服务就绪中位 740.9 → 731.1 ms、首页启动中位 307.6 → 305.8 ms，无显著变慢；对照两套 EnergyFix 合计 278,154,468 B 单包减少 54.55%。
- **待验证边界**：Windows 真机/WebView2 启动与三处切换、Windows 缩放与未签名安装包仍未实测；仅 Linux 交叉构建 + Chromium 等效验证；仅 validation、固定验证切片、无生产实时 SCADA、无 ONNX 的边界不变。
