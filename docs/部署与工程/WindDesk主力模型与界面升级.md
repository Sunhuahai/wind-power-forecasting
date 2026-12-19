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
- **限制（如实记录）**：目前没有单独导出/持久化三套模型的完整权重与变换，也未完成 ONNX 转换；在线新数据推理等价于按注册配置重新训练并推理，耗时较长（GPU 本机约分钟级），不能当作已部署毫秒级权重推理。Python sidecar 优先保持数值一致，作为后续权重/ONNX 导出前的基线。
- 输入状态会检查对应快照与本地数据库覆盖：本机验证窗输入齐备；当前 2026-12 七源气象缓存只有近期 NWP，且逐机 SCADA 归档止于 2026-10-19（测试期锁定），因此当前/次日真实场站新数据推理会明确提示缺输入，不能把冻结验证快照当作实时输入。
- 缺输入/权重不可用时的降级：保留原 WindDesk 的轻量 GFS 梯度树/样条试算作为后备，界面明示“未调用主力/降级原因/数据时间”；没有历史样本时不输出虚假概率。

## 3. 七源采集与状态

复用现有 `windpower sync-nwp`、`weather_delivery` 与 `nwp_sync`：P0 `ifs_oper_12z`/`aifs_single_12z`/`aifs_single_18z` 与 P1/P2 `gfs_18z`/`gefs_18z`/`ifs_ens_00z`/`aifs_ens_12z`，按起报、实际接收、D−1 08:45 截止与 `Last-Modified` 校验；`aigfs_12z` 仍为 `experimental/skipped`。本机 2026-12-19 `sync-nwp --health`：P0 21/21 槽位齐备、`p0_healthy=true`；最新账本 222 个槽位 `ok`。断网/缺源测试由仓库既有 `tests/test_nwp_sync.py` 等合成用例覆盖，输入缺源时 `champion_runtime.input_status` 返回可操作提示。

## 4. 模型管理与界面

- 顶部任务分段：超短期/日前/中期；工作模式分段：预测试算/验证回放，严格分离。
- 主算法紧凑分段芯片：主力、对照/基线、后备；界面显示简洁中文名称，不显示版本号。
- 主图：实测绿色粗线、预测蓝色实线、对照虚线/点线；同一时刻悬停读数给出所有曲线 MW 值；统一 MW/MWh。
- 侧栏：实际采用模型、降级/后备原因、数据时间、独立校准（样本不足不输出概率）、推荐前向依据与是否自动切换、输入/采集缺源提示及本机批次。
- 校准口径按每算法自身验证完整日历史达标频率（V7 139/161、V38 97/162、V33 143/162）；这是历史验证研究代理，不是本次预测正确概率。
- 前向推荐比较（仅使用此前至少 30 个完整日选择候选）：V7 131 个共同日相对固定主力 −0.114 pp，V38 132 日 0 pp，V33 132 日 −0.454 pp；结果均未超过固定主力，界面明确提示不自动切换。
- UI 实测：Linux Chrome/Playwright 1366×768（以及对应 Windows 125%/150% 缩放的 1093×614、911×512 等效视口），浅色/深色主题、三任务回放、日前面板试算、悬停读数、导航切换，控制台错误 0、失败请求 0、横向溢出 0；截图在 `runs/winddesk15/screenshots/champion-*.png`（本机脱敏截图，仅本地交付）。Windows 真机与真实 100%/125%/150% 系统缩放尚未启动验证，需在 Windows 复核。

## 5. 桌面与交付形态

- **Windows 兼容版**（实际构建）：`WindDesk-Champion-compat-win-x64.zip`。它复用现有 WindDesk 1.5 的 Python/Web 启动器与 `server.py`、独立工作区，叠加新的 `atlas.js/atlas.css`、`winddesk_extension.py` 与安全模型目录 `champion_catalog.json`；不含新的独立浏览器跳转。它**不是 Tauri WebView 构建**。
- **Tauri 2 外壳源码**：`deploy/winddesk/tauri/`（`Cargo.toml`、`tauri.conf.json`、`src/main.rs`、`ui/`）。源码实现为 Windows 上启动本地回环 Python sidecar 并用 Tauri WebView 承载；当前 Linux 开发机缺 WebView2/Windows 链接环境，**未构建、未真机验证**，不能冒充已完成 Tauri 包。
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

1. 三套 Champion 的独立权重/标准化变换导出与 ONNX 转换尚未完成；当前靠原配置复跑推理，已逐点对齐冻结验证。
2. 当前未授权新日期的实时逐机 SCADA 与多源历史对齐缓存缺失，实时路径只能给出可操作缺源提示并降级到原软件模型。
3. Windows 兼容版 EXE 已用 .NET 编译器交叉构建并校验嵌入清单/资源，但未在 Windows 真机启动；Tauri 2 WebView 构建需 Windows WebView2 环境。
4. macOS/Linux 新版本与旧 WindAtlas 新包按最新范围不产出；旧包保持原样。
