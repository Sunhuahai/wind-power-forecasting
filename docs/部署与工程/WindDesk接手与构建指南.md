# WindDesk 统一 Windows x64 客户端接手与构建指南

本文档面向后续接手维护 **WindDesk 统一 Windows x64 客户端** 的工程师，说明重构后的模块结构、数据流、新增算法步骤、外部资源清单、一键构建与验收方法，以及常见问题排查。

> [!IMPORTANT]
> 本工程范围仅限桌面端与离线交付工程层：不改动预测数学、模型权重、训练/评测框架、考核口径或数据划分。仅使用 `validation` 窗口验证，`test_unlocked=false`，`official_site_accuracy=null`。

---

## 1. 模块结构

### 1.1 前端界面（单页面双皮肤 + 三栏航电视图）

| 文件 | 职责 |
|---|---|
| `deploy/winddesk/ui-shared/winddesk-shared.js` | 两套界面与三栏共用的唯一事实源：格式化与基础统计、`taskMeta` / `ROLE_LABELS` / 提前量文案、基于显式步长的电量积分（`stepHoursFromSeries` / `energyFromSeries`）、脏节点演示脱敏器（`createDemoMasker`）、`/api/atlas` 超时请求（`atlasApi`）、任务上下文与模型就绪判定（`contextKeyFor` / `evaluateModelDecision` / `resolveResultView`）、竞态隔离轮询管理器（`createJobManager`） |
| `deploy/winddesk/ui-original/champion-inline-curve.js` | 12 模块页面内嵌主力模型卡片的 SVG 曲线与提前量选择器渲染 |
| `deploy/winddesk/ui-original/champion-inline.js` | 12 模块页面内嵌主力模型面板控制器（调用 `WindDeskShared` 与 `WindDeskChampionCurve`） |
| `deploy/winddesk/ui-atlas/atlas-cockpit-charts.js` | 三栏航电视图的场站表盘、SVG 曲线图、悬停十字线与 tooltip 缓存、统计卡、图例、逐小时误差/功率热力矩阵 |
| `deploy/winddesk/ui-atlas/atlas-cockpit-panels.js` | 三栏航电视图的顶栏徽章、任务/日期/提前量控件、左栏摘要、右栏可信度与降级面板 |
| `deploy/winddesk/ui-atlas/atlas-cockpit-bridge.js` | 三栏航电视图的同源 iframe `postMessage` 通信与独立访问时的 `/api/ui-preference` 串行队列 |
| `deploy/winddesk/ui-atlas/atlas-cockpit-app.js` | 三栏航电视图的轻量化状态编排与事件绑定 |
| `deploy/winddesk/ui-atlas/winddesk-client.js` | 统一客户端双皮肤切换（经典蓝白 ↔ 风迹黑色完整 12 模块 ↔ 航电三栏）与持久偏好同步 |

### 1.2 Python 算法注册、推理与打包

| 文件 | 职责 |
|---|---|
| `src/windpower/fleet/algorithm_registry.json` | 统一算法目录配置：任务元信息（`task_name` / `replay_task` / `threshold` / `step_minutes` / `default_lead` / `lead_unit`）、模型列表（主力/基线/对照）、回放曲线名称、后备模型与 DB 快照定义 |
| `src/windpower/fleet/algorithm_registry.py` | 零外部依赖的注册表加载与校验器（同时适用于仓库环境与离线 sidecar） |
| `src/windpower/fleet/champion_runtime.py` | 从 `algorithm_registry` 构造 `CHAMPIONS` / `BASELINES` / `TASK_NAMES`，导出包含 `curve_names` 与任务元信息的 `status_payload()`；支持 `registry_path` 覆盖用于合成回归 |
| `src/windpower/fleet/champion_portable.py` | 去数据库 NumPy 可携带推理运行时；新增 `register_portable_runner()` 运行器注册表，按 `metadata.portable_runner` 或 `(format, task)` 分发 |
| `src/windpower/fleet/winddesk_extension.py` | sidecar `/api/atlas` 后端调度；共用 `algorithm_registry` 的步长、默认提前量与任务名校验 |
| `src/windpower/fleet/winddesk_security.py` | 站名多编码递归扫描（含嵌套 ZIP/Office/zstd）、坐标对扫描、`grid-sha256:` 脱敏令牌生成、私有路径标记检查 |
| `src/windpower/fleet/winddesk_packaging.py` | 外部资源清单校验、动态 `WebView2Loader.dll` 与 Tauri EXE 查找、R4/R5 无损增量压缩、干净目录 overlay 装配、sidecar EXE 编译与确定性 ZIP 输出 |
| `src/windpower/fleet/winddesk_verify_support.py` | Playwright 端到端回归复用的服务启停、HTTP 轮询、偏好 API、电量解析、脱敏断言与异常记录器 |

### 1.3 命令行入口（薄包装，禁止 `scripts/` 互相 import）

- `scripts/build_winddesk_unified.py`：统一一键构建入口（支持 `--check-only`、可选 `--build-tauri`、独立 `--build-root` 与 `--output-name`）。
- `scripts/package_winddesk_champion.py`：兼容旧命令的薄 CLI 包装（保留全部既有参数与导出符号）。
- `scripts/verify_winddesk_webstyle.py`：Linux Chromium 等效全量 Playwright 回归脚本。
- `scripts/build_winddesk_tauri_windows.sh`：Tauri 2 Windows x64 交叉构建脚本。

---

## 2. 数据流

```text
用户操作（经典 / 风迹 12 模块 / 航电三栏）
  → WindDeskShared.atlasApi() POST /api/atlas
  → deploy/winddesk/server.py
  → winddesk_extension.dispatch()
      ├─ action="champions"       → champion_runtime.status_payload() 或离线 atlas/champion_catalog.json
      ├─ action="champion_infer"  → 后台线程调用 champion_portable.predict_artifact()
      │                              → _resolve_portable_runner() → NumPy 推理（无 DB/无 Torch）
      │                              → 按 algorithm_registry 步长元信息聚合 series / series_by_lead
      ├─ action="champion_job"    → 轮询并返回 job_id 校验后的任务状态与结果
      └─ action="replay"          → 读取 atlas/{day,ultra,medium}.json 冻结验证回放
  → 前端 WindDeskShared.createJobManager() 校验 contextKey + job_id 防竞态
  → WindDeskShared.energyFromSeries() 按后端显式 step_hours/step_minutes 计算电量
```

---

## 3. 新增同类算法步骤

对于沿用现有可携带格式（`ultra_npz_v1` / `fleet_npz_v1`）或回放/对照模型的新算法，**无需修改 UI、DB 或打包脚本**：

1. **导出实验/配置**：在 `configs/experiments/` 新增配置并完成验证集产物导出（或如为新推理格式，在 `champion_portable.py` 通过 `register_portable_runner("<name>", handler)` 注册运行器）。
2. **登记注册表**：在 `src/windpower/fleet/algorithm_registry.json` 的 `models` 中添加一条记录（若为新回放曲线，同步在 `curve_names` 中添加显示名）。
   - 对照/基线模型只需填写 `id`、`task`、`display_name`、`role`（`baseline` 或 `comparison`）、`curve_key`。
   - 主力模型须确保每个 `task` 恰好只有一个 `role: "champion"`。
3. **验证回归**：
   ```sh
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run pytest -q tests/test_winddesk_refactor.py
   ```
   `test_synthetic_algorithm_registers_without_ui_or_db_changes` 已证明通过自定义注册表即可动态出现在模型目录与曲线名称中，无需改动前端或打包代码。

> [!NOTE]
> 新架构边界：如新增一个全新的 **预测任务类型**（非现有 `ultra_short` / `day_ahead` / `medium_term`），仍需在前端任务开关顺序、回放数据导出和 `DEFAULT_TASKS` 回退表中同步补充对应交互项；若是同类新增算法/对照模型/同格式主力替换，仅需配置注册表和对应模型实现。

---

## 4. 外部私有资源清单（严禁入 git）

以下文件因体积、版权或数据合规要求不入库，构建前须放在本地忽略目录并通过 CLI 参数或环境变量显式传入：

| 资源项 | 环境变量 | 内容与准备方式 |
|---|---|---|
| 原版 WindDesk 1.5 目录 | `WINDDESK_ORIGINAL_DIR` | 解压原版 WindDesk 1.5 发行包，须含 `server.py`、`demo12.seed`、`report.xlsx`、`calibration.json`、`bias.csv`、`models/ultra.wdmodel`、`models/day.wdmodel` 等 |
| Atlas 数据切片目录 | `WINDDESK_ATLAS_ASSETS_DIR` | 包含 `day.json`、`medium.json`、`ultra.json`、`model.json`、`reference.json`、`request.json`（由项目导出流程生成，打包时自动将顶层坐标替换为 `grid-sha256:` 令牌） |
| 外置候选模型目录 | `WINDDESK_CANDIDATE_MODELS_DIR` | 从原版 ZIP 的 `候选模型/` 仅提取 4 个 `.wdmodel`：`day-R3.wdmodel`、`ET-Local-R2.wdmodel`、`ultra-R3.wdmodel`、`XGB-Residual-R2.wdmodel` |
| 可携带推理制品目录 | `WINDDESK_PORTABLE_DIR` | 默认 `runs/champion_portable/`，含 `ultra_short/`、`day_ahead/`、`medium_term/` 下由 `scripts/export_champion_artifacts.py` 导出的权重、统计量、验证切片与模拟起报切片 |
| 基础 Python 运行时 payload | `WINDDESK_BASE_PAYLOAD` | 含 `python314.dll` 与 `Lib/` 的原版 `payload.zip`（打包时自动跳过 `*.pyi`、`tests/` 与旧静态脚本） |
| .NET 编译工具集 | `WINDDESK_DOTNET_TOOLS` | 本机须有 `dotnet` CLI；工具目录须含 `microsoft.net.compilers.toolset/.../csc.dll` 与 `microsoft.netframework.referenceassemblies.net48/.../v4.8/` |
| Tauri Windows 可执行文件 | `WINDDESK_TAURI_EXE` | 通过 `scripts/build_winddesk_tauri_windows.sh` 交叉构建生成，或显式传入 |
| WebView2Loader.dll | `WINDDESK_WEBVIEW2_DLL` | 由 `resolve_webview2_dll()` 按显式参数 → 环境变量 → `CARGO_HOME/registry/src/*/webview2-com-sys-*/x64/WebView2Loader.dll` 动态发现，不再写死单机哈希目录 |
| 系统 CLI 工具 | PATH | `zstd`（用于压缩与递归扫描 `demo12.seed.zst`）、`node`（可选，用于 JS 语法自检） |

---

## 5. 一键校验与构建

### 5.1 仅检查外部输入完整性

```sh
uv run python scripts/build_winddesk_unified.py --check-only
```

缺失项会以 JSON 结构化返回并给出非零退出码与准备提示。

**在干净目录复现同一份算法目录时**，还需在仓库根目录准备以下本地输入。`--check-only` 不校验这两类记录，`--portable-dir` 只指定推理制品目录。

- 按 `src/windpower/fleet/algorithm_registry.json` 的 `models` 清单，将原构建使用的逐日验证记录放到 `runs/<模型 ID>/per_day.csv`。主模型目录用 `frozen_run`，对比模型目录用 `id`。仅使用 validation 数据。缺少记录时，模型即使携带权重也可能显示不可用，历史达标率与推荐结果也会变化。
- 要复现采集状态，需准备同批次的 `runs/nwp_sync/latest.json`。采集状态还受构建日期影响。历史快照仅供复核，新发布时应使用实际采集记录。

这些输入仅供本地构建，不入库。复核时可对照两个构建目录下的 `champion_candidate/atlas/champion_catalog.json`，逐项检查 `models`、`inputs`、`recommendations` 和 `portable`。

### 5.2 独立构建目录打包（不覆盖历史交付包）

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/build_winddesk_unified.py \
  --original-dir runs/winddesk15/original \
  --atlas-assets-dir runs/winddesk15/candidate/atlas \
  --candidate-models-dir runs/winddesk15/original/候选模型 \
  --portable-dir runs/champion_portable \
  --base-payload runs/winddesk15/build/payload.zip \
  --tools runs/winddesk15/tools \
  --build-root runs/winddesk15/unified_maintainable_build \
  --output-name WindDesk-Tauri-Unified-win-x64-Maintainable \
  --only unified
```

如需同时从源码重新交叉编译 Tauri 壳，附加 `--build-tauri`（依赖 `WINDDESK_CROSS_DIR` 下的离线 Rust 工具链）。

### 5.3 从干净 `git archive` 验证重建

```sh
TMP=$(mktemp -d)
git archive HEAD | tar -x -C "$TMP"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python "$TMP/scripts/build_winddesk_unified.py" \
  --original-dir "$PWD/runs/winddesk15/original" \
  --atlas-assets-dir "$PWD/runs/winddesk15/candidate/atlas" \
  --candidate-models-dir "$PWD/runs/winddesk15/original/候选模型" \
  --portable-dir "$PWD/runs/champion_portable" \
  --base-payload "$PWD/runs/winddesk15/build/payload.zip" \
  --tools "$PWD/runs/winddesk15/tools" \
  --build-root "$TMP/build" \
  --output "$TMP/out" \
  --output-name WindDesk-Tauri-Unified-win-x64-CleanCheck \
  --only unified
```

---

## 6. 验收与检查清单

```sh
# 1. 单元测试（含合成数据与重构回归）
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run pytest -q

# 2. 仓库边界与入库红线检查
uv run python scripts/check_repository.py

# 3. Rust 桌面核心单测
cd src/windpower/fleet/desktop && cargo test --offline --locked && cd -

# 4. Linux Chromium 等效全量 Playwright 回归
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --offline --with playwright \
  python scripts/verify_winddesk_webstyle.py \
  --candidate runs/winddesk15/unified_maintainable_build/champion_candidate \
  --output runs/winddesk15/unified_maintainable_build/webstyle_verify.json \
  --screenshots runs/winddesk15/unified_maintainable_build/screenshots
```

**验证边界声明**：
- 本机完成的是 **Linux 等效验证**：Python 单测、Rust 单测、仓库契约检查、外部清单检查、确定性打包、脱敏扫描与 Chromium/Playwright 端到端回归，以及与基准包 `AuditFix4.zip` 的 V7/V38/V33 和 V7 模拟起报逐点比对。
- **Windows 真机尚未验证**：WebView2 Runtime 实际启动、C# Launcher 解压运行、Windows 125%/150% DPI 缩放、未签名 SmartScreen 提示及 Tauri 窗口生命周期需在 Windows 10/11 x64 真机上完成最终验收。

---

## 7. 常见排错

| 现象 | 原因与处理 |
|---|---|
| `--check-only` 报告缺少 `atlas_assets_dir` | 未传入 `--atlas-assets-dir`，或目录下缺少 `day/medium/ultra/model/reference/request.json` 中任一文件；补齐后重跑 |
| 报错 `zstd CLI is required` | 系统未安装 `zstd`；安装后确保 `zstd` 在 `PATH` 中 |
| 报错 `Forbidden station identifier` 或 `Forbidden coordinate pair` | 暂存载荷中混入了站名或明文经纬度对（含嵌套 ZIP/xlsx/zstd）；检查外置资产来源并走 `winddesk_security` 脱敏流程 |
| 报错 `未找到 WebView2Loader.dll` | 未设置 `WINDDESK_WEBVIEW2_DLL` / `CARGO_HOME` 或 cargo registry 未包含 `webview2-com-sys`；通过 `--webview2-dll` 显式指定 |
| `verify_winddesk_webstyle.py` 提示端口或锁文件冲突 | 每次运行务必使用独立临时工作区，或检查是否有残留 sidecar 进程 |
| 界面切换后电量显示 `—` | 后端未提供显式 `step_hours` 或 `step_minutes`；按约定未知步长必须显示 `—`，检查 `algorithm_registry.json` 与 `_curve_step_metadata` |
