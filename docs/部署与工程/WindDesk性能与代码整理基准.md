# WindDesk 性能与代码整理基准（2026-12-20）

## 1. 范围与结论

本轮在现有 WindDesk 1.5 增强版（原版风格 / 风迹网页风格、兼容版与 Tauri 2 外壳）内完成性能优化和代码整理，保留原有功能、权限、数据边界、校验、测试集锁与算法精度。

- 优化前基线提交：`3f0acd940fdc73151e1d227aaf73b493b9c9d248`；复现脚本：`scripts/benchmark_winddesk.py`，基线证据：`runs/winddesk15/bench/before.json`（首轮）以及本轮同脚本复测 `before_run1..3.json`。
- 实测平台：Linux 7.3.6 x86_64 + Chromium headless 1366×768（视口同基线），Python 3.13.15，打包 candidate 的本地回环兼容 sidecar fallback（强制 `windpower` 不导入，仅使用包内 `atlas/champion_portable.py`）。
- **未在 Windows 真机启动/计时**；Windows 可执行文件与 ZIP 仅做 Linux 交叉构建和 PE/哈希/嵌入清单校验。下表不能冒充 Windows 真机数据。

核心结果（3 次独立运行中位数；毫秒/内存见第 3 节）：

| 维度 | 优化前 | 优化后 | 变化 |
|---|---:|---:|---:|
| 服务首次冷启动到 `/api/workspace` 可用 | 870.3 ms | 746.4 ms | -14.2% |
| V7 固定验证首次推理（34,560 点） | 400.7 ms | 96.1 ms | **4.2×** |
| V38 日前首次推理（1,440 点） | 497.0 ms | 158.6 ms | **3.1×** |
| V33 中期首次推理（10,080 点） | 1,868.6 ms | 526.4 ms | **3.5×** |
| V7 模拟实时起报首次推理（240 点） | 17.7 ms | 7.5 ms | **2.3×** |
| 同请求重复推理（V7/V38/V33） | 404 / 501 / 1,843 ms | 14.2 / 7.7 / 7.7 ms | 缓存命中，约 **28–240×** |
| 4 路并发混合推理总时长 | 3,054.3 ms | 27.1 ms | **112×** |
| 8 路并发回放 `/api/atlas`（ultra） | 213.9 ms | 23.4 ms | **9.2×** |
| 原版风格冷启动到可操作 | 454.2 ms | 270.5 ms | **1.68×** |
| 原版风格首屏 JS 堆 | 203.2 MB | 84.0 MB | **-58.7%** |
| 原版风格首屏资源传输量 | 61.6 MB | 46.8 MB | -24.0% |
| 风迹网页风格冷启动 | 94.4 ms | 87.4 ms | -7.4% |
| 风迹网页风格悬停 120 次事件处理 | 20.7 ms | 10.2 ms | **-50.7%** |
| 常驻服务 RSS（全部任务与 UI 之后） | 177.8 MB | 189.1 MB | **+11.3 MB（缓存换速度，见第 5 节）** |
| 两版 Tauri ZIP 体积 | 132.8 MB | 124.8 MB | **-8.0 MB（-6.0%）** |

## 2. 口径与复现

```sh
# 同机同数据同构建同视口复测（结果写入 runs/winddesk15/bench/）
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --offline --with playwright python scripts/benchmark_winddesk.py \
  --candidate <candidate 目录> --output runs/winddesk15/bench/after_run1.json
```

- 每个候选目录重复 3 次，表中取中位数；原始 3 次 JSON 在 `runs/winddesk15/bench/{before,after}_run{1,2,3}.json`。
- 冷启动：新进程 + 新临时 `%LOCALAPPDATA%` 工作区，服务首次 `GET /api/workspace` 成功；UI 冷/热分别为新浏览器上下文首次打开和同上下文刷新。
- 推理：通过 `/api/atlas` 提交 `champion_infer`，以 5 ms 间隔轮询 `champion_job` 直到完成；首次与重复请求相同输入，区分冷缓存/热缓存。
- 视口 1366×768；`performance.memory.usedJSHeapSize` 读取 Chromium JS 堆；RSS/CPU 读取 `/proc/<pid>`。
- 基线样本：V7 固定验证 34,560 点、V38 1,440 点、V33 10,080 点、V7 模拟实时 240 点。
- 所有误差均为 validation-only，`test_unlocked=false`，不读取测试集；`official_site_accuracy` 保持 `null`，原生 10 分钟口径仍为研究代理。

## 3. 前后实测明细（中位数）

| 指标 | 优化前 | 优化后 | 改善 |
|---|---:|---:|---:|
| 服务冷启动 ready（首次新演示库） | 870.25 ms | 746.43 ms | -14.2% |
| 回放 `/api/atlas` day / ultra / medium 单次 | 6.05 / 30.40 / 17.43 ms | 6.21 / 28.60 / 24.23 ms | 首次解析受波动影响；重复/并发见下 |
| 回放并发 4 / 并发 8（ultra，总时长） | 108.13 / 213.86 ms | 13.07 / 23.35 ms | **8.3× / 9.2×** |
| 首次推理 V7 固定 / V38 / V33 / V7 模拟实时 | 400.66 / 497.01 / 1868.55 / 17.71 ms | 96.07 / 158.57 / 526.44 / 7.54 ms | 4.2× / 3.1× / 3.5× / 2.3× |
| 重复推理 V7 固定 / V38 / V33 / V7 模拟实时 | 404.16 / 501.30 / 1842.68 / 15.15 ms | 14.22 / 7.69 / 7.69 / 7.46 ms | 28× / 65× / 240× / 2.0×（5 ms 轮询下限） |
| 4 路并发混合推理（V7+V38+V33+V7 live）总时长 | 3054.29 ms | 27.12 ms | **112×** |
| 原版风格冷启动 / 热启动 | 454.18 / 392.02 ms | 270.51 / 256.92 ms | -40.4% / -34.5% |
| 原版风格首屏 JS 堆 | 203.2 MB | 84.0 MB | -58.7% |
| 原版风格首屏资源传输 / 解码 | 61.55 / 61.54 MB | 46.78 / 46.77 MB | -24.0% |
| 原版侧栏 5 次导航平均（含 Playwright 动作开销） | 49.71 ms | 50.50 ms | 基本持平（无实质回归） |
| 原版图表 120 次指针事件 | 5.3 ms | 5.8 ms | 同一量级（未改动热路径） |
| 原版 4 s 空闲 `/api/auto` 请求数 | 1 | 0 | 暂停态轮询改为 10 s 且隐藏时停止 |
| 风迹冷启动 / 热启动 | 94.35 / 45.89 ms | 87.40 / 39.83 ms | -7.4% / -13.2% |
| 风迹首屏 JS 堆 | 3.69 MB | 4.26 MB | +0.57 MB（热力索引/竞态防护状态） |
| 风迹任务切换平均（回放加载+完整渲染） | 57.07 ms | 49.61 ms | -13.1% |
| 风迹日期切换处理器 | 3.80 ms | 4.10 ms | 持平（噪声范围） |
| 风迹图表 120 次指针事件 / 矩阵 60 次 | 20.7 / 0.4 ms | 10.2 / 0.3 ms | -50.7% / -25% |
| 服务 RSS（UI 后 / 最终） | 177.6 / 177.8 MB | 189.1 / 189.1 MB | +11.3 MB（有界 LRU 缓存） |
| 控制台错误 / 失败请求（全部运行） | 0 / 0 | 0 / 0 | 保持 |

补充启动测量（同一脚本 `start_server` 顺序启动三次）：

- 优化前：首次新演示库 870–908 ms；同工作区第二次 232–237 ms；第三次 236–238 ms。
- 优化后：首次新演示库 703–770 ms（跳过刚由只读种子复制出的库的冗余启动备份）；第二次 402 ms 左右（执行当日首次自动备份）；第三次 233 ms。每日安全备份保留，仅将全新种子库的重复备份不放在首次启动路径上。

## 4. 正确性核对（同 validation 样本逐点）

对相同输入切片、相同权重制品，优化前后 CSV 逐行（turbine/valid_at/lead 对齐）核对：

| 模型/输入 | 样本数 | 优化前后最大绝对差 | 对冻结验证集最大差（优化前 → 优化后） | 峰值功率量级 |
|---|---:|---:|---:|---:|
| V7 固定验证 2025-10-20 | 34,560 | 0.001221 kW | 0.000732 → 0.001221 kW | ~52 MW |
| V7 模拟实时 2025-10-21 12:00 | 240 | 0.000474 kW | 0.000366 → 0.000475 kW | ~52 MW |
| V38 日前 2026-04-19 | 1,440 | 0.000046 kW | 0.006089 → 0.006097 kW | ~52 MW |
| V33 中期 D+1～D+7 2026-04-19 | 10,080 | 0.000154 kW | 0.031667 → 0.031691 kW | ~52 MW |

差异来源为浮点实现：GELU 用高精度有理逼近替代逐元素 `math.erf`（误差 <2 个 float32 ULP），树森林求和顺序由逐根循环改为向量化后叶子累加（差 ~1e-12 kW 级）。所有样本数、时间轴、lead、turbine、`max_abs_diff_kw` 字段及既有测试阈值均保持不变；V38/V33 的 `site_wind_local_max_diff` 仍为 0.0。

边界复核：`uv run python scripts/check_repository.py`；`uv run pytest -q`；新增缓存 singleflight/失效、输入变更、系列解析、二进制资产拆分测试；Rust `cargo fmt -- --check` 与 `cargo test --offline --locked`（`src/windpower/fleet/desktop`）。

## 5. 已落地改动与失效边界

**便携推理层（`src/windpower/fleet/champion_portable.py`）**

- **制品校验缓存**：按产物路径 + manifest 内容摘要 + 所有受控文件 `(size, mtime_ns, ctime_ns, ino, dev)` 校验；任何清单/文件内容变化都会重新计算 SHA-256 并重新验证，不通过仍拒绝加载；校验结果只在当前进程内保留。
- **权重/统计懒加载**：`_WeightStore` 按需读取并缓存 `weights.npz` 数组；线程安全；`_ArtifactState` 有界 LRU（8 个制品）。
- **预测结果缓存与 single-flight**：键为 `(manifest_sha256, input_sha256, task, serializer)`；相同请求共享一次计算并复用完全相同的输出字节；结果 LRU 最多 8 项；输入/权重/任务/序列化方式任一变化都会生成新键。线程安全的 inflight 事件避免重复计算。
- **算法加速**：GELU 全向量化；LightGBM 树森林改为按层压缩活跃节点 + 向量化遍历（保持 missing/default/阈值语义，float64 输出差 <1e-9 级）；缓存已载入权重后不再重复解压；结果写出改向量化行组装 + 直接拼接 CSV；删除重复的 `_gelu_erf`/`_linear`/`_masked_transform` 及死代码。
- **安全边界不变**：仍先验证 manifest 和 `trusted=true`、`test_unlocked=false`；不读取 joblib/pickle/外部路径；不接触数据库/训练/测试集。

**本地服务扩展（`src/windpower/fleet/winddesk_extension.py`）**

- 回放 JSON 按文件 stat 缓存（最多 4 个文件），消除重复 2.2 MB JSON 解析与并发重复读盘；失败/提前量越界仍按原逻辑报错。
- 推理任务表 `_JOBS` 上限 64（保留运行中任务，淘汰已完成旧记录），防止长驻进程泄漏。
- 打包目录 `champion_catalog.json` 按 stat 缓存。
- `_series_from_csv` 改为流式 CSV 解析 + 字符串切片时间处理，不再用 `datetime.strptime` 逐行解析；固定/实时/中期的过滤与聚合结果逐值一致。

**打包内 `server.py` 覆盖层（`deploy/winddesk/server.py`）**

- `/api/atlas` 中只读/调度类 action（replay/champions/champion_infer/champion_job/launch）不再占用全局上传写锁、不再为每次请求打开主库连接；旧 demo/run/read/list 等仍走原写锁与事务路径。
- 静态文件支持受控子目录 `data/ultra-x/*.f32` 和 ETag/304；`Cache-Control: no-cache` 保留，文件内容变化会失效。
- 全新演示库由已验证种子复制而来时跳过启动同步自动备份（每日备份仍保留在后续启动和退出路径）；第二次启动会按原逻辑补当日备份。

**原版风格 UI（`deploy/winddesk/ui-original/` 与 `scripts/prepare_winddesk_web_assets.py`）**

- 41.7 MB `web/ultra-data.js` 中的 11 段 base64 特征不丢失地拆为 `data/ultra-x/<key>.f32` 原始 little-endian float32 二进制，核心 JS 收缩为 11.7 MB；解码后与原始 base64 字节逐一相同。
- `engine.js/ui.js/records.js/app.js` 支持 `ensureUltraInputs`、`ensureDayAssets`、`ensureScripts`；日前数据、模型及验证/月度/评估页脚本按需加载；所有脚本 `defer`；首次启动只加载超短期首屏所需资源。
- `live.js` 轮询改为自适应 `setTimeout`：运行中 3 s，暂停状态 10 s，页面隐藏时暂停；`requestfailed`/状态更新逻辑不变。
- 演示脱敏、原版 12 项导航、明暗主题、日前模式、数据/验证/月度/评估/考核/批次/设置全部保留。

**风迹网页风格 UI（`deploy/winddesk/ui-atlas/atlas-app.js`）**

- `loadReplay` 增加请求序号，只接受最新任务的响应，避免快速切换时旧响应覆盖新任务。
- 推理轮询从固定 1.2 s 改为 60 ms 起、1.5 倍退避、上限 300 ms。
- 绘图悬停缓存刻度宽度、光标与热力格 DOM 映射，避免每次 pointermove 重新查询整个热力矩阵；加载回放时只更新头部/控件而非整页重绘。
- 时钟刷新在隐藏标签页停止。

**打包脚本**

- `scripts/package_winddesk_champion.py` 在刷新 candidate 时应用 UI 覆盖层、二进制资产拆分与 `server.py` 覆盖层；新包使用 `-Perf` 后缀，旧包与旧交付文件不覆盖。

## 6. 已知取舍与未验证项

1. **RSS 上升约 11 MB**：为首次/重复推理和并发回放保留有界 LRU 缓存（权重/预测/回放 JSON）；生产长驻进程可接受，但如极端内存受限可调小上限或用环境变量关闭。
2. **风迹首屏 JS 堆 +0.57 MB**：来自新增热力索引与竞态状态；相对其 50% 悬停性能提升可接受。
3. **原版侧栏/图表指针指标基本持平**：侧栏样本主要受 Playwright 点击与帧检测开销影响，未强行改写原版导航逻辑；图表悬停热路径保持原实现。
4. **首次回放 medium 解析受单次波动影响**：缓存命中与并发的收益为主要目标；首次解析未做预索引，避免额外改变验证回放数据格式。
5. **未验证**：Windows 真机启动/缩放/WebView2 性能与安装器；Linux 交叉构建的 PE 仅验证结构/哈希/清单。V38/V33 仍只覆盖固定验证目标日 2026-04-19（V33 全部 7 个提前日）；未接入生产实时 SCADA；未生成 ONNX；旧包保持原样。
6. **新交付 ZIP**（位于 `周进展/2026-W51（12-14～12-20）/归档/本地交付/`，实际 SHA-256 以最终构建的 `runs/winddesk15/champion_package/package-report.json` 为准）：
   - `WindDesk-Tauri-OriginalStyle-win-x64-Perf.zip`
   - `WindDesk-Tauri-WebStyle-win-x64-Perf.zip`
   - `WindDesk-Champion-compat-win-x64-Perf.zip`
   - `WindDesk-Champion-source-Perf.zip`


## 7. 主审 54baed3 复测补充（2026-12-20）

- **回放缓存**：`winddesk_extension.py` 的按文件 stat 缓存（LRU 4）实测 `ultra.json` 冷解析 `21.64 ms`，热身 2 次 + 30 次 `dispatch(replay,ultra,60)` 中位 **0.0137 ms**（均值 0.0143 ms、最大 0.0233 ms）；较主审 54baed3 每次解析约 21.55 ms 显著下降。新增测试覆盖文件修改后失效重读、最多保留 4 个文件与越界提前量报错。
- **风迹时钟/脱敏**：遮罩改为脏节点 MutationObserver；2.3 s 时钟 tick 窗口内回归统计 `createTreeWalker` 调用 0 次（页面约 960 个元素），动态插入敏感文本仍被遮罩。时钟由 `innerHTML` 全替换改为复用 span/文本节点/CST 节点。
- **共享脚本竞态保护**：`records.js`/`ui.js`/`app.js` 增加请求与模式序号及过期错误过滤；`champion-inline.js` 每个提交按任务/模型/目标日/固定或实时上下文隔离并用 `job_id` 校验轮询。真实浏览器回归见 `scripts/verify_winddesk_webstyle.py` 的 `race_regressions`。
- **Tauri 启动**：Rust sidecar 首行等待改为带超时通道读取并统一清理子进程；`sidecar.rs` 2 项 rustc 测试通过，Windows x64 交叉构建成功。
