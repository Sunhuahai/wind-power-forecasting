# WindDesk 统一客户端与打包优化

2026-12-20。基于 `379989e` EnergyFix 将 Windows x64 的经典蓝白与风迹黑色界面合并为单一 WindDesk 客户端：同一 Tauri 主程序、同一内嵌 sidecar、同一工作区数据库，无需重启即可在经典蓝白、风迹黑色完整 12 模块、风迹航电三栏之间双向切换。

## 1. 架构与状态保持

- **单页面双皮肤**：`deploy/winddesk/ui-atlas/atlas.html` 同时包含经典 chrome（`#classicAside`、`#classicHeader`）和风迹 chrome（`.wa-header`、`.wa-pagebar`），12 个功能模块 DOM 与脚本（`ui.js`、`app.js`、`records.js`、`live.js`、`champion-inline.js` 等）只有一份。`winddesk-client.js` 原地切换 `body.ui-classic`/`body.atlas-full`、启停 `atlas-screen.css`/`atlas-full.css`、在 `#classicNavSlot` 与 `#waNavSlot` 间移动同一个 `#nav`，同步标题/站名/来源/服务镜像，不重新执行功能脚本，因此不丢当前页面、任务、日期、输入、批次、进行中推理和结果。
- **三处顶栏**：经典 `#classicUiSwitch`、风迹 `#waUiSwitch`、航电三栏 `#cockpitUiSwitch` 都提供“风迹航电 / WindDesk 经典”紧凑切换；风迹内部保留“完整功能 12 模块 / 航电三栏主视图”。
- **航电三栏保活**：`atlas-cockpit.html` 在统一客户端中以同源 iframe `#cockpitFrame` 按需加载，切走仅隐藏，切回时其任务/日期/推理结果原样保留；三栏“完整功能 12 模块”和经典切换通过 `postMessage` 通知父页。直接访问 `/atlas-cockpit.html` 仍可独立运行。
- **持久偏好**：`/api/ui-preference` GET/POST 将 `{ui, atlas_view}` 原子写入 `DB.parent/ui_preference.json`。演示目录 `%LOCALAPPDATA%\\WindDesk-Atlas-History` 与本机工作区 `%LOCALAPPDATA%\\WindDesk-Atlas` 各自独立；随机端口重启仍读取上次偏好；初次默认 `atlas/console`。`localStorage` 仅 `file:` 离线预览回退。
- **统一 Tauri 外壳**：`deploy/winddesk/tauri/src/main.rs` 统一打开 `/atlas.html`，标题“WindDesk 1.5 增强版”；`index.html` 为兼容重定向；统一 ZIP 仅一套启动脚本（历史示例/本机工作区）。

## 2. 体积优化

| 项目 | 单个 EnergyFix 包（WebStyle） | 统一包 | 变化 |
|---|---:|---:|---:|
| ZIP 字节 | 139,077,587 | 约 126.4 MB（精确值见 `package-report.json`） | 约 -9.10% |
| 解压总字节（ZIP 内条目） | 155,526,239 | 142,803,406 | -12,722,833（-8.18%） |
| 说明 | 两套独立交付（另一原版 EnergyFix 包 139,076,881 B） | 单一统一 ZIP | 旧包全部保留不覆盖 |

- `demo12.seed`（67.5 MB）→ `demo12.seed.zst`（zstd -19，约 14.8 MB，载荷内再压缩）；首次演示启动流式解压（约 0.07–0.08 s），解压字节与原始 seed 完全一致。
- 嵌入式 `WindDesk-Champion.exe` 的 `payload.zip` 压缩级别由 2 提升至 9（原 123.35 MB 载荷压缩为约 115.2 MB）。
- 消除重复：单一 `atlas.html` 统一页面、单一功能脚本集；`index.html` 改为极小重定向；不再装入未使用的 `web/atlas.js`、`web/atlas.css`。
- 保留：6 个内置模型 + `候选模型/` 4 个原文件（原样字节）、V7/V38/V33 portable 权重与输入切片、全部历史/演示数据、离线推理、EnergyFix 电量步长、全部原功能。

## 3. 初步启动性能（同机 Linux，3 次中位数，候选 sidecar + Chromium）

| 指标 | 旧 EnergyFix 候选 | 新统一候选 | 变化 |
|---|---:|---:|---:|
| sidecar 启动就绪（含首次 demo seed 准备） | 740.9 ms | 731.1 ms | -9.8 ms（无显著拖慢） |
| 浏览器 `/atlas.html` 首屏就绪 | 307.6 ms | 305.8 ms | -1.8 ms |

说明：仅为 Linux 等效测量（3 次中位数，最终包复测；明细见 `runs/winddesk15/bench/unified_metrics.json`）；Windows 真机/WebView2 未验证。对照两套 EnergyFix 合计 278,154,468 B，统一单包减少 54.55%。

## 4. 自动化回归证据

运行：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --offline --with playwright python scripts/verify_winddesk_webstyle.py`

- 测试工具：`scripts/verify_winddesk_webstyle.py`（隔离临时工作区与临时 `LOCALAPPDATA`）；结果写入 `runs/winddesk15/bench/webstyle_full_verify.json`；截图写入 `runs/winddesk15/screenshots/`。
- 三入口互切：`unified_client_suite` 验证 WebStyle→经典→风迹、风迹→航电三栏、三栏→经典→风迹恢复、三栏→完整功能；URL 始终停留在 `/atlas.html`，哨兵变量保持，无页面重载。
- 状态保持：经典↔风迹切换保留 `#forecast` 当前页、日前任务、日期/对象/方案/显隐输入与已保存批次；350 ms 延迟的冠军推理在切经典期间完成，回风迹仍显示 305.5 MWh，`champion_infer` 仅 1 次；三栏内推理结果经经典往返不变。
- 跨重启记忆：同一临时工作区更换 4 个随机端口，初次默认 `atlas/console`；设置经典后重启恢复经典；设置 `atlas/cockpit` 后重启恢复三栏；工作区模式偏好与 demo 偏好隔离。
- 视口/缩放：1366×768、1093×614、911×512 三视口下风迹与经典各 12 页全部通过标题、导航、控件不截断、无横向溢出、无控制台/请求错误与脱敏；三栏在 1093×614/911×512 无溢出。
- 旧功能：全部 11 个下载、模型 6+4 登记/导出/切换、V7 固定/模拟实时/V38/V33 推理曲线与提前量复用、EnergyFix 电量 305.5/56.3/68.3/67.5 MWh、恒功率 6.7/40.0/— MWh、三栏回放热力图 168 色块、竞态/任务隔离、备份还原退出全部通过。
- 截图：`runs/winddesk15/screenshots/unified-classic-dashboard-1366x768.png`、`unified-classic-forecast-1366x768.png`、`unified-classic-models-1366x768.png`、`unified-classic-settings-1366x768.png`、`unified-cockpit-1366x768.png`、`webstyle-full-*/webstyle-full-forecast-*.png`。

## 5. 交付与未验证项

- 统一 Windows 包：`周进展/2026-W51（12-14～12-20）/归档/本地交付/WindDesk-Tauri-Unified-win-x64.zip`（最终大小与 SHA-256 见 `package-report.json` 与最终汇报）；旧 EnergyFix/Models/Cockpit/Perf/Full 等包保留不覆盖。
- 未验证：Windows 真机/WebView2 实际启动与三处切换、Windows 125%/150% 系统缩放、代码签名/NSIS 安装器；仅 Linux 交叉构建与 Chromium/Playwright 等效验证。
- 边界未变：仅 validation、`test_unlocked=false`、无生产实时 SCADA、无 ONNX、固定验证切片；未改线上站、`AGENTS.md` 或算法。
