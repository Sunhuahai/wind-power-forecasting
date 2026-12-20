# WindDesk WebStyle 全功能界面一致性与操作映射

2026-12-20。范围：Windows x64 WindDesk 1.5 增强版的**统一客户端**（经典蓝白、风迹黑色完整 12 模块、风迹航电三栏三可见界面）。目标是将原版独立界面的全部子页、弹窗、表单、筛选、逐机/批次操作、自动运行、验证/评估、考核、数据/模型管理、设置/备份恢复、帮助与新增 Champion 面板统一到同一套本机 sidecar、同一 SQLite/批次库、同一工作区与同一 Tauri 主程序中。12 个完整功能模块在 `/atlas.html` 内原位提供，**不再依赖跳回 `/index.html` 的“原版独立入口”链接**；同时保留原风迹黑色航电三栏预测主视图 `/atlas-cockpit.html`（统一客户端中以内嵌保活层原地切换）。三处顶栏均有“风迹航电 / WindDesk 经典”切换，风迹内部保留“完整功能 12 模块 / 航电三栏主视图”切换；切换不重启、不跳蓝白旧页、不丢当前页面/任务/输入/日期/批次/进行中推理与已运行结果。偏好由服务端 `/api/ui-preference` 按工作区目录持久化（演示库 `WindDesk-Atlas-History` 与本机工作区 `WindDesk-Atlas` 隔离），初次默认风迹；随机端口变化不影响记忆。

## 1. 统一视觉与入口

- 入口：`deploy/winddesk/ui-atlas/atlas.html`（12 个完整功能模块）；外壳脚本 `atlas-app.js`；黑色航电覆盖层 `atlas-full.css`；基础仪表样式沿用打包为 `atlas-screen.css` 的 `deploy/fleet-dashboard/screen.css`，顶部/导航/面板沿用 `deploy/fleet-dashboard/index.html` 的品牌、时钟、徽章、导航与图表语言。
- 恢复的原风迹航电三栏预测主视图：`deploy/winddesk/ui-atlas/atlas-cockpit.html` + `atlas-cockpit-app.js`（复用 `atlas-screen.css`、`atlas-instruments.js`）。保留原三栏布局（左：场站/风速表/验证日均；中：功率曲线/仪表/图例；右：模型可信度/可携带推理/热力图；底部：逐小时风速或误差矩阵），任务切换、验证回放提前量、模拟实时起报、V7/V38/V33 推理返回曲线、全部提前量选择与提交上下文隔离均在同一黑色界面内。
- 视觉令牌：`#000` 画布、`#030508` 面板、`#38bdf8` 主强调色、`#10b981` 正常/实测色、`#f59e0b` 警告/对照色、等宽数字字体、大写字距 micro 标题、2px 小圆角、细线分隔。`atlas-full.css` 以 `body.atlas-full` 高优先级覆盖原版浅色 `base.css/app.css/desk.css/live.css/champion-inline.css` 中的背景、文字、表单、表格、弹窗、图表文本与内容面板；不修改独立原版包。
- 复用方式：WebStyle 直接加载原版功能脚本（`engine.js/ui.js/batch.js/records.js/workbench.js/windows.js/demo.js/live.js/app.js/import.js/safety.js/champion-inline.js`）和按需脚本（`validate15.js/month.js/lab.js`），不复制算法、模型权重或数据副本。`atlas-app.js` 只补充外壳时钟/徽章/帮助/全屏/刷新、显示脱敏、逐机别名搜索兼容，以及首屏加载时序修正。
- 响应式：在 1366×768、1093×614、911×512 三个等效视口下，12 项导航全部同一行或自动换行完整显示，无入口/控件横向截断、无页面横向溢出；所有可见元素无浅色背景残留。

## 2. 页面与操作映射清单

| # | 原版页面 / 入口 | WebStyle 位置 | 主要表单、筛选与操作 | 复用脚本 / 后端接口 | 回归验证 |
|---|---|---|---|---|---|
| 1 | 综合驾驶舱 `dashboard` | 导航“综合驾驶舱” | 历史/本机批次来源切换、预测对象/方案、逐点明细弹窗、CSV 导出、对照叠加、实测显隐、机组总览卡片、一键预测、自选时间与模型新建批次、本机记录刷新/详情/Excel、新样本试算入口、冠军面板 | `ui.js`、`records.js`、`workbench.js`、`batch.js`、`champion-inline.js`；`/api/registry`、`/api/result`、`/api/execute`、`/api/atlas` | 已实点：机组卡片进入功率预测、返回集群、`#quickRun` 保存批次、`#newRun` 创建日前批次、冠军面板可运行 |
| 2 | 功率预测 `forecast` | 导航“功率预测” | 超短期/日前切换、起报日期/小时、预测对象与方案、预测/实测/对照曲线、逐点明细弹窗、逐点 CSV、批次详情与快照、全场/单机 CSV、逐机卡片、冠军面板 | `ui.js`、`records.js`、`workbench.js`、`champion-inline.js`；`/api/result`、`/api/snapshot` | 已实点：日/超切换、明细 97 行/日、CSV 下载、逐机入口、固定与模拟实时推理 |
| 3 | 批次对比 `analysis` | 导航“批次对比” | 任务、开始/结束日期、模型版本筛选；1–4 批次勾选；比较对象与对齐方式；叠加曲线与悬停读数；同口径统计表；跳转批次；导出对比 Excel | `workbench.js`；`/api/registry`、`/api/result`、`/api/report` | 已实点：筛选 106 个超短期批次、勾选曲线渲染、日期筛选与清空、对比 Excel 下载 |
| 4 | 自动运行 `auto` | 导航“自动运行” | 模拟时钟起点、推进速度、超短期每刻钟、日前次日预测、R4 扩展模式、日前执行时间、驾驶舱跟随、保存并启动/暂停/立即重试/确认告警、状态卡、运行日志、查看最新曲线 | `live.js`；`/api/auto` | 已实点：4 张状态卡、启动后暂停按钮可用、暂停后启动按钮可用 |
| 5 | 广西考核 `gx` | 导航“广西考核” | 目标日、当月装机 MW、超短期/日前模式、限电及豁免修正文本、重新计算、指标卡、实测/预测曲线、逐点明细折叠表、月内记录点击切日、规则说明 | `live.js`；`/api/gx` | 已实点：修正输入使结果失效提示、重新计算、月内日期点击切换 |
| 6 | 双目标验证 `stage15` | 导航“双目标验证”（按需加载） | 复核窗口（原始/补值/跨月）、预测类型、比较对象、单价敏感性、指标卡、同点配对表、逐日柱状图、逐日分项折叠表、CSV 导出 | `validate15.js` + `results15.js` | 已实点：切换补值/日前/对照/单价并渲染 4 指标卡与图表、CSV 下载 |
| 7 | 整月验证 `month14` | 导航“整月验证”（按需加载） | 任务与实测口径切换、月度指标卡、同口径配对表、逐日图、逐日核查按钮打开机组明细弹窗、逐日 CSV 导出 | `month.js` + `nov14.js` | 已实点：切换日前/补值情景、逐日明细弹窗、CSV 下载 |
| 8 | 模型评估 `lab` | 导航“模型评估”（按需加载） | 任务、回测区间、候选版本、单价敏感性、同点配对/MAE/考核电量/月度变化/最大误差时段表、逐日 CSV 导出 | `lab.js` + `year13.js` | 已实点：切换超短期/验证期/候选/单价并渲染 3 张表、CSV 下载 |
| 9 | 风机管理 `units` | 导航“风机管理” | 机号搜索（支持显示别名 `机组08` 与原始机号 `F01`）、额定容量筛选、匹配数量/容量汇总、逐机预测表、查看预测跳转并选中目标 | `app.js` + `atlas-app.js` 别名搜索兼容；`/api/workspace` | 已实点：`机组0` 9 行、`机组08` 1 行、`F01` 1 行、5.27 MW 8 行、点击进入功率预测 |
| 10 | 数据管理 `data` | 导航“数据管理”（日前数据按需加载） | SCADA/GFS CSV 选择与导入、字段/示例说明弹窗、导入进度/质检报告/质检 CSV、库存与时间范围、刷新、示例时间、任务/日期/时刻、生成特征、下载模型输入 JSON、浏览器试算、生成预测并保存；历史数据目录月份/起止/缺测筛选、目录 CSV、打开回放 | `import.js`、`batch.js`、`app.js`；`/api/inventory`、`/api/ingest`、`/api/features`、`/api/execute` | 已实点：合成 SCADA+GFS 两文件导入成功并出报告/质检 CSV、目录筛选、生成日前/超短期特征、下载 JSON、浏览器试算、保存预测打开新批次 |
| 11 | 模型管理 `models` | 导航“模型管理” | 浏览器回放/临时试用模型表、历史对照、导入与对比、导出当前包、离线候选校验/评分/试用、恢复内置版；独立预测引擎登记 `.wdmodel`/导出/设为默认；包根目录附带原版外置 `候选模型/` 4 个 R2/R3 文件（不自动登记、不改默认） | `app.js`、`ui.js`、`records.js`；`/api/registry`、`/api/register`、`/api/activate`、`/api/package` | 已实点：切换日前模型、导出 ET-1 JSON、改版本导入评分并应用 `test-02`；6 个内置 + 4 个外置候选登记后 10 条、逐个导出与原件一致、切换候选并恢复默认 `ET-1`/`XGB-B`；OriginalStyle 共享注册表同显 10 条 |
| 12 | 系统设置 `settings` | 导航“系统设置” | 主题/启动任务/默认叠加对照保存；立即备份、备份列表、还原（弹窗确认并先自动备份）、备份并退出（弹窗确认）；用户手册/示例流程/本机环境说明 | `app.js`、`safety.js`；`/api/settings`、`/api/backup`、`/api/restore`、`/api/shutdown` | 已实点：偏好保存且保持黑航电视觉、两次备份列表刷新、还原后重载、退出后本机服务停止（exit 0） |
| 13 | 冠军模型增强面板 | 驾驶舱/功率预测内 `#championInline` 原位面板 | 超短期/日前/中期任务；主力/基线/对照/后备算法选择；历史达标频率、独立校准依据、推荐前向差值、阈值、验证输入/实时采集区分；V7 固定验证与 2025-10-21 12:00 模拟实时起报切换；可携带推理曲线与全部已输出提前量选择（V7 24 档、V33 D+1～D+7、默认 60 分钟/D+4，切换复用同一结果）；模拟单次起报保留 24 步；电量按后端显式步长 `step_hours/step_minutes` 计算，缺失/未知显示—；状态与“导出时验证最大差”（缺值显示—） | `champion-inline.js`、`champion_runtime.py`、`winddesk_extension.py`；`/api/atlas` (`champions/champion_infer/champion_job`) | 已实点：V7 固定 34,560 点（24 档默认 60→70 复用，0.0007 kW，电量 305.5→305.6 MWh）、V7 模拟实时 240 点/24 步（0.0004 kW，电量 56.3 MWh）、V38 1,440 点（0.0061 kW，68.3 MWh）、V33 10,080 点（D+1～D+7 默认 4→1 复用，0.0317 kW，67.5→81.3 MWh）；常量 10 分钟/1 小时/缺步长三视图分别显示 6.7/40.0/— MWh；两版缺失参考值均显示 — 非 0 |
| 14 | 帮助与使用说明 | 顶栏“使用说明”按钮、弹窗 | 三步评审流程、驾驶舱/快速预测/冠军面板/自动运行/双目标/整月/评估/风机/数据/模型/设置/数据边界说明；`manual.html`、`examples.html` 文档入口 | `atlas-app.js`；静态文档 | 已实点：弹窗打开、关键章节齐备、无旧“原版独立入口”依赖；演示工作区 DOM 文本已脱敏 |
| 15 | 全局弹窗 / 进度 / 告警 | `#modal`、`#progressBox`、`#liveFlag`、`#alert` | 通用模态弹窗、预测分阶段进度、自动运行告警条、顶部提示；演示站名/机号/坐标显示脱敏 | `ui.js`/`app.js`/`records.js`/`live.js` + `atlas-app.js` | 已实点：各弹窗关闭正常、进度/告警/提示可用、DOM 无真实站名/机号/坐标 |
| 16 | 原风迹航电三栏预测主视图 `atlas-cockpit.html` | `/atlas.html` 顶栏“航电三栏主视图”；顶部“完整功能 12 模块 ↗”返回 | 日前/超短期/中期七日任务、验证回放日期/提前量（V7 10–240 分钟、V33 D+1～D+7）、模式切换、风速/误差热力图、三栏仪表与模型/可信度、可携带推理曲线及全部已输出提前量选择、模拟单次起报 24 步、电量按后端显式步长（V7 1/6h、小时均值 1h、缺失—）、导出时验证最大差标签与脱敏 | `atlas-cockpit-app.js`、`atlas-instruments.js`、`atlas-screen.css`；`/api/atlas`（`replay/champions/champion_infer/champion_job`）、`/api/workspace` | 已实点：黑色三栏布局 1366×768/1093×614/911×512 无横向溢出、验证回放 `168` 色块热力图悬停读数、超短期 60→70 分钟与 V33 D+4→D+2 回放刷新曲线；V7 固定 24 档 60→70 复用结果（0.0007 kW，305.5→305.6 MWh）、V7 模拟实时 24 步（0.0004 kW，56.3 MWh）、V38 1440 点（0.0061 kW，68.3 MWh）、V33 7 档 D+4→D+1 复用结果（0.0317 kW，67.5→81.3 MWh）；提交中途切日前不串结果、切回超短期恢复；两视口/主视口均脱敏无报错 |

## 3. WebStyle 专属适配与修正

- **移除旧跳转依赖**：删除 `atlas.html` 中 `/index.html#dashboard` 的“原版独立入口 ↗”链接及相关样式；WebStyle 功能不依赖旧蓝白界面。
- **原风迹航电三栏主视图恢复**：保留现有 12 模块完整页的同时，将原 `ui-atlas` 三栏预测视图恢复为独立可达主视图 `atlas-cockpit.html`（顶栏入口 `waCockpit`，与 `/atlas.html` 双向切换），复用原版黑色航电 `atlas-screen.css`、`atlas-instruments.js` 的仪表、风速时钟与热力图；`atlas-cockpit-app.js` 补齐 V7/V38/V33 `series_by_lead` 曲线、全部提前量下拉复用、模拟单次起报 24 步、导出时验证最大差口径与 `task+model+date+fixed/live` 提交上下文隔离，切换任务/日期不会串结果。
- **显示脱敏（脏节点处理）**：`champion-inline.js` 统一负责显示遮罩（真实站名→示范风电场、主要机号→机组01…、坐标→已隐藏），仅在 `demo=true` 工作区生效，不改数据库、API 或内部台账。`MutationObserver` 只处理新增子树、变更文本节点与相关属性，预编译机号匹配模式；`atlas-app.js` 不再做整页扫描或重复遮罩，时钟每秒只更新两个文本节点，不触发全页遍历。
- **请求序号与错误隔离**：`records.js` 为批次读取保留 `requestNo` 序号、为注册表刷新增加 `registryNo` 并忽略过期请求的错误回写；`ui.js` 的 `mode()` 增加 `modeNo` 序号，避免慢任务加载覆盖后选任务；`app.js` 的按需脚本加载失败只在仍停留对应页面时提示。
- **逐机搜索别名兼容**：原版 `showUnits()` 只按内部机号 `F01` 过滤，导致演示脱敏后按界面显示的 `机组08` 搜索为 0 行。`atlas-app.js` 提供 `webstyleShowUnits` 同时匹配显示别名与原始机号，并保持容量筛选、预测/实测表与跳转功能不变。
- **数据管理昨日试算时序修正**：原版 `import.js` 调用 `mode(task)` 后立即执行浏览器试算，异步任务切换未完成时会按旧任务校验并报“任务或北京时间错误”。`atlas-app.js` 包装 `mode`/`showBatch`，对 `#rawGraph` 试算等待任务切换完成后再校验（失败仍在弹窗内显示），不修改原版 `import.js` 文件。
- **原有明暗主题设置**：仍可保存主题偏好，但 WebStyle 始终呈现统一黑色航电视觉，不切回浅色。
- **可携带推理曲线与提前量复用**：`winddesk_extension.py` 一次解析便携推理 CSV，同时返回默认曲线、`series_by_lead` 全部已输出提前量、默认提前量与模拟单次起报步数；固定验证下超短期可选 10–240 分钟全部 24 档（默认 60），中期可选 D+1～D+7（默认 4），切换只重绘曲线且不重新提交任务；V7 模拟单次起报保留 24 步完整曲线，不按提前量拆分。`champion-inline.js` 在 OriginalStyle 与 WebStyle 两版共同提供下拉选择、曲线、峰值/电量与点数。
- **导出时验证最大差口径**：曲线结果中的最大差来自导出制品 `validation_reference`（`comparison_source=export_validation_reference`），两版界面统一标注“导出时验证最大差”，并注明不是本次独立实测；缺值用 `fmt` 的 null/undefined/空串保护显示“—”，绝不显示为 0。
- **电量步长口径统一（EnergyFix）**：`winddesk_extension._curve_step_metadata` 与 `champion_runtime._curve_step_metadata` 为每条曲线显式输出 `step_minutes`/`step_hours`：V7 固定/模拟单次起报每点 10 分钟（1/6 h，与提前量无关）、日前/中期 `hourly_mean` 每点 1 h；两版 `champion-inline.js` 与 `atlas-cockpit-app.js` 用同一 `step_hours`→`step_minutes` 规则积分，缺失/未知/非正步长返回 null 并显示“— MWh”，绝不回退按 0.25 h 误报；原生 WindDesk `ui.js` 的 15 分钟预测保持 `×0.25 h`。后端中期/日前曲线改用 `lead_days`/`lead_unit=day`，不再写入错误的 `lead_minutes`；界面按分钟/提前日（D+0～D+7）显示。修复后实际包默认 60 分钟 V7 为 305.5 MWh（70 分钟 305.6）、模拟实时 24 步 56.3、V38 68.3、V33 D+4 67.5/D+1 81.3。
- **冠军面板提交上下文隔离**：`champion-inline.js` 以 `task + model + target_day + fixed/live` 作为上下文键保存提交、轮询、结果与错误；每个提交捕获自己的任务/模型/日期/job_id，轮询校验返回的 `job_id`，只把结果写入提交时的上下文，切换任务、日期或模型时不会把结果展示到另一上下文，切换回原上下文仍可看到结果。
- **统一客户端三入口与原地换肤**：`atlas.html` 是唯一完整功能页面，同时容纳经典蓝白 DOM（`#classicAside`/`#classicHeader`）与风迹黑色完整 12 模块 DOM；`winddesk-client.js` 通过切换 `body.ui-classic` / `body.atlas-full`、启停 `atlas-screen.css` / `atlas-full.css` 与移动同一个 `#nav` 节点完成原地换肤，不重载页面、不重新初始化共享功能脚本（当前页面 hash、任务、日期/小时、预测对象/方案、批次、冠军面板提交/结果均保留）。`unified.css` 负责两套 chrome 显隐与三处顶栏“风迹航电 / WindDesk 经典”紧凑切换；`atlas-cockpit.html` 在统一客户端中作为同源保活 iframe（`#cockpitFrame`）按需加载，切走仅隐藏，iframe 内任务/日期/推理结果保留；三栏顶栏切换通过 `postMessage` 与父页通信。`
- **跨端口持久界面偏好**：`deploy/winddesk/server.py` 新增 `/api/ui-preference` GET/POST，将 `{ui: atlas|classic, atlas_view: console|cockpit}` 原子写入 `DB.parent/ui_preference.json`；`WindDesk-Atlas-History`（演示）与 `WindDesk-Atlas`（本机工作区）天然隔离。初次读取缺失/非法文件返回默认 `atlas/console`；随机端口重启后仍读取同一工作区偏好；`localStorage` 仅在 `file:` 离线预览作为回退，不作为本地服务主存储。
- **体积优化与离线保持**：统一包只保留一份共享功能脚本/页面（`index.html` 为极小重定向，删除未使用的旧 `atlas.js/atlas.css`），演示种子 `demo12.seed` 改为 zstd 压缩 `demo12.seed.zst`（首次演示启动流式解压，内容字节不变），嵌入式 sidecar payload 压缩级别由 2 提升到 9；界面与后端均保留全部 6+4 模型、V7/V38/V33 可携带推理、三栏热力图/回放/EnergyFix 电量步长与全部既有功能。

## 4. 自动化回归

### 4.1 静态契约测试

`tests/test_winddesk_ui_variants.py`：

- 校验 OriginalStyle 与 WebStyle 共用后端/模型/脱敏脚本，原版原有结构不变。
- 校验 WebStyle 加载 `atlas-full.css`、`atlas-screen.css`、`atlas-instruments.js`、全部功能脚本与 12 页面/关键弹窗 ID；断言不再包含 `/index.html#` 或“原版独立入口”，并校验 `atlas.html` 的 `waCockpit` 入口、`atlas-cockpit.html` 原三栏结构及 `atlas-cockpit-app.js` 曲线/提前量/任务隔离逻辑。
- 校验黑色航电令牌、显示脱敏常量、逐机别名搜索兼容、打包脚本包含 `atlas-full.css` 与两个独立入口。
- 校验 `scripts/verify_winddesk_webstyle.py` 自包含（不跨脚本 import）与映射清单文档覆盖范围。
- 保留 `ultra-data.js` 二进制拆分幂等测试。

### 4.2 端到端回归脚本

`scripts/verify_winddesk_webstyle.py` 使用隔离临时工作区启动打包候选 sidecar（Linux Chromium/Playwright 等效环境），输出 `runs/winddesk15/bench/webstyle_full_verify.json` 与 `runs/winddesk15/screenshots/webstyle-full-*.png`（脱敏截图，不提交仓库）：

- 三视口 `1366×768 / 1093×614 / 911×512` 遍历 12 个导航入口：标题、选中态、12 项导航全部可见且不截断、可见控件不越界、无横向溢出、无浅色背景、无控制台错误/页面错误/失败请求/HTTP≥400、正文无真实站名/机号/坐标。
- 实际操作：帮助弹窗、机组卡片跳转/返回、一键预测、自选时间新建日前批次、历史回放、逐点明细、CSV、对照、新样本试算 JSON 下载/上传/结果/CSV、批次对比与 Excel、自动运行启动/暂停、广西考核修正/计算/月内切日、双目标/整月/模型评估筛选/弹窗/CSV、逐机搜索/容量/跳转、数据导入（临时合成 SCADA+GFS）/质检 CSV/库存刷新/特征生成/下载/浏览器试算/保存预测、模型包导出/修改版本导入/评分/应用/注册表、冠军 V7 固定与模拟实时/V38/V33 推理、设置保存/备份/还原/退出关闭服务。
- 真实 JS 竞态回归（同一脚本的 `race_regressions`）：延迟响应 90 ms 的旧批次不得覆盖 5 ms 的新选择，旧请求失败不得覆盖新结果提示；慢 `mode(false)` 80 ms 不得覆盖快 `mode(true)` 15 ms；V7 提交后切日前/切固定日、V38 提交后切基线模型均不串结果，切回原上下文可恢复；2.3 秒时钟 tick 期间遮罩不新建全页 TreeWalker（记录 `walks=0`，页面约 960 个元素），动态插入含真实站名/机号的节点仍被正确遮罩。
- 2026-12-20 本次实跑结果：`passed=true`，三个视口全部页面通过，11 个下载文件有效，推理导出时验证最大差 V7 固定 `0.0007 kW`、V7 模拟实时 `0.0004 kW`、V38 `0.0061 kW`、V33 `0.0317 kW`；V7 固定 24 档默认 60→70、V33 7 档默认 4→1 切换均更新曲线且未重跑推理；模拟单次起报保留 24 步；控制台错误 0、失败请求 0、HTTP≥400 0；`race_regressions` 的 `record_race / mode_race / champion_cross_task / champion_cross_date / champion_cross_model / missing_diff / dirty_mask / original_style` 全部通过，两版缺失参考值均显示“导出时验证最大差 —”。
- 原风迹航电三栏主视图回归（`cockpit_view`，同一脚本）：从 `/atlas.html` 点击“航电三栏主视图”进入 `/atlas-cockpit.html`，确认黑底三栏并排布局、验证回放热力图 `168` 个色块及悬停读数（1366×768）、宽高 1093×614/911×512 无横向溢出且脱敏无报错；超短期回放 60→70 分钟、V33 回放 D+4→D+2 刷新曲线；固定 V7 24 个提前量默认 60、切换 70 重绘且 `champion_infer` 请求数不变，模拟实时保留 24 步且无拆分下拉；V38 1,440 点/V33 7 档 D+4→D+1 复用结果；超短期推理提交后立即切日前，延迟返回的超短期任务不污染日前面板，切回超短期后恢复曲线。
- 电量自动回归（`constant_power_energy` + `champion`/`cockpit_view`）：在三栏主视图与 WebStyle/OriginalStyle 两版分别注入恒功率 10 MW×4 点，显式 10 分钟步长应显示 `6.7 MWh`、1 小时步长 `40.0 MWh`、缺失/未知步长 `— MWh`；对实际候选包 V7 固定/模拟实时、V38、V33 曲线从捕获的 `champion_job` 取得 `series`/`series_by_lead` 及显式步长，校验 UI 电量与后端积分一致：V7 固定 305.5/切 70 后 305.6 MWh、V7 模拟实时 56.3 MWh、V38 68.3 MWh、V33 D+4 67.5/切 D+1 后 81.3 MWh；另校验 V33 `lead_days=4` 且无 `lead_minutes`、`lead_unit=day`，V38 提前日 D+0 单位。
- 统一客户端回归（`unified_client_suite`）：三入口互切（WebStyle `#waUiSwitch`、经典 `#classicUiSwitch`、三栏 `#cockpitUiSwitch`）与风迹内部完整功能↔三栏切换均不导航重载（哨兵变量保持、URL 仍在 `/atlas.html`）；经典↔风迹切换保留当前 `#forecast` 页面、日前任务、日期/对象/方案/显隐输入与已保存本机批次；延迟 `champion_job` 350 ms 期间切经典，推理只在经典界面完成一次、切回风迹结果仍在且 `champion_infer` 请求数保持 1；三栏内 V7 推理结果在切经典再返回后保持不变；独立临时工作区跨 4 个随机端口重启验证 `atlas→classic→atlas/cockpit` 记忆，首次默认 `atlas/console`，演示偏好 `atlas/cockpit` 与本机工作区 `classic/console` 隔离且各自 `ui_preference.json` 存在；三视口 `1366×768/1093×614/911×512` 对风迹与经典两套皮肤遍历 12 页均通过布局/无横向溢出/无控件截断/脱敏校验，并保存 `unified-classic-*.png`、`unified-cockpit-1366x768.png` 等截图。

复现命令：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --offline --with playwright \
  python scripts/verify_winddesk_webstyle.py \
  --candidate runs/winddesk15/champion_package/champion_candidate
```

## 5. 已知边界与未验证项

- **平台**：所有检查为 Linux Chromium/Playwright 等效验证；Windows 包由 Linux 交叉构建的 PE GUI，**未在 Windows 真机/WebView2 启动验收，未签名**，也未对 Windows 100%/125%/150% 系统缩放做真机复核（仅以 1366×768、1093×614、911×512 视口模拟）。
- **数据与算法边界**：仅 validation；`test_unlocked=false`，未读取测试集；V38/V33 可携带制品当前仅覆盖固定验证目标日 2026-04-19（V33 含 D+1～D+7），V7 模拟实时起报为验证窗内 2025-10-21 12:00 历史逐机 SCADA+NWP 因果切片，**未接入生产实时 SCADA 或真实新日期特征切片，未生成 ONNX**。
- 原生 10 分钟研究代理口径不等同正式 15 分钟场站考核；`official_site_accuracy` 保持 `null`。
- 原版历史归档数据包（`results15.js`/`nov14.js`/`year13.js` 等）为固定历史快照；回归只验证交互和渲染成功，不重新训练或改写冻结结果。
- 旧双包与历史包全部保留不覆盖（`WindDesk-Tauri-OriginalStyle-win-x64-Models/EnergyFix.zip`、`WindDesk-Tauri-WebStyle-win-x64-Models/Cockpit/EnergyFix.zip` 等）；本轮统一客户端生成单一交付包 `WindDesk-Tauri-Unified-win-x64.zip`，具体大小、SHA-256 与 `SOURCE_COMMIT` 以 `runs/winddesk15/champion_package/package-report.json`、`docs/部署与工程/WindDesk统一客户端与打包优化.md` 与最终汇报为准。
- 本地 `winddesk_extension.py` 回放缓存（f8801a5 已落地，本次补失效/上限测试）：实测冷解析 ultra.json 约 `21.64 ms`，热身 2 次后 30 次超短期 60 min `dispatch` 中位 `0.0137 ms`（均值 `0.0143 ms`，最大 `0.0233 ms`）；文件 stat 变化会失效重读，LRU 最多 4 个文件。
- Rust Tauri 外壳 `deploy/winddesk/tauri/src/sidecar.rs` + `main.rs`：sidecar 首行读取改为线程+通道 `recv_timeout`，默认 15 s（`WINDDESK_STARTUP_TIMEOUT_MS`，限幅 0.5–120 s）；超时、无回环地址、地址解析失败、窗口构建失败均 kill+wait 子进程并清理，退出事件仍清理；`rustc --test sidecar.rs` 2 项通过（120 ms 超时测试 <2 s 并回收子进程），Windows x64 交叉构建成功。
