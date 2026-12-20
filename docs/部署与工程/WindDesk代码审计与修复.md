# WindDesk 1.5 原版代码审计与修复（2026-12-20）

本轮独立复核原版发行代码 `runs/winddesk15/original/`（与源码 ZIP 的 `WindDesk-Flagship` 应用层文件一致，差异仅在权重、演示库、校准/偏差参数、报表模板和生成式网页数据），并核对这些缺陷是否沿用至当前统一客户端 `deploy/winddesk/` 与打包流程。原版发行包与旧交付 ZIP 均保持不动；原版修复源码集中在 `deploy/winddesk/backend/`，打包时覆盖到运行目录。

## 1. 已确认并修复的真实缺陷

| # | 原版位置 | 问题与影响 | 修复 | 验证 |
|---|---|---|---|---|
| 1 | `runs.py:90-114`（`observations` SQL 第 97 行） | 实测对齐未过滤 `obs.bad=1` 异常记录。导入时已把越界功率/风速、转速异常、缺测等标记为 `bad`，且推断输入会拒绝这些记录，但评测/实测曲线仍把异常值当真值，可使单日准确率失真。 | 实际值查询加 `(bad IS NULL OR bad=0)`；负功率等合法值仍保留。 | `tests/test_winddesk_original_audit.py::test_observations_ignore_rows_flagged_bad`；演示库 bad=0 数值不变。 |
| 2 | `ingest.py:35-48`（`parse_csv`） | 只用前 64 KiB 判定 UTF-8，遇到 UTF-8 截断或 ASCII 表头 + GB18030 正文时错误回退 UTF-8，随后 `read_csv` 抛解码异常。 | 对完整字节做 UTF-8 解码判定，失败才用 GB18030；日期列混合时区和对象类型也转为明确 `ValueError`。 | `test_ingest_detects_gb18030_body_even_when_header_is_ascii`。 |
| 3 | `recovery.py:84-93`（`begin`）与 `75-82`（`restore`） | `begin` 在数据库检查/恢复前就创建 `running` 标记；损坏库且无有效备份时启动失败，却留下“上次未正常退出”假标记并保持文件锁句柄。`restore` 复制后未复检数据库。 | `begin` 成功后才写标记，失败时关闭锁句柄并保留原标记语义；`restore` 复制后运行 `check`，失败自动回滚到还原前快照。 | `test_recovery_failed_begin_releases_lock_and_does_not_leave_running_marker`、`test_recovery_valid_begin_keeps_prior_unclean_exit_notice`。 |
| 4 | `automation.py:160-169`（`loop`） | 调度线程异常时在 `self.lock` 外修改 `self.s`（与 HTTP 状态读取竞争），且告警只写内存不落库，重启丢失。 | 统一在锁内记录异常并写入 `automation` 状态；`load` 重新载入时提交建表并重置扫描缓存。 | `test_automation_error_is_persisted_with_lock_and_state_reload_resets_scan`。 |
| 5 | `web/import.js:94,102` + `web/records.js:108,133`（增强层原逻辑） | “数据管理→生成特征→生成预测并保存”始终用非扩展特征预览；选中/默认模型为 GX-ultra-R4/R5 时运行端 `extended=True` 会多出 `met14`，输入摘要必然不一致，报“输入已发生变化，请重新生成特征”。 | `/api/features` 支持可选模型 `hash`，按所选模型是否包含融合参数决定 `extended`；保存时若在弹窗中改选扩展模型，重新按该模型生成匹配的输入摘要；`runs.features_for` 统一服务端/测试入口。 | `test_r4_extended_preview_hash_matches_execution_with_demo_fixture`（演示库实跑 R4）。 |
| 6 | 原版 `Launcher.cs:28` | 内嵌 Python 运行时仍解压到旧 `%LOCALAPPDATA%\WindDesk\runtime-<hash>`；虽未碰旧 `workspace.sqlite3`，但会在旧版目录内持续写入大量运行时文件，与“旧库隔离”声明不完全一致。 | 改为 `%LOCALAPPDATA%\WindDesk-Atlas\runtime-<hash>`，旧版 `WindDesk` 目录不再被增强版写入。 | 静态契约测试；Tauri 壳仍从同目录发现 sidecar。 |
| 7 | `web/index.html:46`、`web/demo.js:37`、`web/manual.html:27,44,50`、`web/examples.html:5,9,29` | 增强版界面/手册仍提示把备份复制到旧版 `%LOCALAPPDATA%\WindDesk\backups`，演示备份提示 `WindDesk-History-1.5`，手册还要求双击不存在的 `启动历史示例.cmd`/`WindDesk.exe`。会引导用户备份错目录或复刻旧路径。 | 统一为 `WindDesk-Atlas\backups` / `WindDesk-Atlas-History\backups`、`启动 WindDesk.cmd`、`启动 WindDesk（本机工作区）.cmd`，并明确旧目录保持不动。 | 静态契约测试 + 端到端页面回归。 |
| 8 | 增强层 `deploy/winddesk/ui-atlas/atlas-cockpit-app.js:153-242` | 三栏主视图时钟每秒 `innerHTML` 重写，叠加 `MutationObserver` 每次触发整页 `TreeWalker` 遮罩，且 `maskText` 每节点重新编译正则；空闲时每秒整页扫描，标签页长期运行浪费 CPU。 | 时钟只更新缓存文本节点；遮罩改脏节点处理（新增子树/文本/属性），预编译机号正则，仅首次全页扫描。 | 端到端回归 `cockpit_suite` 的 `dirty_mask`：2.3 s 时钟窗口内 `createTreeWalker` 不触发，动态插入敏感文本被遮罩。 |
| 9 | `server.py`（增强层）`/api/ui-preference` 与前端设置/偏好 POST | 偏好 POST 在全局上传锁之前执行，固定临时文件供并发写，多标签页/快速操作并发时可能互相覆盖；`winddesk-client.js`、`atlas-cockpit-app.js` 与 `app.js` 的若干 POST 未消费响应体，页面随即跳转/还原时 Chromium 会留下 `net::ERR_ABORTED` 挂起请求。 | 服务端写入纳入 `UPLOAD` 串行，原子临时文件替换仍保留；这些请求显式消费响应文本后结束。 | 端到端跨端口重启偏好回归 + 全流程 Chromium 控制台/失败请求为 0。 |
| 10 | `server.py`（增强层）JSON `reply` 缓存头 | API JSON 响应仅为 `Cache-Control: no-cache` 且无校验器，快速状态切换时存在被中间层/浏览器复用的风险，注册表可能返回旧默认值。 | 所有 JSON API 响应改为 `Cache-Control: no-store`；共享 `engineAPI` 的 GET 请求加 `cache:'no-store'`。 | 策略断言测试 + 端到端回归。 |
| 11 | `verify_winddesk_webstyle.py` 的模型切换等待 | `page.wait_for_function` 回调返回 `fetch(...).then(...)` Promise，Playwright 会把 Promise 对象视为真值立即返回；模型默认切换测试实际未等待激活完成，导致“恢复默认”在并发激活期间偶发误报（最终读到 GX-ultra-R3）。 | 新增 `wait_registry_active` 通过 HTTP 轮询真实注册表状态；保留两次切换后的最终断言。 | 修正后模型 6+4 登记/导出/切换/恢复端到端通过；3 轮连续切换实测一致。 |

## 2. 体积、首次落盘与启动优化

- **模型无损增量存储**：核对原版六个内置模型，`ultra14/ultra15` 的树权重与 `ultra.wdmodel` 逐字节相同，仅多 `fusion` 参数和版本清单；`day14/day15` 同理。打包时把派生文件改为约 0.6–1.1 KB 的 `winddesk-model-delta-1` 引用，`runs.py` 在运行、导出、恢复时重建完整模型包并校验原始 SHA-256；数据库也只保存紧凑引用，演示库首次启动不再写入约 26 MB 重复权重。`/api/package` 导出的完整对象与原始 `.wdmodel` 逐键一致。
- **浏览器模型脚本按需生成**：原 `web/ultra-model.js` / `day-model.js` 与对应 `.wdmodel` 的 `models` 段内容重复。包内不再存放两份大脚本，`server.py` 从基础模型文件切片生成等价 JS（带 ETag/304），首次页面加载校验一致；`build_exe` 不再装入旧静态文件。
- **载荷清理**：嵌入式 Python 站点包不再装入 `.pyi` 类型桩；继续保留 `demo12.seed.zst`（首次演示启动流式解压）、Python 3.14 + numpy/pandas、离线回放与全部 6+4 模型、V7/V38/V33 制品。
- **启动缓存**：`runs.load_model` 按内容哈希缓存已校验模型（LRU 4），避免每次预测重复解析/校验 12 MB 模型；`ingest`/`features` 的校准与偏差表改为首次使用时加载，缩短冷启动模块导入。
- **实测（Linux x64 模拟，Windows 真机未测）**：新候选 sidecar 冷启动到 `/api/workspace` 就绪约 **0.26 s**（优化前同机约 0.73 s）；演示库首次启动后仅增加约 61 KB（原会增加约 26 MB）。最终包大小、解压总字节与 SHA-256 记录在本地审计报告与 `package-report.json`。

## 3. 边界与未覆盖风险

- 仅使用合成数据、本地演示库与既有 validation 验证；`test_unlocked=false`，未读取测试集，`official_site_accuracy=null`。
- 未改动既有模型权重、默认算法（XGB-B / ET-1 / R4 / R5 清单与摘要一致）、广西考核公式、预测时间因果与 10/15 分钟转换口径。
- 仍存在两项已知口径差异，本轮未擅自改动业务定义，建议原作者确认：原版 `runs.observations` 对日前与超短期采用不同 10→15 分钟聚合（日前模型训练口径 vs 超短期梯形积分口径）；`features.ultra_features` 对 >51 小时扩展时效沿用最后一档订正系数（原版手册已明确记录此行为）。另外 `obs.bad` 过滤后极端异常实测在界面显示为缺测，属预期。
- Windows 真机/WebView2 启动、C# Launcher 重新编译后的实际解压验证、Windows 缩放与未签名提示未在本机验证；仅完成 Linux 交叉构建、内嵌载荷哈希/清单校验与 extracted sidecar Linux 回归。
