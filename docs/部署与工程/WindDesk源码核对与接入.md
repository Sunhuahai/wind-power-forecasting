# WindDesk 1.5 源码核对与风迹算法接入

2026-12-19 用同一用户提供的源码 ZIP 和 Windows x64 发布 ZIP 复核。应用层 33 个源码及静态文件一致。源码附件省略了六个模型、历史示例库、校准与偏差参数、模板、生成的网页数据，构建时从配套发布包恢复，均不提交仓库。

## 与本项目有关的现场信息

| 项目 | 核对结果 | 证据与使用边界 |
|---|---|---|
| 额定功率 | F08、F12 各 5,000 kW，其余八台各 5,270 kW，共 52,160 kW | 原版 predictor.py 的 UNITS、signals.py 的 RATED_KW、server.py 初始化逻辑和示例台账一致。本项目 turbine_ratings.py 数值已一致，未知机组继续按众数补并标记。 |
| 集群直接预测上限 | 51.27 MW，比额定合计低 0.89 MW | predictor.py 的 manifest 和 Model.run 对超短期直接预测截断。源码未证明这是调度限额，不能替代装机容量、正式考核容量或实际限电标签。 |
| 疑似限电 | signals.py 结合横向偏差、经验曲线、平台、变桨和状态，权重分别为 0.30、0.30、0.20、0.10、0.10 | 全场偏离阈值 60%，平台窗口 6 个 15 分钟点。只可作对照，原始清洗脚本统一 5270 kW 的历史假设不沿用。 |
| 日前气象 | features.py 要求 25 个整点覆盖目标日及次日零点，起报时间早于前日 09:00 | wx 缺少可核验的实际接收时间。风迹采用前日北京时间 02:00 起报的 GFS 18Z，前日 08:45 前收到，24 个整点。不能直接把原版 wx 当作已及时收到。 |
| 时间粒度 | 原版超短期未来 16 个 15 分钟点，日前 96 点 | 风迹日前输出 24 个小时均值。回放将原生 10 分钟结果聚合到小时，未用插值伪造原生 15 分钟精度。 |

## 操作与复现

项目根目录运行以下命令，需要本机训练、验证数据、气象缓存和可用的次日完整批次。目标目录须为新目录。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/build_winddesk_extension.py \
  "/path/to/WindDesk-1.5-源码.zip" runs/winddesk-build --windows-zip "/path/to/WindDesk-1.5-win-x64.zip"
```

Windows 上用 64 位 CPython 3.14 安装生成目录的 requirements.txt，运行 server.py --demo，或按照原版 tests/build_exe.py 使用 .NET Framework 编译器生成 EXE。包内示例只在本机使用。切勿将带历史数据库、模型、真实气象及场站信息的内部构建发到公开网站。技术源码交付与内部测试程序分开。

- 在「风迹算法」可选风速梯度树或风速样条曲线，导入现有采集程序 output/目标日/request.json。只读入文件，用户须确保来源可信。内置批次固定，重新运行不会自动联网下载。两套模型均计算，手动选择主曲线，可导出小时 CSV。推荐只看起报日之前的 30 个相似日，可信度是训练期时间折上按分歧分组的历史代理达标频率。
- POST /api/atlas 由原版回环服务校验 Origin 后转发，单独保存到工作区 wind-atlas.sqlite3，独立于原版批次、自动调度、备份及考核。新工作区分别为 WindDesk-Atlas 和 WindDesk-Atlas-History，未迁移旧用户数据。
- 三任务验证回放采用 dashboard.RUNS 指定的同任务共同完整验证日，超短期 24 个提前量、日前 D+1、中期 D+1 至 D+7。回放不带在线推理权重。新增超短期和中期实时推理仍需匹配的实时机组历史、多源气象、训练产物、特征构造和运行依赖。原版 XGB-B 与 ET-1 可照常运行。

## 实测边界

原版与扩展版均以独立工作区在 Linux 启动 Python 服务，只在外部启动器用文件锁兼容 Windows msvcrt。2024-10-01 06:00 超短期首点 37.151828125 MW，当日日前首点 23.404532265625 MW。两批输入摘要和保存的完整输出逐项相同，重复计算去重。原版气象示例截至 2024-12-13，早于我方模型训练截止日 2025-10-18，不用于评价我方精度。

2026-12-20 示例使用采集账本对应的 GFS 输入。梯度树、样条日发电量分别为 465.181 和 480.634 MWh，两条曲线共 48 个值与同批网页快照的最大绝对差为 0 MW。该检查不表示预测误差为零。未评估测试集，正式并网点准确率仍为空。Windows 构建仅做交叉编译和嵌入文件校验，Windows 真机启动待验。

跨平台 Rust 配套客户端（自动滚动气象、超短期实测跟随、中期与分平台打包）见 `WindAtlas跨平台客户端.md`。


## 2026-12-20 外置候选模型与旧库隔离

- 原版发布包外置 `候选模型/` 的四个原始 `.wdmodel`（`day-R3.wdmodel`、`ET-Local-R2.wdmodel`、`ultra-R3.wdmodel`、`XGB-Residual-R2.wdmodel`）已从原版附件仅提取到本地忽略目录 `runs/winddesk15/original/候选模型/`，不提交 git；重新打包时原样放入两版 Windows 包根目录 `候选模型/`，不嵌入 sidecar、不自动登记、不改变内置 6 个模型与默认值（超短期 `XGB-B`、日前 `ET-1`）。6+4 结构兼容、登记/导出/切换与恢复默认已回归。
- 旧版数据库为 `%LOCALAPPDATA%\WindDesk\workspace.sqlite3`（历史示例 `%LOCALAPPDATA%\WindDesk-History-1.5\workspace.sqlite3`），增强版固定使用 `%LOCALAPPDATA%\WindDesk-Atlas\workspace.sqlite3`（历史示例 `%LOCALAPPDATA%\WindDesk-Atlas-History\workspace.sqlite3`），程序不会自动读写或迁移旧库。手动迁移前须退出新旧程序并备份旧库，再把旧 `workspace.sqlite3` 复制到对应 `WindDesk-Atlas` / `WindDesk-Atlas-History` 目录，不要同时运行新旧两版写入同一工作区。


## 2026-12-20 原风迹航电三栏主视图恢复

- WebStyle 保持 `/atlas.html` 的 12 个完整功能模块不变，同时新增独立可达的黑色航电三栏预测主视图 `/atlas-cockpit.html`（`deploy/winddesk/ui-atlas/atlas-cockpit.html`、`atlas-cockpit-app.js`），顶栏“航电三栏主视图”与三栏页“完整功能 12 模块 ↗”在同一黑色界面双向切换，不跳回蓝白界面。三栏页支持验证回放/提前量、热力图、V7/V38/V33 可携带推理曲线与全部已输出提前量复用、模拟单次起报 24 步和提交上下文隔离。
- 回归已验证 V7 固定 24 档、V7 模拟实时 24 步、V38 与 V33 7 档曲线、验证回放 168 色块热力图、响应式与任务隔离；新 WebStyle Windows 包命名为 `WindDesk-Tauri-WebStyle-win-x64-Cockpit.zip`，旧包保留不覆盖。


## 2026-12-20 EnergyFix 电量步长与中期日单位

- `winddesk_extension._curve_step_metadata` 与 `champion_runtime._curve_step_metadata` 显式输出 `step_minutes`/`step_hours`：V7 超短期曲线每点 10 分钟（1/6 h），日前/中期小时均值每点 1 h；中期/日前曲线使用 `lead_days`/`lead_unit=day`，不再写入 `lead_minutes`。两版 `champion-inline.js` 与恢复三栏 `atlas-cockpit-app.js` 缺失/未知步长显示 —；原生 `ui.js` 15 分钟预测保持 0.25 h。
- 回归捕获实际包曲线检查 V7 固定 305.5 MWh、V7 模拟实时 56.3 MWh、V38 68.3 MWh、V33 D+4 67.5 MWh，并用恒功率 6.7/40.0/— MWh 覆盖三视图；重打两版新包 `WindDesk-Tauri-OriginalStyle-win-x64-EnergyFix.zip` 与 `WindDesk-Tauri-WebStyle-win-x64-EnergyFix.zip`，旧包保留不覆盖。


## 2026-12-20 统一客户端与体积优化

- `deploy/winddesk/ui-atlas/atlas.html` 成为统一完整客户端：同一 DOM 承载经典蓝白与风迹黑色 12 模块，共享功能脚本；`unified.css` + `winddesk-client.js` 实现原地换肤、三处顶栏切换、状态保留与按需保活的三栏 `#cockpitFrame`；`atlas-cockpit.html` 通过 `window.parent`/`postMessage` 与统一主页面互切。
- `deploy/winddesk/server.py` 新增 `/api/ui-preference`（`DB.parent/ui_preference.json`，演示与本机隔离），`/` 指向 `/atlas.html`，并支持 `demo12.seed.zst` 首次流式解压；Tauri 主程序统一打开 `/atlas.html`。打包脚本生成单一 `WindDesk-Tauri-Unified-win-x64.zip`，用 zstd + payload level 9 缩小体积，同时保持 6+4 模型、离线功能与旧包不覆盖。
- 回归覆盖三入口互切、跨随机端口重启偏好、任务中切换、三视口两套皮肤、旧功能/性能；详见 `docs/部署与工程/WindDesk统一客户端与打包优化.md` 与 `runs/winddesk15/bench/webstyle_full_verify.json`。
