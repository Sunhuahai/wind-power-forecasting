---
title: 广西风电场生产数据库结构与数据契约
status: timescaledb-active-on-dev-db-production-pending
updated: 2026-11-21
week: 2026-W47
tags: [风电功率预测, 广西, PostgreSQL, TimescaleDB, 数据契约]
---

# 广西风电场生产数据库结构与数据契约

## 一页结论

**目标架构：PostgreSQL 18.6 + 兼容的 TimescaleDB 2.32.x。**关系表负责场站、容量、模型发布、报送回执和政策版本；hypertable 负责高频功率观测、NWP 版本和逐目标时刻预测。这是在事务一致性、时间序列查询、修订追溯、Python/SQLAlchemy 兼容性之间的工程选型，不代表任何规模下都是绝对最优。

2026-11-21 已将独立业务表定义写入 [Alembic 0003](../../alembic/versions/0003_guangxi_operational.py)，并提供 [TimescaleDB 激活脚本](guangxi-timescale-activation.sql)。**同日在 Omarchy 开发库实际完成 TimescaleDB 安装与激活**（见下节"2026-11-21 实测记录"）；生产库仍须按备份预检流程独立执行。保留旧 `power_observations`、`nwp_forecasts`、`predictions` 与 2012/2013 基准实验，不从归一化小时数据反推真实 MW 容量。

## 2026-11-21 实测记录（Omarchy 开发库）

- 镜像：`docker/db-timescale.Dockerfile` 基于锁定版 `postgres:18.6`，apt 安装并钉死
  `postgresql-18=18.6-1.pgdg13+2` + `timescaledb-2-postgresql-18=2.32.1~debian13-1806`
  （-1806 构建对应 PG 18.6；不钉住时 apt 会把服务器升到 18.7 破坏 health() 校验，
  依赖链上的 loader 包也要一并钉死）。
- `CREATE EXTENSION timescaledb` → 2.32.1；`shared_preload_libraries=timescaledb` 经 compose command 注入。
- 两份激活脚本实测执行：场站层三表（空表）转 hypertable；单机层
  `turbine_scada_10m` 以 `migrate_data => true` 迁移 52,749 行成 13 个 30 天 chunk。
- 实测发现并修正脚本缺陷：`by_range(...)` 维度式签名与 `chunk_time_interval` 关键字不能混用，
  已改回经典 `(relation, time_column)` 重载。
- 迁移后核对：行数 52,749/负功率 9,968/哨兵 50,084 无变化，无重复键；
  范围查询确认 chunk 裁剪生效（月度查询仅触及 2 个 chunk）；重复导入仍幂等；
  `WINDPOWER_TEST_DB=1` 全量 108 项测试通过。
- 执行前已留档备份 `pg_dump -Fc`（20 MB，存于 `backups/`，不入 git）。

## 1. 为什么这样分表？

| 表 | 作用 | 存储类型 | 唯一标识 |
|---|---|---|---|
| `wind_farms` | 场站身份，已有表 | 普通表 | `wind_farms.id` |
| `farm_capacity_history` | 容量及生效区间、依据 | 普通表 | 场站、容量生效时间 |
| `operational_power` | 实发、可用、理论功率及迟到修订 | hypertable 目标 | 场站、目标时刻、来源、接收时间 |
| `operational_nwp` | NWP 来源、起报/接收时间、气象值及修订 | hypertable 目标 | 场站、目标时刻、来源、起报、接收 |
| `operational_events` | 限电、故障、检修及豁免审批 | 普通表 | 事件 ID |
| `forecast_issuances` | 每次业务预测的固定发布记录 | 普通表 | 发布 ID，另限制序列内同一发布时间唯一 |
| `forecast_values` | 每次发布的 15 分钟功率曲线 | hypertable 目标 | 发布 ID、目标时刻 |
| `dispatch_submissions` | 发给调度的原始报文哈希和提交时间 | 普通表、追加记录 | 提交 ID |
| `dispatch_receipts` | 调度回执及接收时间 | 普通表、追加记录 | 回执 ID |
| `gx_policy_versions` | 已公布正式版与征求意见稿的规则元数据 | 普通表 | 规则版本 |
| `gx_daily_evaluations` | 逐场站日评分、完整性、使用版本 | 普通表、追加记录 | 评价 ID |

高频表的主键均包含时间分区列，适合 TimescaleDB；场站、发布、回执和评分保留关系型事务语义。**本项目不自动清除历史报送和考核证据。**

所有真实业务时间字段使用 PostgreSQL `TIMESTAMPTZ`，即绝对时刻；展示与业务日按 `Asia/Shanghai` 转换。来源不明的旧数据时间不推断为北京时间。建议将 15 分钟 `valid_at` 定义为**时段起点**；若调度采用时段终点，应在接入层显式转换并保存原始标签。

## 2. 以广西 100 MW 风电场为例

本节为**合成样例**，不是已获取的广西调度上传模板，也不是实际风场数据。内部交换可以用 CSV；正式报送须由场站调度端提供文件/API 规范。

场站 `GX001` 设为 `farm_id=101`，在现有 `wind_farms` 中同时填写必填的 `power_unit=MW` 与 `time_semantics=Asia/Shanghai/interval_start`；2026 年 11 月容量为 `100 MW`。在 `farm_capacity_history` 中记录该容量的生效时间、数值和来源；容量不是从公开数据中推导的。

**历史功率（进入 `operational_power`）：**

```csv
farm_id,valid_at,source,received_at,actual_mw,available_mw,theoretical_mw,curtailed
101,2026-11-21T08:00:00+08:00,scada,2026-11-21T08:02:00+08:00,40.0,40.0,42.0,false
101,2026-11-21T08:15:00+08:00,scada,2026-11-21T08:17:00+08:00,42.1,42.1,44.0,false
101,2026-11-21T08:30:00+08:00,scada,2026-11-21T08:32:00+08:00,41.3,41.3,43.0,false
```

其中，`actual_mw` 是真正发出的功率；`available_mw` 表示在对应风况和设备状态下本可发出的功率。限电可能使实际值显著低于可用值。应另外保存限电事件与审批，不能用受限发电量直接训练正常天气到可用功率的关系。

**天气预报（进入 `operational_nwp`）：**

```csv
farm_id,source,issued_at,received_at,valid_at,u100,v100,temperature_k
101,weather-vendor-a,2026-11-21T06:00:00+08:00,2026-11-21T07:30:00+08:00,2026-11-22T00:00:00+08:00,5.0,4.8,296.15
101,weather-vendor-a,2026-11-21T06:00:00+08:00,2026-11-21T07:30:00+08:00,2026-11-22T01:00:00+08:00,5.2,5.0,295.85
```

`u100/v100` 为 100 m 高度风矢量分量（m/s），`temperature_k` 为开尔文。NWP 可保持供应商原生小时级时间分辨率，再在特征构造中按固定、可回测的方法对齐至功率预测目标时刻。**不能插值未来实际功率来伪造 15 分钟真值。**

**一次预测发布（进入 `forecast_issuances`）：**

```csv
issuance_id,farm_id,product,series_id,model_version,issued_at,cutoff_at
gx001-da-20261121,101,day_ahead,gx001-da-v1,gx-model-v1,2026-11-21T08:45:00+08:00,2026-11-21T08:40:00+08:00
gx001-us-20261121-1200,101,ultra_short,gx001-us-v1,gx-model-v1,2026-11-21T12:00:00+08:00,2026-11-21T11:58:00+08:00
```

**每次发布的逐点结果（进入 `forecast_values`）：**

```csv
issuance_id,valid_at,lead_minutes,predicted_mw
gx001-da-20261121,2026-11-22T00:00:00+08:00,915,44.0
gx001-da-20261121,2026-11-22T00:15:00+08:00,930,45.0
gx001-us-20261121-1200,2026-11-21T12:15:00+08:00,15,47.6
gx001-us-20261121-1200,2026-11-21T12:30:00+08:00,30,48.1
```

样例只展示部分行。日前 D+1 需要次日 **96 点**，实际完整中期报送还涉及未来 240 小时共 960 点；超短期每 15 分钟发布一批，每批 **16 点**。12:15 再次发布的 16 点不能覆盖 12:00 发布的原批次。正式版超短期评分需要对同一目标时刻读取此前 16 批预测。

`issue_time/issued_at` 表示预测何时发布，`valid_time/valid_at` 表示预测哪一个运行时刻。前者决定输入可用性和考核版本，后者用于与实际功率对齐。`lead_minutes` 的单位是分钟，例中 11 月 21 日 08:45 到次日 00:00 为 915 分钟。

**调度报送与回执：**预测生成不等于被调度端接受。`dispatch_submissions` 保存报文对象路径、SHA-256 和实际提交时间；`dispatch_receipts` 追加调度返回的状态、时间及响应。场站真实文件格式、接口、回执码和上报截止时间必须与广西对应调度机构核对。

气象首次交付可在入库前执行只读预检，输出业务截止的可用批次、缺值和完整日数。[场站数据交付与投运验收](guangxi-readiness.md)

## 3. 两种运行流程

**D+1：**以 11 月 21 日 08:45 发布为例，预测输入截止到 08:40，选取当时已经发布且接收的 NWP、历史 SCADA 和容量快照，生成次日 00:00—23:45 的 96 个目标功率，并冻结发布 ID。真正发送给调度的曲线应包含规定的完整报送范围。这里的 D+1 不是每个点都提前固定 24 小时，次日首点与末点的提前量不同。

**超短期：**在 11 月 21 日 12:00，预测 12:15—16:00 的 16 点；12:15 再次预测 12:30—16:15。要评价目标时刻 16:00，需要 12:00、12:15……15:45 这 16 次发布中指向 16:00 的预测。

为了防止数据泄漏，NWP 必须满足 `issued_at <= cutoff_at` 且 `received_at <= cutoff_at`；历史功率还必须满足 `valid_at < 业务 issued_at` 和 `received_at <= cutoff_at`。仓库新增 [as-of 取数函数](../../src/windpower/db/operational_queries.py)。**未来真实训练样本也必须按历史发布时刻回放，不能直接拿事后修订的最新 NWP。**

## 4. 为什么政策影响评价目标？

模型首先要预测真实风电功率，以便电网提前安排发电、备用和交易。预测偏高时，可能需要其他电源或调节资源补足出力；预测偏低时，可能需要修改其他机组计划，特定情况下甚至可能增加弃风。具体结果取决于运行约束，单次误差不等于停电、弃风或同量现金损失。

正式公开细则中，广西日前 D+1 准确率门槛为 **60%**，超短期 **65%**，对应考核系数各为 **2**。若一座 100 MW 场站某项准确率为 58.4%，比日前门槛低 1.6 个百分点，按不足 1 个百分点向上取整为 2 档，条文原始折算是 `100 × 0.2 h × 2 × 2 = 80 MWh`。**80 MWh 是考核电量，不是实际少发电量，也不是最终账单。**月度归并、封顶和金额仍需调度侧对账。

指标使用逐时刻分母 `max(考核参考功率,0.2×当月装机容量)`。在容量 100 MW、实际功率 20 MW 的时刻，8 MW 误差按容量归一化是 8%，按政策公式则是 40%。最终日准确率还需聚合 96 点。因此模型评价应当同时展示 **MAE、RMSE、广西公开政策准确率、达标率、各提前量误差与完整性**，而不是只保留单一 RMSE。

## 5. 已提交的评分入口

- [政策纯函数评分器](../../src/windpower/evaluation/guangxi.py)：支持正式版 D+1/超短期，草案单列；完整 96 点才生成准确率。
- [数据库评价入口](../../src/windpower/evaluation/guangxi_db.py)：指定真实场站、业务日、模型序列/日前发行 ID 和观测版本截止时间。
- [合成单元测试](../../tests/test_guangxi_policy.py)：测试低功率分母、跨日、16 版均值、草案根号位置、缺报、限电参照功率等。
- [TimescaleDB 激活脚本](guangxi-timescale-activation.sql)：仅供空业务表、服务器预检备份后执行，尚未在生产部署。

在 Omarchy 上迁移并导入真实数据后，使用以下入口：

```bash
# 日前：显式选择当时冻结的唯一发行 ID
uv run windpower evaluate-guangxi --farm-id 101 --target-day 2026-11-22 \
  --product day_ahead --issuance-id gx001-da-20261121

# 超短期：指定连续序列和模型版本，拒绝混合重跑
uv run windpower evaluate-guangxi --farm-id 101 --target-day 2026-11-22 \
  --product ultra_short --model-version gx-model-v1 --series-id gx001-us-v1

# 草案口径仅用于前瞻分析，不能声称已正式生效
uv run windpower evaluate-guangxi --farm-id 101 --target-day 2026-11-22 \
  --product ultra_short --model-version gx-model-v1 --series-id gx001-us-v1 \
  --rule-version GX_WIND_DRAFT_202608
```

示例默认以 `--power-source scada` 读取 SCADA 数据，真正上线前需经场站确认权威参考功率数据源；不同来源的数据不会被自动混为同一序列。评分默认只读；显式 `--save` 才将研究评价结果追加存入 `gx_daily_evaluations`。缺少观测、预测版本或发生豁免而分母规则未确认时，评分返回 `incomplete` 与原因，**不输出貌似正式的准确率**。即使标记 `complete`，也只是完整条件下对公开公式的研究回放，不等于调度中心认证的正式结算成绩。

### 评分输出和验证集模型选择（2026-12-01 核对）

每个北京时间业务日使用 96 个区间起点。日前从 D−1 的单一批次取次日曲线，生成时间必须在北京时间 09:00 前；这只能排除不可能按时报送的批次。实际是否按时报送、是否获接受仍需报文和回执。超短期对每个目标匹配 15 至 240 分钟前的 16 版，跨午夜取历史。缺测和缺版本独立计数。未经确认的豁免分母、未生成与未归档的区别都不能用填零处理。

- 原始误差：`raw_actual_MAE_mw`、`raw_actual_RMSE_mw`、`raw_actual_pairs` 对可配对且无已批豁免的实发 MW 计算；超短期使用 16 版预测均值。部分日也可诊断，须连同点数解读。
- 政策误差：正式版参考功率 R 在限电时取可用功率，其余取实发。分母为 max(R, 0.2 × 当月装机容量)。日前用单一预测，超短期用 16 版均值。准确率等于 1 减去 96 个相对误差的均方根，保留负分。日前门槛 60%，超短期 65%。原有 MAE_mw、RMSE_mw 仍按政策参考计算。
- 草案独立运行。日前门槛 65%；超短期门槛 75%，参考可用功率，先对每个目标取 16 版相对误差的加权均方根，再在日内平均并以 1 减去该值。四个小时组的权重比为 4:3:2:1，组内等权是研究假设。本次检索未核实后续正式印发。
- `lead_MAE_mw_diagnostic`、`lead_RMSE_mw_diagnostic` 和 `lead_valid_pairs` 按实际提前分钟及相应规则的参考功率输出。可发现正式超短期均值掩盖的正负误差抵消。单机 F01 和小时级公开基准均不具场站政策评分资格。

政策依据为公开版第 22 条、广西附表，以及草案第 2–3 页。[正式细则](https://nfj.nea.gov.cn/xwzx/tzgg/202502/P020250214585645425665.pdf)；[征求意见稿](https://nfj.nea.gov.cn/xwzx/tzgg/202608/P020260824351987511048.pdf)。

**验证集融合。** 先固定场站、两个已冻结的模型版本、产品、规则版本和验证起止日。对候选权重 0、0.1、…、1 逐一计算每一天的政策准确率，以完整业务日等权平均选择；同分保留较低候选权重。报告保留全部权重的平均分、最差日、达标日数、按有效实发点数汇总的原始 MW 误差，以及选定权重的逐日诊断。部署值为 incumbent + w × (candidate − incumbent)。日期和候选网格应在查看分数前登记，模型输入的历史可见性需由上游发布归档保证。此处的日均目标用于研究选型。

```sh
uv run windpower fit-guangxi-blend validation.json 2026-10-01 2026-11-01 day_ahead
uv run windpower gx-assessment-component day_ahead 58.4 100
```

第一条命令读取一个场站的专用验证文件（结束日不含），输出 JSON 和输入字节 SHA-256。顶层字段为 split（validation）、farm_id、product、model_versions（按 incumbent、candidate 顺序）和 days。每个日对象含 target_date、capacity_mw、observations、forecasts。观测行含带时区 valid_at、actual_mw，可提供 available_mw、布尔 curtailed 及 approved_exemption。预测行含带时区 issued_at、valid_at、incumbent_mw、candidate_mw，两模型在同一发布键配对。日前每天 96 行，超短期每天 1,536 行。验证窗内少一天或一天无法完整计分，整次选择失败；不得事后删日。可执行输入样例及断言见 tests/test_guangxi_blend.py。

第二条命令接收已认定的百分数（58.4 表示 58.4%）和 MW 容量。广西 A3、A4 均为 2：日前差 1.6 个百分点向上取整为 2，100 MW × 0.2 h × 2 × 2 = 80 MWh。reporting 和 data_quality 分别以 100% 和 95% 为门槛，每不足一个百分点折 0.5 小时。输出为正式版封顶前的单项电量。预测点覆盖率不能代替调度认定上报率；逐日到月的归并、三类预测共同的月度封顶和最终结算需要执行材料。

**验证证据。** 合成日前样例的两个参考水平为 20 和 80 MW，各 48 点；两模型在低/高功率的误差分别为 (10, 0) 和 (0, 20) MW。100 MW 场站中，政策目标选候选权重 0.8，普通 MW 均方误差最小点为 0.2。该例验证目标函数实现。用新建 PostgreSQL 18.6、Alembic 0004 和事务内合成数据验证了 96 点查询、未来容量与豁免记录隔离、完整日评分追加。真实场站验证仍需权威输入，详见下节。

## 6. 部署前的验收条件

1. **2026-11-21 已在 Omarchy 开发库完成**：迁移至 0004、TimescaleDB 2.32.1 安装并激活全部五张高频表（场站层三张空表 + 单机层 52,749 行 migrate_data），备份留档、108 项测试通过；生产库仍须按变更单流程独立执行。
2. 获取真实 15 分钟 SCADA（实发、可用功率、限电信息）、NWP 批次时间、容量历史和调度回执，审核字段/单位/时区与数据完整性。
3. 逐历史发布时间回放输入：不得使用预测截止后才收到的 NWP 与观测。
4. 用合成单测核验公式，再评价真实数据；保留 MAE/RMSE、每提前量指标及政策指标的两种版本。
5. 获取调度执行说明，核对豁免、缺报、96 点分母、月度归并与上传格式，在此之前不自动提交报文。

2026-11-21 更新：开发库（Omarchy Docker）已完成 0003/0004 迁移与 TimescaleDB 激活并全量验证；未做真实调度考核，报告中的 CSV 是内部推荐契约，不是官方规定的报文格式。

## 参考

- [南方区域风电正式细则](https://nfj.nea.gov.cn/xwzx/tzgg/202502/P020250214585645425665.pdf)，第 22 条及广西附表。
- [2026 年部分条款征求意见稿](https://nfj.nea.gov.cn/xwzx/tzgg/202608/P020260824351987511048.pdf)，未核实后续正式实施。
- [TimescaleDB 2.32.0 发布记录](https://github.com/timescale/timescaledb/releases/tag/2.32.0)，兼容 PostgreSQL 至 18.6；真正部署时必须再次核对版本。
- [既有数据库选型调研](../../周进展/2026-W46（11-09～11-15）/01_数据库选型调研.md)，保留历史依据与迁移限制。
