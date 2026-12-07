# 文档索引

每周工作记录见仓库根目录的 [周进展](../周进展/README.md)。`docs/` 收录研究记录、部署说明和历史归档。

| 文件夹 | 放什么 | 入口 |
|---|---|---|
| **研究记录/** | 十机日前预测、滚动基线和评估证据 | [十机日前最新结果](研究记录/fleet-scada-delivery-and-baseline.md#十一全覆盖-gfs-18z-单源逐台预测) · [F01 首轮基线](研究记录/f01-baseline-first-round.md) |
| **部署与工程/** | 广西真实场站生产数据库、实时预测准备、代码架构、Omarchy 环境 | [广西生产数据库与数据契约](部署与工程/guangxi-operational-storage.md) · [实时预测准备](部署与工程/realtime-readiness.md) |
| **归档/** | 被取代的历史文档，保留供核对，链接可能失效 | [归档说明](归档/README.md) · [GEFCom2014 研究线](归档/gefcom2014/README.md) |

## 当前主线（十机日前预测）

- [GFS 18Z 全时段逐台预测](研究记录/fleet-scada-delivery-and-baseline.md#十一全覆盖-gfs-18z-单源逐台预测)。十台风机分别拟合和评分，保持原生 10 分钟网格，按两个半年分别报告验证和测试结果。
- 较早试验见[十机数据与滚动基线](研究记录/fleet-scada-delivery-and-baseline.md)、[合计功率留出结果](研究记录/fleet-d1-wind-response.md)和[GFS、IFS 与逐机预测续验](研究记录/fleet-d1-weather-availability-followup.md)。

## F01 单机基线

- 数据：[F01 十分钟 SCADA 审计](研究记录/f01-data-audit.md)（52,749 行 × 54 列，2023-12-11～2024-12-11，单机）
- 划分与门禁：[F01 评价协议](研究记录/f01-evaluation-protocol.md)（8 个月训练 / 2 个月验证 / 2 个月测试，已预注册）
- 首轮结果：[F01 首轮基线](研究记录/f01-baseline-first-round.md)（验证集 + 一次性测试评分，2026-11-22）
- 阶段汇报：[已归档的 30 页 PPTX](研究记录/风电功率预测项目汇报_详版_2026-11-26.pptx)
- 机器可读：`configs/f01_experiment.json` · `artifacts/f01/`
- 结果展示：[F01 仪表盘（腾讯云）](部署与工程/f01-dashboard-deployment.md) · 重新生成 `uv run python scripts/build_dashboard.py`

- 次日对照：[F01 区域 NWP 验证](研究记录/f01-regional-nwp-replay.md)。

## 业务与部署

- 政策研究与实施背景：[2026-W47 概览](../周进展/2026-W47（11-16～11-22）/00_本周总览.md) · [广西政策与考核公式](../周进展/2026-W47（11-16～11-22）/01_广西风电功率预测考核政策与训练评估适配.md) · [F01 数据驱动改造规划](../周进展/2026-W47（11-16～11-22）/02_F01十分钟SCADA数据驱动的项目结构与评价体系规划.md)
- 工程资料：[场站数据交付与投运验收](部署与工程/guangxi-readiness.md)
- 架构总览：[数据库→模型](../周进展/2026-W47（11-16～11-22）/03_真实数据项目架构总览.md)
- 生产库：[PostgreSQL + TimescaleDB 表与数据契约](部署与工程/guangxi-operational-storage.md) · [迁移 0003](../alembic/versions/0003_guangxi_operational.py) · [政策评价器](../src/windpower/evaluation/guangxi.py) · [TimescaleDB 激活](部署与工程/turbine-timescale-activation.sql)
- 选型依据：[数据库选型调研](../周进展/2026-W46（11-09～11-15）/01_数据库选型调研.md) · 汇报材料 [PPT](../周进展/2026-W46（11-09～11-15）/附件/数据库选型与部署方案_2026-11-16.pptx) / [PDF](../周进展/2026-W46（11-09～11-15）/附件/数据库选型与部署方案_2026-11-16.pdf)
- 运行环境：[Omarchy 环境搭建](部署与工程/omarchy-setup.md)

## 已归档

- **GEFCom2014 研究线（2026-11-23 起仅作历史参考）**：原始数据在 `data/archive/gefcom2014/`，文档与图表在 [归档目录](归档/gefcom2014/README.md)。旧指标（如合并 RMSE 0.156010）不得与 F01 结果混排，也不能支撑广西考核结论。

## 约定

- **GEFCom2014（归档）**：数据划分固定为训练 2012、验证 2013 上半年、测试 2013 下半年；代码与旧表保留，可复现但不作为主线。
- **F01**：划分与冻结测试见 [评价协议](研究记录/f01-evaluation-protocol.md)。
- 训练只用训练段；验证段只用于模型选择、早停与权重融合；测试段只在验证门禁通过后打开。
- 单机数据不输出广西政策准确率，相关字段保持 `null` 并写明原因。
- 只有 RMSE 前进且七日块配对区间上界 < 0 才登记；开测试集还需验证集区间上界 ≤ −0.0002。
- 失败方案只进 tricks，不进进展图。
- 周进展按 ISO 周归档在仓库根目录的 `周进展/`。包括周总览和专题长文，过程文档放到各周 `归档/`。
