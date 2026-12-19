# 广西场站数据交付与投运验收

该文档记录工程接入设计。十机研究已具备原生 10 分钟实测、日前 GFS 输入和七天 GFS 数据，已有结果及回测安排见[当前研究状态](../README.md#当前研究状态)。正式场站评分所需的原生 15 分钟并网点参考功率、核定容量和报送版本见[场站数据契约](guangxi-operational-storage.md)。

## 机组额定功率

[逐机台账](../../src/windpower/fleet/turbine_ratings.py) 采用 WindDesk 1.5 内置库 `demo12.seed` 的 `turbines.id` 与 `rated_kw`。F08、F12 各 5,000 kW，其余八台各 5,270 kW，十台合计 52,160 kW。当前十台全部登记。后续未登记的机组按全台账中出现次数最多的额定值补齐，目前为 5,270 kW。实验选取的机组子集不影响补值。

超短期训练中的疑似限电降权使用逐机额定功率。三类任务的新实验在 `manifest.json` 的 `rated_power_kw` 中记录来源、逐机值、入选机组合计、补值和补值机组清单。原研究评分继续使用 `training_capacity_kw` 中的训练窗实测峰值。正式场站考核仍需独立核定容量。

## 数据接入核对

已有的 `windpower audit-nwp` 可以用合成或交付 CSV 检查逐小时覆盖。参数见 `windpower audit-nwp --help`，字段、来源筛选、时区、起报／接收截止和缺失状态见 [实现](../../src/windpower/data/nwp_delivery.py) 与 [测试](../../tests/test_nwp_delivery.py)。它按原生 24 个整点统计业务日。

工程合同与样例仍可用 `git show 494e40f:docs/部署与工程/guangxi-readiness.md` 核对，已实现的业务数据库字段见 [迁移](../../alembic/versions/0003_guangxi_operational.py)。
