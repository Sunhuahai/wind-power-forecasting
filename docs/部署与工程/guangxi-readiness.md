# 广西场站数据交付与投运验收

该文档记录工程接入设计。十机研究已具备原生 10 分钟实测、日前 GFS 输入和七天 GFS 数据，已有结果及回测安排见[当前研究状态](../README.md#当前研究状态)。正式场站评分所需的原生 15 分钟并网点参考功率、核定容量和报送版本见[场站数据契约](guangxi-operational-storage.md)。

已有的 `windpower audit-nwp` 可以用合成或交付 CSV 检查逐小时覆盖。参数见 `windpower audit-nwp --help`，字段、来源筛选、时区、起报／接收截止和缺失状态见 [实现](../../src/windpower/data/nwp_delivery.py) 与 [测试](../../tests/test_nwp_delivery.py)。它按原生 24 个整点统计业务日。

工程合同与样例仍可用 `git show 494e40f:docs/部署与工程/guangxi-readiness.md` 核对，已实现的业务数据库字段见 [迁移](../../alembic/versions/0003_guangxi_operational.py)。
