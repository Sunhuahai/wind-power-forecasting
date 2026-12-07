# 广西场站数据交付与投运验收

该文档记录工程接入的历史设计。当前十机日前预测研究已具备原生十分钟实测和天气输入，数据、成绩与近期研究问题见 [最新周总览](../../周进展/2026-W49（11-30～12-06）/00_本周总览.md)。

已有的 `windpower audit-nwp` 可以用合成或交付 CSV 检查逐小时覆盖。参数见 `windpower audit-nwp --help`，字段、来源筛选、时区、起报／接收截止和缺失状态见 [实现](../../src/windpower/data/nwp_delivery.py) 与 [测试](../../tests/test_nwp_delivery.py)。它按原生 24 个整点统计业务日。

工程合同与样例仍可用 `git show 494e40f:docs/部署与工程/guangxi-readiness.md` 核对，已实现的业务数据库字段见 [迁移](../../alembic/versions/0003_guangxi_operational.py)。
