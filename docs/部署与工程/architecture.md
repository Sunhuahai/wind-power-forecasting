# 科研流程与模块边界

F01 单机的构样和指标计算可以独立于数据库与报告运行。数据读取沿用 `features.scada_samples`，纯计算在 `features.scada_matrix` 和 `evaluation.scada_scores`。这一边界由 [隔离导入测试](../../tests/test_f01_boundaries.py) 和 [验证流程测试](../../tests/test_f01_workflow.py) 检查。

原生十分钟网格由 [scada_grid.py](../../src/windpower/data/scada_grid.py) 定义。F01 划分和冻结门禁见 [已注册配置](../../configs/f01_experiment.json)。十机日前研究入口与结果见 [最新周总览](../../周进展/2026-W49（11-30～12-06）/00_本周总览.md)。

## 重构证据

同一隔离环境的 861 个验证样本上，重构前后四种模型预测逐值一致。合成样本快照和指标 CSV 也精确相同。额外的真实 F01 只读验证在重构前后各通过两项。历史 bundle 校验记录有 53 个本地组件缺失。原构样哈希、环境清单和迁移过程可用 `git show 494e40f:docs/部署与工程/architecture.md` 核对。

小时级 GEFCom2014 的模型、裁剪顺序及数据流见 [研究归档](../归档/gefcom2014/README.md)。数据库配置和约束以 [迁移文件](../../alembic/versions/) 为准。
