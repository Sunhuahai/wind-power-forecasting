# 十机实验配置与产物

[experiment.schema.json](experiment.schema.json) 是运行时校验使用的 JSON Schema。[d1_gfs18z_lgbm_baseline.json](d1_gfs18z_lgbm_baseline.json) 固定 W49 单点基线的数据、六个基础特征和 LightGBM 参数。新增实验可复制这份配置并指定新的 `experiment_id`。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run windpower run-exp configs/experiments/d1_gfs18z_lgbm_baseline.json
uv run windpower compare-exp runs/d1_gfs18z_lgbm_baseline runs/<candidate_exp_id>
```

## 配置字段

| 字段 | 约定 |
|---|---|
| `task`、`retrain_mode` | 本阶段运行 `day_ahead` 和 `static`。Schema 保留 `ultra_short`、`medium_term`、`rolling`、`expanding`。后两种可登记 `retrain_schedule.step_days`，滚动方式还需 `lookback_days`。 |
| `data` | 登记 SCADA 档案哈希、机组、GFS 快照、UTC 批次及气象字段。SCADA 的 `partition: null` 表示使用该档案的全部分区。日期按北京时间，所有结束日期均不含当天。日前训练期与验证期之间至少留出一天。 |
| `features` | 布尔开关控制 100 米风速、风向分量、48 小时单点功率和日内时刻。可另选气象变量和 D−1 截止前的历史窗口。默认基线逐行剔除含 NaN 的特征。`allow_feature_nan` 由 LightGBM 处理缺失特征，训练标签仍须有限。 |
| `model` | 复用 `lightgbm`、`weighted_curve`、`physics_curve`。独立模型使用 `per_turbine`，共享模型使用 `pooled`，后者为统计模型加入机组标识。权重可选广西分母平方反比或等权，物理曲线使用等权。 |
| `model.early_stopping` | 可选。LightGBM 从注册训练期末尾截取 `inner_validation_days`，用 `gap_days` 隔开拟合期，按 `rounds` 早停。 |
| `model.prediction_bounds_kw` | 可选。设置 `min`、`max` 中的一项或两项，对预测值裁剪。 |
| `evaluation` | 主指标可选原生广西 D+1 代理准确率或 MAE、RMSE、Bias。日评分使用共同完整日。块 Bootstrap 使用 7 天日历块，通过 `replicates` 和 `seed` 固定抽样。 |

如需 15 分钟参照，在确认研究所用区间起点假设后同时设置 `compare_15m: true` 和 `assume_10m_interval_start: true`。15 分钟重采样使用区间重叠权重。重采样后出现负功率的日会在逐日 CSV 标记，仍保留其原生 10 分钟结果。正式场站准确率记录为 `null`。

## 运行和配对

默认写入 `runs/<experiment_id>/`。可用 `--out-dir` 指定新的输出目录。已有结果目录保留供复现，新运行选择另一目录。只有传入 `--unlock-test`，运行器才会读取并评分注册测试期，manifest 同时记录解锁。比较命令默认重算验证期，追加测试期时同样需要显式解锁，且双方 manifest 都须登记测试期结果。

| 产物 | 内容 |
|---|---|
| `manifest.json` | 源码提交、配置文本及哈希、读取范围、SCADA 和天气哈希、训练容量、拟合记录、耗时和运行环境 |
| `metrics.json` | 按 split 报告逐台与机组求和的准确率、达标日、覆盖率、kW 点误差及 MW 分段误差 |
| `per_day.csv` | 每个 split 的逐台与求和日评分、达标状态和配对有效点数 |
| `predictions.parquet` | 每台每 10 分钟的 `split`、`turbine`、`valid_at`、`issued_at`、`actual_kw` 和 `prediction_kw`。`issued_at` 为实验发布截止，GFS 起报批次另见配置。时间列带北京时间时区，缺测与缺报保留为 null。 |

`compare-exp` 读取两份 Parquet，按机组、目标时刻和发布时刻对齐。日评分用共同完整日，点误差用共同有效点。机组求和要求各机组在该时刻都有对应值。覆盖率的分母为相交日期内的注册网格，同时报告两侧各自覆盖率和共同覆盖率。两侧使用基线训练容量和 Bootstrap 设置，重叠键上的实测冲突会终止比较。
