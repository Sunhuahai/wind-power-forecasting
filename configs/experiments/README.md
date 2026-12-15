# 十机实验配置与产物

[experiment.schema.json](experiment.schema.json) 是运行时校验使用的 JSON Schema。[d1_gfs18z_lgbm_baseline.json](d1_gfs18z_lgbm_baseline.json) 固定 W49 单点基线的数据、六个基础特征和 LightGBM 参数。新增实验可复制这份配置并指定新的 `experiment_id`。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run windpower run-exp configs/experiments/d1_gfs18z_lgbm_baseline.json
uv run windpower compare-exp runs/d1_gfs18z_lgbm_baseline runs/<candidate_exp_id>
```

探索阶段只维护当前实验接口。变更时同步更新 Schema、调用方、配置与测试。历史复算使用对应提交和锁文件。

## 配置字段

| 字段 | 约定 |
|---|---|
| `task`、`retrain_mode` | 可运行 `day_ahead`、`ultra_short` 和 `medium_term`。`static` 为固定训练窗，`expanding` 按 `retrain_schedule.step_days` 扩展。Schema 为定长 `rolling` 留有登记字段。 |
| `data` | 登记 SCADA 档案哈希、机组、GFS 快照、UTC 批次及气象字段。SCADA 的 `partition: null` 表示使用该档案的全部分区。日期按北京时间，所有结束日期均不含当天。日前训练期与验证期之间至少留出一天。 |
| `data.ifs_oper_12z_snapshot`、`data.aifs_single_12z_snapshot` | 仅限日前 IFS ENS 对照。[冻结入库](../../docs/部署与工程/ECMWF-12Z存储与核验.md)后各自填写 64 位小写 SHA-256。可分别启用或同时启用。 |
| `features` | 布尔开关控制 100 米风速、风向分量、48 小时单点功率和日内时刻。可另选气象上下文和发布截止前的 SCADA 状态。`drop_any_nan` 逐行剔除缺失特征。`allow_feature_nan` 筛选已发布的有效天气，并允许支持缺失处理的模型使用含缺口的 SCADA 历史。 |
| `model` | 独立模型使用 `per_turbine`。共享模型使用 `pooled` 或按单机训练容量归一化的 `pooled_normalized`。模型支持 LightGBM、曲线、异构树、整日网络和非负集成。超短期通过 `persistence` 注册持续法。 |
| `model.early_stopping` | 可选。LightGBM 从注册训练期末尾截取 `inner_validation_days`，用 `gap_days` 隔开拟合期，按 `rounds` 早停。 |
| `model.prediction_bounds_kw` | 可选。设置 `min`、`max` 中的一项或两项，对预测值裁剪。 |
| `evaluation` | 主指标可选原生广西 D+1 代理准确率或 MAE、RMSE、Bias。日评分使用共同完整日。块 Bootstrap 使用 7 天日历块，通过 `replicates` 和 `seed` 固定抽样。 |

### 日前场内模型

`data.ifs_ens.site_wind_model` 选择场内风速残差模型。输入固定为 IFS ENS 点统计、空间统计和相似风况订正，需要 `spatial_context` 和 `local_wind_correction`。训练特征由 `folds` 个向前时间折生成，每折宽度和外层扩展重训步长一致。配置、参数与样本范围见[场内风速验证](../../周进展/2026-W51（12-14～12-20）/05_场内风速模型与图网络.md)。

- `type=lightgbm` 为小树模型。`type=graph` 额外使用同一快照中九个格点的 U、V 和时间卷积。图网络可指定 `params.ablation=centre_only` 关闭邻点消息，可指定 `params.low_power_risk=true` 增加低出力风险监督。
- `reference_drop_operational=true` 与 `local_wind_blend` 及已冻结的 12Z 快照同时使用：参考分支在剥离场内输出通道之外，同时剔除每路 3 通道的确定性 12Z 风场，使参考分支只保留 IFS ENS + spatial。默认关闭时与既有行为一致。
- `windpower compare-exp` 在日前表中按实际出力分解日均得分差。各段贡献以所有共同完整日为分母，可以直接相加。分段误差则使用全部共同有效点，样本数可能不同。
- 在项目根目录运行 `uv run python -m windpower.fleet.wind_audit --site-config configs/experiments/v13_d1_01_site_graph.json` 可独立核验风速。需支持配置所选设备的 PyTorch 环境。
- 在上条命令追加 `--power-runs runs`，可将风速订正和逐小时功率变化配对。需事先完成 V6 和所选方案的 validation 运行，输出目录名与实验 ID 一致。省略 `--site-config` 时配对 V6 与 V9。命令核验配置摘要、SCADA 一致性和预测时刻，仅使用实测及各路预测齐全的小时。

如需 15 分钟参照，在确认研究所用区间起点假设后同时设置 `compare_15m: true` 和 `assume_10m_interval_start: true`。15 分钟重采样使用区间重叠权重。重采样后出现负功率的日会在逐日 CSV 标记，仍保留其原生 10 分钟结果。正式场站准确率记录为 `null`。

`evaluation.replay_from` 指定同一输出根目录中已生成的验证运行。Runner 核对建模配置、数据库摘要及配对实测后，用冻结预测进行评分。

超短期在每个整十分钟起报点使用截至前一个 10 分钟时标的 SCADA，对未来 10–240 分钟的 24 档发布分别保留结果。主表按同一目标的 24 次完整预测取均值，使用 65% 达标线的原生 10 分钟代理。中期用 `postgres_gfs_7d` 的同一公开起报批次推理 D+1～D+7。主表采用 D+4（第 73–96 个商业提前小时），并按不同提前日约束可见 SCADA 与训练窗。

CPU CatBoost 实验使用 `uv pip install catboost==1.2.10`。GPU 序列实验可用 `WINDPOWER_TORCH_PYTHON` 指向已有可调用 CUDA 的 PyTorch 解释器。训练记录包含实际设备和 PyTorch 版本。

## 运行和配对

默认写入 `runs/<experiment_id>/`。可用 `--out-dir` 指定新的输出目录。已有结果目录保留供复现，新运行选择另一目录。只有传入 `--unlock-test`，运行器才会读取并评分注册测试期，manifest 同时记录解锁。比较命令默认重算验证期，追加测试期时同样需要显式解锁，且双方 manifest 都须登记测试期结果。

| 产物 | 内容 |
|---|---|
| `manifest.json` | 源码提交、配置文本及哈希、读取范围、SCADA 和天气哈希、训练容量、拟合记录、耗时和运行环境 |
| `metrics.json` | 按 split 报告逐台与机组求和的准确率、达标日、覆盖率、kW 点误差及 MW 分段误差 |
| `per_day.csv` | 每个 split 的逐台与求和日评分、达标状态和配对有效点数 |
| `predictions.parquet` | 每台每 10 分钟的 `split`、`turbine`、`valid_at`、`issued_at`、`actual_kw` 和 `prediction_kw`。超短期和中期另有 `lead`，分别以分钟和日计。`issued_at` 为实验发布时刻，GFS 起报批次另见配置。时间列带北京时间时区，缺测与缺报保留为 null。 |
| `fleet_predictions.parquet` | 场站直出或残差校准启用时保存独立场站预测。 |

`compare-exp` 读取两份 Parquet，按机组、目标时刻和发布时刻对齐。日评分用共同完整日，点误差用共同有效点。机组求和要求各机组在该时刻都有对应值。覆盖率的分母为相交日期内的注册网格，同时报告两侧各自覆盖率和共同覆盖率。两侧使用基线训练容量和 Bootstrap 设置，重叠键上的实测冲突会终止比较。
