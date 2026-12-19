# 气象采集与训练源码说明

## 1. 复用已有工程

已有调度器时可参考 collect.py 的单次流程。weather_delivery.py 中的 next_run 负责时间安排，gfs_request 从缓存组装完整批次，collect 串联下载和示例出报。已有同批次气象时可以跳过下载，直接按 README.md 中的顺序构造风分量。采集和训练均可独立于界面开发。

## 2. 自动采集与出报

建议使用单独的 Python 3.13 环境，避免影响原有 Windows 软件。Windows 命令行示例：

```bat
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python collect.py --dry-run
.venv\Scripts\python collect.py --schedule
```

- 预演只打印计划。正常模式立即采集一次，随后按北京时间 05:00、07:30、08:15、08:30 重复，关闭进程即停止。需要断电恢复时，可在 Windows 任务计划程序设置开机启动该命令。也可自行定时调用一次性命令 `python collect.py`，避免多进程同时写入同一目录。
- 默认增量补齐昨天、今天和明天。七个批次来自 ECMWF IFS 12Z、AIFS 12Z/18Z、IFS ENS 00Z、AIFS ENS 12Z 和 NOAA GFS/GEFS 18Z。依赖上游公开数据服务、出网和 ecCodes 解码库。IFS ENS 使用 dynamical.org 点服务。Windows 上若缺本机 ecCodes，需另装匹配架构的原生库。首次接入可加 `--gfs-only`，只拉取两套轻量模型需要的 GFS。
- 数据存放在 runs 下，保留时次级 JSON 缓存，runs/nwp_sync/latest.json 为本次检查摘要，status.jsonl 为追加日志。按来源读取 slots 的 status、received_at 与 error。请保留文件修改时间，缓存依赖该时间判断接收时刻。不要随意迁移、回填或改写。缓存不会自动删除。
- 有效次日 GFS 批次齐备时自动生成 output/YYYY-MM-DD/request.json 和 forecast.json。软件读取对应目标日的 forecast.json，校验日期和所需算法。一次性模式返回 0 表示已出报，2 表示未出报。即便其他来源缺测，满足条件的 GFS 仍可出报。若在 08:45 后首次下载，当天无法按时出报，请用合成样例验收。切勿沿用昨天的输出。
- 此工具采集的是日前数据，未接入实时 SCADA、超短期滚动气象或七天全时效的生产服务。正式商用或分发前请自行核对上游服务的数据许可和使用条件。

## 3. 三类优选算法的训练核心

在项目根目录运行 `python -m pip install -r requirements-research.txt` 和 `python check_research.py`。检查只导入训练函数、解析三个配置并创建时间窗。训练需要另备带批次的历史气象、十机 SCADA、相应特征适配和与设备匹配的 PyTorch 环境。请在解压目录运行，避免与同名 windpower 包冲突。

| 任务 | 方法与配置 | 数值入口 |
|---|---|---|
| 超短期 | 空间风场网络，ultra.json | experiment_products.fit_ultra_short |
| 日前 | 多源时序融合，day.json | experiment_training.fit_day_ahead |
| 中期 | 分时效加权融合，medium.json | experiment_training.fit_day_ahead |

配置位于 configs/experiments，代码位于 windpower/fleet。每类只留一套现有验证优选方案。中期以 D+4 为选型依据，不能推断其在每个提前量都占优。配置内的快照编号和摘要只用于追溯，训练数据不随包发送。当前没有这三套模型的已部署权重或完整数据适配层，不能将配置直接送入预测接口。

- 时间均为北京时间。power 为按配置机组顺序排列的十分钟功率矩阵，形状为时间点数 × 10，单位 kW。仅在起报时已知的历史可作为输入。预报场也必须满足发布和接收截止时间。训练、校准和验证按时间隔离。
- 由 experiment_config.parse_experiment_config 读取配置字节。参考 check_research.py 构造 schedule。超短期传入滚动气象和机舱风速，输出按 10–240 分钟提前量组织。联合网络和输入处理见 ultra_joint.py、joint_rolling_network.py。
- 日前和中期按目标时段组织小时气象，准备 sequence_weather、spatial_weather 和 ifs_weather 等张量。日前还需上风向特征、同季节权重及场内风速订正。中期按 lead 从 1 到 7 分开供给对应气象，构造 schedule 时 additional_gap_days=lead-1，调用时 issue_days_before=lead。各模型特征定义与时间窗见 features.py、experiment_training.py 和 site_wind.py。输出 DayAheadForecast 的 turbines_kw 是逐机预测，fleet_kw 为可选独立集群预测。
- 展示模型名称时使用表中方法名。不要把历史验证得分标注在纯气象推理结果上，也不要将十分钟研究代理当作正式十五分钟考核成绩。
