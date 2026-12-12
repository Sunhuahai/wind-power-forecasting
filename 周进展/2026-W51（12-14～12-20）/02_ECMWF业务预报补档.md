# ECMWF 12Z 业务预报补档

**目标**　在已有 00Z 欧洲集合预报的基础上，检验晚 12 小时起报的欧洲确定性预报能否改善日前功率。两者的预报系统与起报时刻同时发生变化，不能把差异单独归因于更新频率。

## 来源与时间边界

本次使用 [ECMWF real-time forecasts 的 AWS 副本](https://registry.opendata.aws/ecmwf-forecasts/)（ECMWF，2026-12-12 访问，[DOI](https://doi.org/10.21957/open-data)，CC BY 4.0）。选取 [IFS 开放数据](https://www.ecmwf.int/en/forecasts/datasets/open-data) 中的 `ifs/0p25/oper`，在原始 GRIB2 业务预报上提取 100 米 U、V 风。该数据以 0.25° 网格发布，与 V9 排除的 Open-Meteo 9 km 回报序列来源不同。尚未证明它在本站更准确。

对北京时间目标日 D，使用 D−2 日 UTC 12Z 起报。北京时刻 D−1 日 08:45 为截止，即起报后 12 小时 45 分。只接受 S3 对象 `Last-Modified` 落在起报至截止之间的预报，U、V 必须来自同一版本。对象时间是研究用的归档可用性证据，无法证明场方当时实际收到了预报。缺报或延迟时保留空值。

每个起报取 f027、030、033、036、039、042、045、048、051 共九个时效，以 24.75°N、109.75°E 为中心保留 3×3 格点。用同一批次相邻矢量插值得到 f028 至 f051 的 24 个整点，再计算风速。原生整点不依赖邻点，缺失端点不能跨越插值。模型只追加中心格点 U、V 和风速三个通道，前后六小时的非目标上下文留空。已有 GFS、IFS ENS 和 SCADA 特征保持原样。

## 补档范围与预检

已抽查 UTC 2024-03-04 和 03-05 两个 12Z 的 f027 索引，前者没有百米风，后者包含两个分量。从目标日 2024-03-07 开始补档，截止 2026-04-20（不含）。早期训练日不缩窗，不以再分析或事后实测回填。预计需 774 个目标日、6,966 个时效文件，实际可用数待冻结后核对。

| 目标日 | 同批原生时效 | 最晚对象时间（UTC） | 对应截止（UTC） | 读取结果 |
|---|---:|---|---|---|
| 2024-03-07 | 9/9 | 03-05 19:00:02 | 03-06 00:45 | 24 小时齐全 |
| 2026-04-19 | 9/9 | 04-17 19:34:10 | 04-18 00:45 | 24 小时齐全 |

两天均经真实数据库和 Runner 的日前读取路径核对，原生时效的 U、V 与解码结果一致。预检日志在 `runs/w51_audit/oper_sanity.log`。这里只验证时标和数据通路，未宣布功率增益。

## 复现与续跑

先核对用户服务 `wind-w51-ifs12.service` 和 `runs/w51_audit/ifs12.log`，正在运行时不重复启动。首日和末日分别单独下载，批量日志的待处理数不含这两天。各原生时效独立落盘，重新运行仅请求缺少的文件。网络超时或 503 会退避重试。查明迟报和确实缺档的原因后如实记录，避免反复请求永久缺失的数据。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --with eccodes --with 'httpx[socks]' python -m windpower.fleet.ifs_oper_archive --workers 3
uv run python -m windpower.fleet.ifs_oper_archive --freeze
```

冻结命令在 `runs/ifs_oper_12z/snapshots/` 保存一份以内容 SHA-256 命名的本地快照。将返回的摘要写入新实验的 `data.ifs_oper_12z_snapshot`，保持其他模型和输入配置一致。加载时再次校验快照哈希、起报、时效、位置和对象时间。原始数据和快照不提交 Git。可将冻结结果[写入本机 TimescaleDB](../../docs/部署与工程/ECMWF-12Z存储与核验.md)，实验配置仍固定同一个摘要。

## 下一组实验证据

1. 分训练与验证报告完整日、小时覆盖、不同提前量和迟报原因。按同一批机舱实测有效小时比较 GFS、原 IFS ENS、局地订正和 12Z 风速的 MAE、RMSE、Bias。机舱测风包含运行状态和尾流影响。
2. 按单变量原则先以日前 V6 为对照追加 12Z，保留完整训练和验证窗口。新源缺失时沿用模型的缺失标记，不能删除难预测的日期。再视结果与 V10 对照。
3. 未解锁测试。验证仅使用 2025-10-20 至 2026-04-19。按同日同点比较日均准确率、达标变化、出力段误差和七天块置信区间，区分风速变准与功率提分。

## AIFS Single 平行对照

同一 AWS 副本还保留了 [ECMWF AIFS Single](https://www.ecmwf.int/en/forecasts/datasets/aifs-machine-learning-data) 的原始业务文件。已抽查 2025-02-25、2025-10-18 和 2026-04-17 的 12Z、f030 索引及对象时标。实际下载目标日 2026-04-19 所需的 6 对百米风分量，最晚对象时间 2026-04-17 17:16:36 UTC，早于截止。通过真实数据读取核验 24 个目标小时。整窗覆盖和预测表现待复核。

目标日从 2025-02-27 至 2026-04-19，共 417 天，需 2,502 个原生时效。AIFS 取 f024 至 f054，步长六小时。同样在插值前核对起报、预报类别、分量、网格和对象版本。独立目录 `runs/aifs_single_12z/`，用户服务 `wind-w51-aifs12.service`，日志 `runs/w51_audit/aifs12.log`。末日的 6 个时效先行完成。

```bash
uv run --with eccodes --with 'httpx[socks]' python -m windpower.fleet.ifs_oper_archive --model aifs-single --workers 2
uv run python -m windpower.fleet.ifs_oper_archive --model aifs-single --freeze
```

将其独立快照摘要放入新实验的 `data.aifs_single_12z_snapshot`。优先与单独加入 IFS 12Z 使用同一个基线，保持其他字段不变。AIFS 可用历史更短，必须单列训练覆盖率，不能将两个不同覆盖期的模型差异直接解释为天气源优劣。
