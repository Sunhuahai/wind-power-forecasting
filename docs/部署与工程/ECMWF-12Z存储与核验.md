# ECMWF 12Z 预报的存储与核验

下载器写本机缓存，冻结命令将缓存登记为 TimescaleDB 快照。Runner 和风速核验程序都只按快照编号读库。后续补档不会改变已登记的实验输入。

## 从缓存到快照

- **下载缓存**保存按目标日和时效切分的 3×3 百米风矢量、起报时间、对象时间、ETag、字节区间和两个 GRIB 分量的 SHA-256。先写临时文件，完成后原子替换。缓存不保留全球 GRIB，离线检查只能核对分量摘要的格式，无法重新计算原始字节的哈希。
- **冻结入库**时按目标日和时效排序，以规范化 JSON 字节的 SHA-256 作为快照编号。冻结允许缺报，损坏文件会阻止冻结。后续补齐时生成新编号。无需再保留全量 JSON 副本。
- **本机 TimescaleDB** 保存版本和快照成员关系。超表 `research_nwp.fleet_ecmwf_12z_tiles` 按 UTC 起报时刻分块，每块 90 天。每个模式、起报、时效和内容摘要对应一行，保留双精度 3×3×2 数组和来源元数据。同一时效发生修订时保留两个版本。普通表 `research_nwp.fleet_ecmwf_12z_members` 记录每份快照选用的版本。多份快照能共享相同风场。

首次导入按项目研究表惯例在本机开发库内建表。要求数据库已启用 TimescaleDB，连接须通过 `local_database()` 的本机校验。冻结时在同一事务内插入、读回并核对整份 SHA-256。校验失败时回滚。首次导入时不设置自动删除、压缩或定时同步。2026-12-14 已单独对本机风场明细等表[启用压缩](十机时序表压缩.md)，快照成员表保持行存。

## 在项目根目录复核

先检查缓存。时间范围采用北京时间目标日，右端不含。以下选取 2026-03-20 至 04-19 的两套已验证样本。省略日期会使用各自的补档起点和验证结束日。

```bash
for model in ifs aifs-single; do
  uv run python -m windpower.fleet.ifs_oper_archive --model "$model" --first 2026-03-20 --audit
done
```

`--audit` 不联网，也不写数据库。核对 `complete_days`、`missing_tiles` 和 `invalid_tiles`。下载中暂缺的文件计为缺报，不能据此判断永久缺档。若已有下载进程，避免重复启动。需要续传时按[补档说明](../../周进展/2026-W51（12-14～12-20）/02_ECMWF业务预报补档.md)运行下载器，只有缺失和校验失败的时效会重新请求。网络失败或对象迟报不能用其他批次填补。

下面的命令从已有缓存冻结两份快照并直接写入本机开发库，随后对照同一组机舱实测。首次运行前核对缓存完整日，稀疏快照与全量快照的摘要不同。

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
freeze_12z_window() {
  uv run python -m windpower.fleet.ifs_oper_archive --model "$1" --first 2026-03-20 --freeze |
    uv run python -c 'import json, sys; print(json.load(sys.stdin)["snapshot"])'
}
ifs_sha=$(freeze_12z_window ifs)
aifs_sha=$(freeze_12z_window aifs-single)
uv run python -m windpower.fleet.wind_audit --first 2026-03-20 --ifs "$ifs_sha" --aifs-single "$aifs_sha"
```

相同内容重复冻结时，命令返回的 `inserted` 为 0。风速核验从研究库读取 SCADA、GFS、IFS ENS 和指定的 12Z 快照。未指定两份 12Z 快照时，只核验原有三路风速。每小时十台机组各六个十分钟有效测值才计算实测均值，所有预测共用同一有效小时掩码。误差单位为 m/s，Bias 为预测减实测。以日历为单位做七天块配对重采样，2,000 次，种子 20261203。机舱测风受机组运行状态和尾流影响。

## 接入日前实验

复制[日前 V6 配置](../../configs/experiments/v6_d1_01_ifs_ens_spatial_3x3.json)后更换实验名。一次只增加一个来源，保留完整训练窗和验证窗，按[配置规范](../../configs/experiments/README.md)执行 `run-exp` 和 `compare-exp`。

- IFS 使用 `data.ifs_oper_12z_snapshot`，AIFS Single 使用 `data.aifs_single_12z_snapshot`。值来自对应的冻结命令。上面的 31 天快照仅用于通路验证。
- 快照不存在、内容变更或来源不符均中断读取。数据库需要重建时，使用同一批缓存重新冻结并核对摘要。
- 仅对同次起报的矢量进行时间插值。对象时间须在起报至北京时间 D−1 日 08:45 之间。外部对象时间不能证明场端实际收报。缺失时效保留空值，按训练期、验证期分别核对覆盖后再解释功率结果。

## 数据库自检

```bash
WINDPOWER_TEST_DB=1 uv run pytest -q tests/test_ifs_oper_store.py
```

集成用例使用事务回滚，检查相同内容去重、同一时效修订、跨模式隔离和错误摘要回滚。数据库全量校验需要重建快照，因此分块主要服务于按时间查验和版本管理，不据此声称训练加速。
