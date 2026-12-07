# GFS 七天预报下载、入库与模型复算

本说明适用于两批 NOAA GFS 场址预报和 W49 逐台模型。下载程序、离线导入程序和模型脚本位于 `源码/`。从 Git 仓库运行时，直接在仓库根目录执行同样的模块命令。

## 1. 数据时间口径

- 数据来自 NOAA GFS，由 dynamical.org 的 `noaa-gfs-forecast` 0.2.7 归档提取，固定快照 `1FHQ2G46NVB9HG3TYFJ0`。GFS 全球网格分辨率为 0.25°，本项目提取坐标核对后的单个场址网格。12Z 与 18Z 分别指 12:00 和 18:00 UTC 起报。[GFS 数据产品](https://dynamical.org/catalog/noaa-gfs-forecast/) · [固定快照点查询](https://dynamical.org/api/#get-v1-data-dataproductid-snapshotid-points-gridindices)
- 起始目标日为 2023-12-11，最后起始目标日为 2026-10-19。每个目标日从北京时间 00:00 开始，使用同一预报批次覆盖当天和之后六天。最长窗口可延伸至 2026-10-25。12Z 批次取 f028 至 f195 范围内的原生点，每次 118 点。18Z 批次取 f022 至 f189，每次 122 点。起报后到 f120 每小时一个点，此后每 3 小时一个点。
- 归档时刻 `public_at` 来自 NOAA 原始 GRIB 对象的 S3 `LastModified`。`public_before_d1_cutoff` 以首个目标日前一天北京时间 08:45 为比较截点。日期范围内会保存截止后才归档的行，标记可用于重建日前可用性。它是公开归档记录，实际场站接收由现场记录核对。[NOAA 原始归档](https://registry.opendata.aws/noaa-gfs-bdp-pds/)
- CSV 的带时区时间戳导出为 UTC。`target_day` 使用北京时间的自然日。相邻批次可预报同一个有效时刻，查询时要同时指定起报批次与有效时刻。

## 2. 变量和字段

| 字段 | 含义 | 单位或取值 |
|---|---|---|
| `wind_u_100m` / `wind_v_100m` | 100 米风的东西向与南北向分量 | m/s |
| `wind_u_80m` / `wind_v_80m` | 80 米风的东西向与南北向分量 | m/s |
| `wind_u_10m` / `wind_v_10m` | 10 米风的东西向与南北向分量 | m/s |
| `wind_gust_surface` | NOAA GFS 原始 `GUST:surface`，预报有效时刻的地面阵风速度 | m/s |
| `temperature_2m` | 2 米气温 | °C |
| `relative_humidity_2m` | 2 米相对湿度 | % |
| `pressure_surface` | 地面气压 | Pa |
| `precipitation_surface` | 从上一个原生预报点到本点的平均降水率 | kg/(m²·s)，相当于 mm/s |
| `total_cloud_cover_atmosphere` | 总云量，六小时分段内的平均 | % |
| `downward_short_wave_radiation_flux_surface` | 地表向下短波辐射，六小时分段内的平均 | W/m² |

风速取 `sqrt(u² + v²)`，气象风向取 `atan2(-u, -v)` 转度数后归一到 0–360°。`precip_mean_hours` 给出降水率所对应的时长，乘以该时长和 3,600 可换算为该区间降水深度。`cloud_radiation_mean_hours` 给出云量和辐射平均的时长。两类区间均以 `valid_at` 作为末点，前者从上一原生点开始，后者从该六小时区段开始。空的变量值表示来源缺测。各字段的缺测计数和文件校验值见交付包的 `数据/天气清单.json`。

## 3. 本机数据库准备

需要 Python 3.13、`uv` 和本机 PostgreSQL。使用包内 Docker Compose 时，执行下列命令。已有可用的项目开发库时，从下一节开始即可。

```bash
cd 源码
cp -n .env.example .env
uv sync --locked --extra dev
uv run windpower db-start
uv run windpower db-init
```

默认开发库为 `127.0.0.1:55432/windpower`。先复制 `.env.example`，本机密码通过 `.env` 配置。七天表名为 `research_nwp.fleet_gfs_7d`，以快照、网格、起报时刻和预报时效为键。模型的日前输入来自 `research_nwp.fleet_gfs_d1`，复算时从原登记输入恢复该表。

## 4. 离线导入随包 CSV

解压后，从 `源码/` 目录执行。离线导入会校验字段名、表约束、重复键及逐字段数据库回读。相同 CSV 可再次导入。

```bash
uv run python -m scripts.fleet_gfs_seven_days import \
  ../数据/GFS/gfs_12z_7d.csv ../数据/GFS/gfs_18z_7d.csv

uv run python -m scripts.fleet_gfs_seven_days import --day-ahead \
  ../数据/GFS/gfs_18z_w49_model_input.csv
```

查询指定起报批次的七天数据时，可以先按 `target_day` 和 `cycle` 筛选，结果仍保留实际起报时刻和原生时效。

```sql
SELECT cycle, issued_at, lead_hour, valid_at, temperature_2m, relative_humidity_2m
FROM research_nwp.fleet_gfs_7d
WHERE snapshot = '1FHQ2G46NVB9HG3TYFJ0'
  AND target_day = DATE '2025-10-21'
  AND cycle IN (12, 18)
ORDER BY cycle, lead_hour;
```

## 5. 从公开归档重下载

下载程序调用 dynamical.org 的固定快照接口，校验源产品版本、网格、起报、原生预报时效和单位，再查询 NOAA 原始 GRIB 对象的归档记录。一个批次成功写入并回读后才提交事务。中断时用原命令继续，完整批次会被跳过。扩展到其他日期时，先核对固定快照中是否包含所需起报。

```bash
# 小样本核对，同一天的 12Z 和 18Z
uv run python -m scripts.fleet_gfs_seven_days download \
  --grid-file ../数据/GFS/场址网格.json \
  --start 2025-10-21 --end-exclusive 2025-10-22 --workers 2

# 从已登记的首个目标日下载到末日，结束日期不含在范围内
uv run python -m scripts.fleet_gfs_seven_days download \
  --grid-file ../数据/GFS/场址网格.json \
  --start 2023-12-11 --end-exclusive 2026-10-20

# 补取 80 米风，使用与原预报相同的固定快照、网格和时间轴
uv run --with icechunk==2.4.1 --with zarr==3.4.2 python \
  -m scripts.fleet_gfs_seven_days download-wind --field 80m --direct-archive \
  --grid-file ../数据/GFS/场址网格.json

# 从同一批 NOAA GRIB 读取地面阵风
uv run --with eccodes==2.50.1 python -m scripts.fleet_gfs_seven_days download-wind \
  --field gust --grid-file ../数据/GFS/场址网格.json

# 从数据库导出 13 个变量的七天 CSV
uv run python -m scripts.fleet_gfs_seven_days export \
  --grid-file ../数据/GFS/场址网格.json \
  --start 2023-12-11 --end-exclusive 2026-10-20 --output ./exports
```

也可用原始交付 `.tar` 路径替代 `--grid-file` 参数，程序会核对交付包哈希、机组及天气表坐标后定位同一网格。若本机已有原始 W49 单日模型输入，并需随七天 CSV 一起导出，可在最后一条命令加 `--include-w49-input`。下载应遵循提供者规定的频率限制。[点查询接口和限额](https://dynamical.org/api/#bounds-and-work-units)

`download-wind` 在原预报行上补列，复跑时跳过已取得的字段。阵风步骤根据 `.idx` 读取 GRIB2 字节范围，校验原对象 ETag、起报时刻、时效、网格和变量。默认导出需要三列补齐，旧格式可用 `export --base-only` 导出。导入接受原十列或扩展十三列气象值，遇到已有行会核对原字段并补齐新增值。 [NOAA 原始 GRIB 归档](https://registry.opendata.aws/noaa-gfs-bdp-pds/)

大批量下载可以直接读取公开 Icechunk Zarr 归档。点查询达到每小时额度时，程序会显示还需等多久。下列命令使用同一快照和数据库，可以从已完成批次接着下载。首次运行需要联网安装两个额外的归档读取依赖。[公开归档直读说明](https://dynamical.org/api/direct-access/)

```bash
uv run --with icechunk==2.4.1 --with zarr==3.4.2 python \
  -m scripts.fleet_gfs_seven_days download --direct-archive \
  --grid-file ../数据/GFS/场址网格.json \
  --start 2023-12-11 --end-exclusive 2026-10-20
```

## 6. 源码入口和结果复算

复算需准备已有的十台风机原始交付 `.tar`。该档案的 SHA-256 为 `8cd0b6f5736aefddf9b9fb5a275bba61f32c922cb9075a1dcc78c2badcd2e2`。从 `源码/` 执行，先完成第 4 节的 W49 输入导入。

```bash
archive='/实际路径/10台风机SCADA10分钟精度等文件.tar'
uv run python -m scripts.import_fleet_scada "$archive"

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python \
  -m scripts.run_fleet_d1_gfs_turbines > 三模型结果.json

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 uv run python \
  -m scripts.run_fleet_d1_gfs_history_windows > 历史窗口结果.json

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python \
  -m scripts.run_fleet_d1_gfs_turbines --target-day 2025-10-21 --model lightgbm > F01样例日十机预测.csv
```

三模型命令比较加权功率曲线、物理曲线和 LightGBM。历史窗口命令比较只用单点历史功率，以及添加原始 2、5、10 天历史的 LightGBM。可用 `--workers` 和 `--threads` 控制后者的并发。样例日预测导出包含十台风机，按 `turbine=F01` 筛选即可。原结果采用 GFS 18Z 在目标日当天的风速和风向。新增的温湿压及后续预报时效作为新增数据列保存，原结果按登记配置复算。算法参数、时间边界和字段映射见 `configs/fleet_d1_gfs_turbines.json`、`configs/fleet_d1_gfs_history_windows.json` 和 W49 详报。
