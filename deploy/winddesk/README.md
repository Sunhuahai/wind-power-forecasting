# 广西十机风电预测 · WindDesk 接入包

先看 INTEGRATION.md。内容分为可直接调用的日前预测与可信度、定时气象采集、三类任务的优选训练核心。以下说明针对可直接运行的日前预测。

目标是让软件在本机计算十机合计功率和预测可信度。包内有已拟合的数值参数，运行只需 Python 3.10 或更新版本的标准库。不联网，不加载 pickle，无需 Python 科学计算库或显卡。适用于 QK 十机指定格点。换场站须重新训练和校准。

## 一分钟验收

先完整解压。在当前目录打开终端执行以下命令。Windows 可将 python 换为 py -3。

```sh
python check.py
python wind_inference.py example.json > result.json
```

第一条输出 PASS。第二条的 JSON 应与 expected.json 按字段相同。样例用合成风场，仅用于接口验收。SHA256SUMS 列出文件摘要，SOURCE_COMMIT 记录代码来源。模型随包发布，接入时请保持 wind_inference.py 和 model.json 在同一目录。

## 接入 WindDesk

1. 在日前模型菜单增加“风速梯度树”和“风速样条曲线”，稳定标识分别为 LightGBM 和 Spline。把它们接到独立的 Python 调用分支。不要交给原有的 .wdmodel 校验器。
2. 读取带起报时刻的 GFS 原始向量，按 example.json 组织请求。可直接 import，也可以用子进程将一份 UTF-8 JSON 写入标准输入。标准输出是一份 JSON，失败时退出码 2，错误写到标准错误。超时或拒绝时应明确标记失败，不用零值替代。
3. 使用返回的 stamps 和 power 作为同一批次的时间与功率，保存模型标识、输入批次和可信度。仅返回十机总和，禁用单机切换，不要按容量拆成单机。建议默认显示小时曲线。
4. 单独调用某一模型时内部仍计算另一条曲线以估计分歧。外部系统可自行保存置信统计，不应据此自动切换生产模型。

```python
import json
from pathlib import Path
from wind_inference import predict

request = json.loads(Path("example.json").read_bytes())
request.update(algorithm="LightGBM", minutes=15)
result = predict(request)
item = result["forecasts"]["LightGBM"]
print(item["name"], len(item["power"]), item["confidence"])
```

## 数据契约

| 字段 | 要求 |
|---|---|
| station / source / grid | QK / GFS_18Z / [24.75, 109.75]，纬度在前 |
| target_day | 北京时间目标日期 D，YYYY-MM-DD |
| issued_at | D−1 北京时间 02:00，即 D−2 UTC 18Z |
| received_at | 整批最后一个时次实际收到的时间，不晚于 D−1 北京时间 08:45。当天更早出报时必须确认当时已收到整批 |
| hours | 严格按 D 日 00 至 23 点排序的 24 项，预报时效 22–45 小时，不能混用批次 |
| valid_at / u100 / v100 | 带时区的有效时间，100 米向东和向北风分量，单位 m/s |
| algorithm / minutes | all、LightGBM 或 Spline，默认 all。60 或 15，默认 60 |
| stamps / forecasts | 北京时间区间起点和按算法区分的结果。power 单位 MW，按时段平均，区间左闭右开 |
| method | hourly 表示小时均值。hourly_hold 在每小时内重复四次，保留能量，未增加预测信息，不能当作原生 15 分钟预测 |
| confidence | probability 为 0–1 的历史达标频率，样本不足时为 null。days 和 hits 给出分母与分子，group 为模型分歧组 |

**数据兼容提醒**　原 WindDesk 示例库中的 12Z 预报不满足本包的 18Z 契约。请向采集端索取相应批次。没有真实接收时间时不要伪填。历史回放必须使用当时可获得的数据。

## 可信度含义与限制

风速梯度树使用 LightGBM，风速样条曲线使用二次样条和岭回归。两者均以中心格点的风速、U/V 和时刻预测十机小时均值，忽略临时限电和停机。训练参数摘要见 configs/experiments/forecast.json。

对每个完整日，将小时均值重复到对应的六个十分钟点。使用十机总实测和训练窗十分钟最大总功率 C，计算 1 − sqrt(mean(((预测 − 实测) / max(实测, 0.2C))²))。达到 60% 记一次达标。此为研究代理，不代表正式场站考核。

在训练期末尾做四个连续 90 天的时间折，每折仅拟合此前数据，留出一天间隔。按两条曲线的日平均绝对差在历史中位数处分组，返回本组达标比例。少于 30 天退回总体，仍不足则不报概率。两个模型可能同时出错。验证期对分组的支持有限，详见 validation.json，Brier 分数越低越好。该值不等于明日准确率，也不代表超过另一模型的概率。

如已有两套第三方算法的成对曲线，可独立复用下列函数。须按场站、任务、提前量及达标定义分别建表，仅使用本次起报前已完整回填的历史日。两条曲线须使用同一时间网格和 MW 单位。请勿套用随包的日前校准表。

```python
from wind_inference import difference, calibrate, reliability

def estimate(history, today_a, today_b):
    # history 每项为两条历史曲线及各自达标标记，标记为 bool
    table = calibrate([(difference(a, b), {"A": ok_a, "B": ok_b})
                       for a, b, ok_a, ok_b in history])
    return reliability(table, difference(today_a, today_b))
```

本节接口只运行两套日前纯气象模型。其他训练核心和采集程序详见 INTEGRATION.md。
