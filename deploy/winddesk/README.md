# WindDesk 开发者接入指南

**先完整解压到可写目录。Windows 双击 START.cmd，或用 Python 3.10+ 依次运行下面两条命令。** 这一步离线运行，不安装依赖，不读业务数据库，不改原软件。两行 PASS 后会打印两套算法的首末功率点、日发电量和历史达标率。日期和气象来自固定样例。

```sh
python check.py
python demo.py
```

| 你的目标 | 需要的文件 | 入口 |
|---|---|---|
| 增加日前算法菜单和结果曲线 | winddesk_adapter.py、wind_inference.py、model.json 放在一起 | 下方示例和 demo.py |
| 在其他语言中调用 | 同上，另配 Python 解释器 | adapter-input.json 和下方进程协议 |
| 让采集端自动提供输入 | 保留完整目录，安装 requirements.txt | INTEGRATION.md 第 2 节 |
| 研究超短期、日前和中期训练 | windpower、configs 和 requirements-research.txt | INTEGRATION.md 第 3 节 |
| 对照底层数据字段、校准和验证结果 | example.json、expected.json、validation.json | 本文后半部分 |

## 在原软件里接三处

这是独立接口，以下为接入示例。宿主软件的按钮、数据表和图表由原开发者绑定。无需修改原模型加载器，也无需把文件改名成 .wdmodel。

1. **菜单**　进入日前页时调用 `algorithms()`，显示 name、保存 id。只在场站合计模式启用，单机、超短期和中期页面保持原逻辑。
2. **预测按钮**　在后台工作线程调用下方函数。首次联调用 demo.py。真实出报传软件选择的目标日、所选算法 id 和采集端 output 目录的绝对路径。每次切换日期或算法先清空旧曲线，完成时再核对当前选择，丢弃迟到的旧请求。
3. **结果页**　横轴用 points 中的 time，纵轴用 mw。界面用 kW 时乘 1000。显示 confidence_text，标注“10 分钟研究代理”。保存起报、收到、出报三个时刻及算法 id。不要在页面打印原始请求、场站标识、格点或完整异常。

```python
from winddesk_adapter import ForecastError, algorithms, from_collection

menu = algorithms()

def on_forecast(output_dir, selected_id, selected_day):
    try:
        result = from_collection(output_dir, selected_id, target_day=selected_day)
    except ForecastError as exc:
        return {"points": [], "status": exc.code, "confidence_text": "暂无结果"}
    return result
```

`from_collection` 按目标日读取 output/YYYY-MM-DD/request.json，使用本地模型重新计算。默认用当前北京时间判定数据是否已收到。历史回放必须显式传入当时的 `as_of`（带时区 ISO 时间），且输入应来自当时的真实存档。主动传气象时调用 `run(request, selected_id, target_day=selected_day, as_of=decision_time, minutes=60)`。外层算法和步长优先于 request 中的同名项。软件负责确定目标日，禁止用样例日期或最近一次成功日期替代。

## 其他语言调用

以下命令在 Windows **cmd.exe** 的解压目录中执行。第一条列菜单，第二条模拟一次单算法调用。

```bat
py -3 winddesk_adapter.py --list
py -3 winddesk_adapter.py < adapter-input.json > series.json
```

正式调用时启动独立 Python 进程，参数传脚本绝对路径。按 adapter-input.json 将一份 UTF-8 JSON 写入 stdin 后关闭输入，同时读取 stdout 和 stderr。建议设置 15 秒超时。成功退出码 0，stdout 为一份 JSON。失败退出码 2，stderr 为含 code 和 message 的 JSON。其他退出码、超时或解析失败按运行环境故障处理。打包版软件不应假设自身 exe 可充当 Python 解释器。若在 Python 工程内直接导入，打包时将 model.json 当作数据文件放在 wind_inference.py 所在目录。

| code | 软件动作 |
|---|---|
| NOT_READY / UNAVAILABLE | 显示“等待气象”，下轮采集完成后重试 |
| DAY / TIME | 核对目标日、接收时间和时区，暂停出报 |
| FORMAT / INPUT | 核对 JSON、18Z 批次、24 个连续时次和 100 米 U/V 风分量 |
| ALGORITHM / INTERVAL | 重新读取菜单，步长用整数 60 或 15 |
| READ / MODEL | 检查文件权限和完整性，重新解压后跑 check.py |

## 联调验收

- 两个菜单项分别与 expected.json 的同名曲线逐点一致。底层接口用 stamps 和 power 两个数组，接入层将它们配成 points。
- 60 分钟返回 24 点。15 分钟返回 96 点，按小时保持，日发电量相等。日发电量 MWh 为功率之和乘以分钟步长再除以 60。
- 删除任一小时、选择错误日期或把出报时间提前至接收前，均应无曲线。历史样本不足显示“样本不足”，禁止用 0% 替代。
- 首次联调只做并排展示。现场比较需使用同场站、同截止时刻、相同时间点与实测口径。可信度不能直接解释为明日准确率。

本包面向授权开发者。配置和模型包含场站适配信息，请勿直接放到网站静态目录或转发给演示访客。

## 底层预测接口

目标是让软件在本机计算十机合计功率和预测可信度。包内有已拟合的数值参数，运行只需 Python 3.10 或更新版本的标准库。不联网，不加载 pickle，无需 Python 科学计算库或显卡。适用于 QK 十机指定格点。换场站须重新训练和校准。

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
