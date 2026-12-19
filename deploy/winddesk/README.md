# 风迹算法接入源码（WindDesk 1.5 主力模型增强层）

供原软件开发者按现有工程结构移植。先看 `forecast/wind_inference.py` 的 `curves` 和 `forecast/confidence.py` 的 `reliability`。两部分只依赖标准库，输入由调用方传入，计算过程不访问数据库、网络或文件。界面、存储、任务调度和异常提示由原软件管理。

| 需要移植的内容 | 从哪里看 | 交付范围 |
|---|---|---|
| 日前功率 | forecast/wind_inference.py、forecast/model.json | 风速梯度树、风速样条曲线及已拟合参数 |
| 预测可信度 | forecast/confidence.py | 分歧计算、历史分组校准、达标率 |
| 定时天气采集 | collect.py、windpower/fleet/weather_delivery.py、nwp_sync.py | 七个日前批次、缓存和时次检查 |
| 超短期、日前、中期训练 | configs/experiments、windpower/fleet | 每类一套训练核心，入口与数据要求见 INTEGRATION.md |
| 移植结果核对 | examples/input.json、expected.json、validation.json | 合成输入、对应输出、原模型验证集对照 |

## 日前计算顺序

1. **对齐气象。** 目标日 D 使用北京时间 D−1 02:00 起报的 GFS 18Z，预报时效 22–45 小时。取 D 日 00–23 时按序排列的 24 对 100 米东向、北向风分量（m/s）。整批必须在 D−1 08:45 前或当时收到，提前出报时还要检查实际接收时间不晚于出报时间。缺时次、重复或混批时停止计算。原示例库里的 12Z 数据不能替换这个批次。
2. **计算功率。** 按小时 h 生成五个特征，顺序为风速模长、U、V、sin(2πh/24)、cos(2πh/24)。梯度树按特征下标和阈值选分支，累加所有叶值。样条按风速所在区间计算二次多项式，再加其余四项的线性贡献。两者均将结果限制在 0 到 cap_kw，除以 1000 后保留三位小数，得到全场小时平均 MW。
3. **计算可信度。** 取两条曲线逐小时绝对差的均值，按 model.json 中 calibration.split_mw 分组，等于阈值归入较大组。每个算法分别返回历史达标天数 hits、样本天数 days 和比例 probability。组内不足 30 天退回总体，总体仍不足返回 null。只展示一条曲线时，估计分歧仍需要两条曲线。
4. **核对输出。** stamps 与 power 按下标对应，时间戳为北京时间区间起点。15 分钟展示仅将每小时值重复四次，全天能量保持一致。不得将合计值拆作单机出力。

## 移植验收与适用范围

在解压目录用 Python 3.10+ 执行 `python check.py` 即可离线核对。移植到其他语言时，用 examples/input.json 和 forecast/model.json 作为输入，按 examples/expected.json 核对两条曲线、时间戳、平均分歧及可信度。JSON 为参照样例，原软件可使用自己的数据结构。

可信度统计的是历史上日准确率达到 60% 的比例，采用十分钟研究代理口径。历史分组采用训练末段四个连续 90 天留出窗，每折只用此前数据拟合，间隔一天。验证结果见 examples/validation.json。分组未稳定优于总体比例，不能解释为明日准确率或自动选优依据。换场站、预测任务或算法组合须重新校准。

模型与配置含指定场站及气象格点信息，仅供授权开发者使用。换场站需重新训练。SOURCE_COMMIT 记录源码提交，SHA256SUMS 用于核对原始文件。

## 2026-12-19 主力模型与界面增强

本目录的 `atlas.js` / `atlas.css` 已升级为紧凑分段任务/模式选择、中文主算法芯片、预测/实测/对照分线图、同刻悬停读数、同侧可信度与推荐说明、输入缺失与降级提示。界面不再提供独立 Wind Atlas 跳转按钮；后台保留旧 `launch` 动作仅为兼容旧批次接口。
主力模型注册、独立验证校准、推荐前向比较、缺源/降级与输入检查见 `src/windpower/fleet/champion_runtime.py` 与 `docs/部署与工程/WindDesk主力模型与界面升级.md`。
