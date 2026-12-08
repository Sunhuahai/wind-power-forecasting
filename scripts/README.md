# 实验脚本

F01 单机工作流见 [项目 README](../README.md)，十机结果和对应脚本见 [文档索引](../docs/README.md)。

七天 GFS 的下载、风字段补取、CSV 导入和 W49 复算见[操作说明](../docs/部署与工程/GFS七天预报下载入库与复算.md)。

十机实验入口调用 [windpower.fleet](../src/windpower/fleet/)，原脚本路径仍可运行。

旧 GEFCom2014 脚本已集中到 [archive/gefcom2014](archive/gefcom2014/)。`run_kpower_ablation.py` 由 `tests/test_kpower_ablation.py` 按文件路径导入，暂留原位。逐轮结果和注册表见 [GEFCom2014 归档](../docs/归档/gefcom2014/README.md)，越界与作废实验见 [脚本归档](archive/README.md)。
