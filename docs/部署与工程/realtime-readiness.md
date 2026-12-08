# 实时预测准备的历史记录

2026-11-20 在 Omarchy 上对 GEFCom2014 冻结推理链完成 42,432 行逐行对照。最大差为 1.9×10⁻¹⁴，合并 RMSE 为 0.15600984846。模型清单见 [manifest.json](../../models/wind_v1/manifest.json)，验收入口见 [verify_serving_replay.py](../../scripts/archive/gefcom2014/verify_serving_replay.py)。

当时的草拟流程和环境记录可用 `git show 494e40f:docs/部署与工程/realtime-readiness.md` 核对。十机研究进度与业务评估所需数据见[当前研究状态](../README.md#当前研究状态)和[场站数据契约](guangxi-operational-storage.md)。
