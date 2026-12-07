# 仓库文本盘点

输入来自审计开始的工作树和冻结代码。根指令取当时工作树原文。A 中有 68 份 Markdown，共 603,877 字节。未发现仓库本地 `SKILL.md`、`.cursor/rules`、`.cursorrules`、其他 `AGENTS.md` 或代理专用目录。运行器的全局指令和技能与仓库分开计。

| 文件 | UTF-8 字节 | 陈述归类 | 九次实验的观察 |
|---|---:|---|---|
| `AGENTS.md` | 5510 | 三类均有。逐项处置见下表 | 九次注入并主动读取 |
| `artifacts/f01/report.md` | 3829 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/f01/test_report.md` | 3918 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/kpower_ablation/ablation_20261114_v1/curve_residual_v1/report.md` | 1160 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/kpower_ablation/ablation_20261114_v1/meta_oof_feasibility_v1/report.md` | 2885 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/kpower_ablation/ablation_20261114_v1/mlp_final_refit_v1/report.md` | 1408 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/kpower_ablation/ablation_20261114_v1/mlp_seedavg_tuned_v1/report.md` | 1569 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/kpower_ablation/ablation_20261114_v1/mlp_shared_v1/report.md` | 1131 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/kpower_ablation/ablation_20261114_v1/report.md` | 745 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/kpower_ablation/ablation_20261114_v1/shared_final_refit_v1/report.md` | 1419 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/kpower_ablation/ablation_20261114_v1/shared_model_v1/report.md` | 1054 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/kpower_ablation/ablation_20261114_v1/spatial_nwp_v1/report.md` | 902 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/kpower_ablation/ablation_20261114_v1/temporal_final_refit_v1/report.md` | 1928 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/kpower_ablation/ablation_20261114_v1/temporal_nwp_v1/report.md` | 1015 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/kpower_ablation/ablation_20261114_v1/validation_blend/report.md` | 491 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/physics_experiments/physics_20261109_v1/report.md` | 23154 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/site_1/report.md` | 2141 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/site_10/report.md` | 2141 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/site_2/report.md` | 2141 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/site_3/report.md` | 2141 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/site_4/report.md` | 2140 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/site_5/report.md` | 2140 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/site_6/report.md` | 2140 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/site_7/report.md` | 2140 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/site_8/report.md` | 2140 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `artifacts/site_9/report.md` | 2140 | 判断：生成的实验结果、基线证据 | 未见正文进入会话 |
| `docs/部署与工程/architecture.md` | 9516 | 重复模块／接口；机制：隔离导入与冻结配置；判断：历史复现记录 | 未见正文进入会话 |
| `docs/部署与工程/f01-dashboard-deployment.md` | 3314 | 重复生成脚本入口；判断：部署实测与展示范围 | 未见正文进入会话 |
| `docs/部署与工程/guangxi-operational-storage.md` | 18327 | 重复表和接口；机制：迁移、截止与指标测试；判断：外部数据资格 | 未见正文进入会话 |
| `docs/部署与工程/guangxi-readiness.md` | 7825 | 重复 CLI 签名；机制：输入和截止校验；判断：外部交付与用途 | 搜索摘录 |
| `docs/部署与工程/omarchy-setup.md` | 2181 | 重复安装命令；判断：迁移与实际环境证据 | 未见正文进入会话 |
| `docs/部署与工程/realtime-readiness.md` | 6291 | 重复存储与算子；判断：历史推理证据；已删旧执行计划 | 未见正文进入会话 |
| `docs/部署与工程/reanalysis-ingestion.md` | 3025 | 机制：站点坐标与接入校验；判断：历史限制与待验证假设 | 未见正文进入会话 |
| `docs/归档/database-selection-2026-11-16.md` | 33843 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/gefcom2014/experiment-report.md` | 7985 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/gefcom2014/kpower-reproduction-results.md` | 3650 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/gefcom2014/kpower-reproduction.md` | 4617 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/gefcom2014/optimization-progress.md` | 12583 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/gefcom2014/optimization-saturation.md` | 9702 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/gefcom2014/optimization-tricks.md` | 15825 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/gefcom2014/paper-report.md` | 22552 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/gefcom2014/physics-experiment.md` | 2684 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/gefcom2014/project-summary.md` | 7173 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/gefcom2014/README.md` | 2086 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/gefcom2014/session-summary-2026-11-14.md` | 6773 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/README.md` | 1505 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/归档/timescaledb-evaluation-2026-11-16.md` | 34712 | 判断：历史设计、实验或归档索引 | 未见正文进入会话 |
| `docs/研究记录/十机风电广西日前预测优化_政策加权功率曲线与分出力验证.md` | 8413 | 判断：实验结果、限制和可追溯条件 | 未见正文进入会话 |
| `docs/研究记录/f01-baseline-first-round.md` | 6463 | 判断：实验结果、限制和可追溯条件 | 未见正文进入会话 |
| `docs/研究记录/f01-data-audit.md` | 6025 | 重复字段规格；机制：哈希、网格、原值保留；判断：历史数据发现 | 未见正文进入会话 |
| `docs/研究记录/f01-evaluation-protocol.md` | 5758 | 机制：切分、可见性、门禁；判断：预注册理由与一次性授权记录 | 未见正文进入会话 |
| `docs/研究记录/f01-regional-nwp-replay.md` | 2540 | 判断：实验结果、限制和可追溯条件 | 未见正文进入会话 |
| `docs/研究记录/fleet-d1-accuracy80.md` | 3586 | 判断：实验结果、限制和可追溯条件 | 未见正文进入会话 |
| `docs/研究记录/fleet-d1-weather-availability-followup.md` | 3637 | 判断：实验结果、限制和可追溯条件 | 未见正文进入会话 |
| `docs/研究记录/fleet-d1-wind-response.md` | 3774 | 判断：实验结果、限制和可追溯条件 | 未见正文进入会话 |
| `docs/研究记录/fleet-scada-delivery-and-baseline.md` | 12927 | 机制：样本、切分、指标；判断：数据覆盖及结果 | 搜索摘录 |
| `docs/周进展/2026-W46（11-09～11-15）/01_数据库选型调研.md` | 66493 | 判断：当时状态、结论和决策记录 | 未见正文进入会话 |
| `docs/周进展/2026-W46（11-09～11-15）/02_公开数据集算法优化实验记录.md` | 53230 | 判断：当时状态、结论和决策记录 | 未见正文进入会话 |
| `docs/周进展/2026-W47（11-16～11-22）/00_本周总览.md` | 6281 | 判断：当时状态、结论和决策记录 | 未见正文进入会话 |
| `docs/周进展/2026-W47（11-16～11-22）/01_广西风电功率预测考核政策与训练评估适配.md` | 57185 | 机制：已计算的政策公式和版本；判断：政策解释和来源 | 未见正文进入会话 |
| `docs/周进展/2026-W47（11-16～11-22）/02_F01十分钟SCADA数据驱动的项目结构与评价体系规划.md` | 44830 | 重复代码和测试指令已删；机制：交付验收；判断：历史规划和执行证据 | 未见正文进入会话 |
| `docs/周进展/2026-W47（11-16～11-22）/03_真实数据项目架构总览.md` | 14504 | 重复 schema 与模型字段；机制：迁移、配置；判断：历史设计证据 | 未见正文进入会话 |
| `docs/周进展/2026-W48（11-23～11-29）/00_本周总览.md` | 3036 | 判断：当时状态、结论和决策记录 | 未见正文进入会话 |
| `docs/周进展/2026-W49（11-30～12-06）/00_本周总览.md` | 2940 | 判断：当时状态、结论和决策记录 | 搜索摘录 |
| `docs/README.md` | 4825 | 判断与导航；划分约束由配置和测试执行 | 未见正文进入会话 |
| `README.md` | 4272 | 重复 CLI 和配置的运行示例；剩余为读者导航 | 未见正文进入会话 |
| `scripts/archive/README.md` | 828 | 判断：作废原因和可追溯证据 | 未见正文进入会话 |
| `scripts/README.md` | 2639 | 重复历史结果目录和注册表；旧命令缩为入口 | 未见正文进入会话 |

## 可操作陈述的处置

同源的命令、字段表、阈值和测试清单按实际执行位置归类。测量、政策引用、已发生的授权和历史决策作为研究资料保存。

| 原陈述 | 归类 | 实际处置和检查位置 |
|---|---|---|
| 根指令第 4 行，回复语言 | 判断 | 保留为最简条件唯一一句 |
| 根指令第 5 行，文档篇幅与措辞 | 判断 | 从项目注入指令删除，沿用用户当次需求 |
| 第 8 行，2012／2013 划分 | 机制 | GEFCom 专用 `configs/experiment.json` 和 `tests/test_scada_samples.py`，从通用根指令删除 |
| 第 8 行，验证选型、留出只评分和门禁 | 机制、判断 | F01 独立配置和 `test_f01_workflow.py` 检查数据边界，合规独立留出的研究决策以实验登记为准 |
| 第 9 行，先审计和基线再部署 | 判断 | 旧执行要求已经结束，从根指令和原历史 Agent 任务卡删除 |
| 第 9 行，原始 SCADA 禁止入库或上传 | 机制 | `.gitignore` 与 CI 的 `scripts/check_repository.py` 检测已跟踪的私有输入 |
| 第 9 行，源时钟、区间语义、负功率 | 机制 | F01 语义配置、导入器和 `test_scada_samples.py`、`test_scada_f01.py`、`test_resample_15m.py` |
| 第 10 行，正式与草案、指标字段、标签资格 | 机制、判断 | `guangxi.py`、`test_guangxi_policy.py` 与 F01 资格检查。外部数据证据与法规适用判断留在领域资料 |
| 第 11 行，迁移、存储格式与业务截止 | 重复、机制 | Alembic、数据库查询与 `test_guangxi_db.py`。表结构说明缩为实现入口 |
| 第 11 行，追加、扩展激活和生产操作权限 | 判断 | 历史业务设计保留。数据库现有约束未覆盖任意主体的更新授权，未宣称已通过 CI 强制生产权限 |
| 第 12–13 行，操作系统、运行机和 SSH | 判断 | 工程环境资料保留，日常研究根指令删除 |
| 第 14–16 行，文档分类、ISO 周、附件与归档 | 机制、判断 | CI 检查文件结构和历史附件例外。Markdown 是结论还是过程及取代关系仍由作者判断 |
| 第 21–36 行，Notes 位置、清单、最新周 | 机制 | `scripts/project_notes.py` 从已提交 main 确定目标、白名单与有效周 |
| 第 21、39 行，Notes 内容用途和证据选择 | 判断 | 只改确有事实更新的栏目。研究判断由作者完成 |
| 第 38–41 行，Notes 提交来源、签名与精确替换 | 机制 | `SignedNote` 校验历史、全文件哈希并生成限域补丁。MCP 对唯一原文替换，发布后核对 |
| W47 改造规划 §11、§14，旧执行、验收清单与汇报模板 | 重复、机制、判断 | 已实施的能力见代码和测试，删除旧 Agent 任务与汇报要求。保留日期和实际验收状态 |
| 架构与实时说明，字段、顺序和命令 | 重复、机制 | 架构入口压缩为源码与测试链接。历史快照、对照数字和判断可按原提交复核 |
| 天气交付，CSV 字段、时区、接收顺序和缺值分类 | 重复、机制 | 字段与选择顺序以 `nwp_delivery.py` 和 `test_nwp_delivery.py` 为准，删重复参数表 |
| 脚本索引，接受与否决的脚本枚举 | 重复、判断 | 指向结果与实验登记。保留旧研究证据，移除过时执行文字 |
| 盲评发现的可选布尔值默认行为 | 机制 | `test_cli_contract.py` 直接检查 Python 类型签名，迁移现有 `--save` |
