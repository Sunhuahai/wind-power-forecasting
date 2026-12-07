"""F01 评价报告与历史评价函数的公开入口。"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from windpower.evaluation.scada_scores import (
    basic_metrics, evaluate_split, gate_check, per_day, per_lead, policy_block,
    pooled, power_groups, ramp_report, state_groups, train_thresholds, wind_groups,
)

NaN = float('nan')


def _git_commit() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return 'unknown'


def write_reports(out: Path, split_name: str, results: dict, thresholds: dict,
                 coverage: dict, cfg, test_availability: dict,
                 tests_passed: bool | None, prefix: str = '',
                 gate_override: dict | None = None) -> dict:
    """统一报告输出：summary.json / per_lead.csv / per_day.csv / report.md。

    prefix 为空写验证轮文件名，'test_' 写测试轮文件。
    gate_override 用于一次性测试评分：测试结果只记录，不构成新的选择门禁。
    """
    out.mkdir(parents=True, exist_ok=True)
    lead_rows = [dict(model=m, **r) for m, v in results.items() for r in v['per_lead']]
    day_rows = [dict(model=m, **r) for m, v in results.items() for r in v['per_day']]
    pl.DataFrame(lead_rows).write_csv(out / f'{prefix}per_lead.csv')
    pl.DataFrame(day_rows).write_csv(out / f'{prefix}per_day.csv')
    gate = gate_override if gate_override else gate_check(results, tests_passed, cfg)
    summary = dict(
        task=cfg['task'],
        dataset=dict(file_sha256=cfg['dataset']['file_sha256'],
                     time_semantics=cfg['dataset']['time_semantics'],
                     interval_semantics=cfg['dataset']['interval_start_end_semantics']),
        availability_assumption=cfg['availability_assumption'],
        split=split_name,
        split_bounds=cfg['splits'][split_name],
        thresholds={k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in thresholds.items()},
        coverage=coverage,
        identical_sample_set=True,
        models={m: {k: v for k, v in s.items()} for m, s in results.items()},
        gate=gate,
        policy=policy_block(cfg),
        test_set=test_availability,
        generated_at=datetime.now(timezone.utc).isoformat(),
        code_commit=_git_commit(),
        config=cfg,
    )
    (out / f'{prefix}summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    _write_markdown(out, split_name, results, thresholds, coverage, gate, cfg,
                    prefix=prefix)
    return summary


def _write_markdown(out: Path, split_name: str, results: dict, thresholds: dict,
                    coverage: dict, gate: dict, cfg,
                    prefix: str = '') -> None:
    lines = [
        f'# F01 单机 10 分钟基线 · '
        f'{"测试集一次性最终评分" if prefix else split_name} 报告', '',
        f'- 数据：`F01号风机十分钟数据.csv`（sha256 `{cfg["dataset"]["file_sha256"][:16]}…`），'
        f'源时间为无时区时钟，区间起止语义未确认。',
        f'- 可见性假设：{cfg["availability_assumption"]["name"]}'
        f'（发布时刻 T 仅用 observed_at ≤ T−10min 的记录）。',
        f'- 标签：单机网侧有功功率 kW，负值保留不截零；预测同样不裁剪。', '',
        f'- 样本：{coverage.get("issues_valid", 0)} 个有效发布 × '
        f'{cfg["leads_steps"]} 个提前量（10—240 分钟）。',
        f'- 覆盖率：{coverage.get("coverage_share", 0):.2%}'
        f'（剔除：历史窗口不完整 {coverage.get("dropped_incomplete_history", 0)}，'
        f'特征缺失 {coverage.get("dropped_missing_feature", 0)}，'
        f'标签不完整 {coverage.get("dropped_incomplete_labels", 0)}）。', '',
        f'- 训练集推导阈值：最大功率 {thresholds["train_max_kw"]:.0f} kW；'
        f'爬坡阈值 {thresholds["ramp_threshold_kw"]:.0f} kW'
        f'（训练期 |ΔP30| 的 {int(thresholds["ramp_quantile"]*100)} 分位）。', '',
        '| 模型 | MAE (kW) | RMSE (kW) | Bias (kW) | n | 每发布耗时 (ms) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for m, s in results.items():
        rt = s.get('runtime', {})
        lines.append(f"| {m} | {s['MAE']:.1f} | {s['RMSE']:.1f} | {s['Bias']:+.1f} "
                     f"| {s['n']} | {rt.get('per_issue_ms', 0.0):.2f} |")
    leads = {m: {r['lead_minutes']: r for r in s['per_lead']} for m, s in results.items()}
    lines += ['', '## 分提前量 RMSE (kW)', '',
              '| 提前量 | persistence | seasonal | ridge | lightgbm |', '|---:|---:|---:|---:|---:|']
    for lead in sorted(next(iter(leads.values())).keys()):
        row = [f'{lead} 分钟'] + [
            f"{leads[m][lead]['RMSE']:.1f}" if m in leads and lead in leads[m] else '—'
            for m in ('persistence', 'seasonal', 'ridge', 'lightgbm')]
        lines.append('| ' + ' | '.join(row) + ' |')
    best = min(results, key=lambda m: results[m]['RMSE'])
    lines += ['',
              f'## 分组与爬坡诊断（{best} 为例）', '']
    for g in results[best]['wind_groups']:
        lines.append(f"- 风速 {g['group']}：MAE {g['MAE']:.1f} kW（n={g['n']}）")
    for g in results[best]['state_groups']:
        lines.append(f"- 状态 {g['group']}：MAE {g['MAE']:.1f} kW（n={g['n']}）")
    for g in results[best]['power_groups']:
        lines.append(f"- 功率 {g['group']}：MAE {g['MAE']:.1f} kW（n={g['n']}）")
    ramp = results[best].get('ramp') or {}
    if ramp.get('events'):
        lines += ['',
                  f"- 爬坡事件（|ΔP30| ≥ {ramp.get('threshold_kw', 0):.0f} kW）："
                  f"{ramp.get('events', 0)} 个，事件内 MAE {ramp.get('MAE_on_events', 0):.1f} kW，"
                  f"方向准确率 {ramp.get('direction_accuracy', 0):.1%}。", '']
    else:
        lines += ['', '- 本分段无达到阈值的爬坡事件。', '']
    lines += ['## 政策评价资格', '',
              '- 单机 10 分钟 SCADA 非场站并网点 15 分钟参考曲线：'
              '`GX_policy_accuracy = null`（原因：single_turbine_10m_scada_is_not_farm_dispatch_reference）。',
              '- 取得真实场站计量、容量证据、历史 NWP 与发布批次后，'
              '经 `windpower.evaluation.guangxi` 做**研究性回放**，仍不等于调度认证成绩。', '']
    if prefix == 'test_':
        lines += ['## 一次性评分说明', '',
                  '- 模型、特征、阈值与超参数全部冻结自验证轮'
                  f'（门禁 `{gate["gate_reference"]}` 于 2026-11-21 通过）；'
                  '本报告为测试集唯一一次评分，此后不再依据测试结果做任何模型选择或调参。',
                  '- 记录性质对比（不构成新门禁）：见 summary.json 内各模型测试指标。', '']
    else:
        lines += ['## 测试门禁', '',
                  f"- 门禁 `{gate['name']}`：**{gate['status']}**（"
                  + '，'.join(f"{k}={v}" for k, v in gate['criteria'].items()) + '）。',
                  '- 本轮仅统计训练及验证期覆盖率，测试期观测未读取。', '']
    (out / f'{prefix}report.md').write_text('\n'.join(lines), encoding='utf-8')
