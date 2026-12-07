"""F01 单机评价：基础指标、分组诊断、爬坡、覆盖、运行耗时与政策资格控制。

所有模型在同一有效样本集合上配对比较；分组阈值与爬坡阈值只用训练集推导，
方法预注册于 configs/f01_experiment.json，不因验证/测试结果调整。
单机 10 分钟数据不具广西政策评价资格：政策字段输出 null 与原因，
不得以 0 分或其他虚构值替代（0 分是政策计算结果，缺数据是无法评价）。
"""
from __future__ import annotations

import numpy as np
import polars as pl

def basic_metrics(actual, prediction) -> dict:
    a = np.asarray(actual, float)
    p = np.asarray(prediction, float)
    error = p - a
    return dict(MAE=float(np.mean(np.abs(error))),
                RMSE=float(np.sqrt(np.mean(error ** 2))),
                Bias=float(np.mean(error)), n=int(len(error)))


def pooled(frame) -> dict:
    return basic_metrics(frame['actual_kw'], frame['prediction_kw'])


def per_lead(frame) -> list[dict]:
    rows = []
    for (lead,), part in frame.group_by(['lead_minutes']).__iter__():
        rows.append(dict(lead_minutes=int(lead), **basic_metrics(
            part['actual_kw'], part['prediction_kw'])))
    return sorted(rows, key=lambda r: r['lead_minutes'])


def per_day(frame) -> list[dict]:
    days = frame.with_columns(pl.col('valid_at').dt.date().alias('_day'))
    rows = []
    for (day,), part in sorted(days.group_by(['_day']).__iter__()):
        rows.append(dict(date=str(day),
                         n_issues=part['issue_at'].n_unique(),
                         **basic_metrics(part['actual_kw'], part['prediction_kw'])))
    return rows


def wind_groups(frame, bins: list[float]) -> list[dict]:
    edges = [-np.inf, *bins, np.inf]
    labels = []
    for i in range(len(edges) - 1):
        lo = '' if np.isneginf(edges[i]) else f"{edges[i]:g}"
        hi = '' if np.isinf(edges[i + 1]) else f"{edges[i+1]:g}"
        labels.append(f"{lo}~{hi}")
    out = []
    f = frame.drop_nulls('diag_wind_ms').filter(pl.col('diag_wind_ms').is_finite())
    if not f.height:
        return out
    codes = np.digitize(f['diag_wind_ms'].to_numpy(), bins, right=False)
    for i, label in enumerate(labels):
        part = f.filter(pl.Series(codes) == i)
        if part.height:
            out.append(dict(group=f'wind_ms_{label}', **basic_metrics(
                part['actual_kw'], part['prediction_kw'])))
    return out


def state_groups(frame) -> list[dict]:
    rules = {
        'generating': pl.col('diag_gen_h') > 0,
        'not_generating': pl.col('diag_gen_h') == 0,
        'fault': pl.col('diag_fault_h') > 0,
        'maintenance': pl.col('diag_maint_h') > 0,
        'env_abnormal': pl.col('diag_env_abn_h') > 0,
    }
    out = []
    for name, cond in rules.items():
        part = frame.filter(cond)
        if part.height:
            out.append(dict(group=f'state_{name}', **basic_metrics(
                part['actual_kw'], part['prediction_kw'])))
    return out


def power_groups(frame, train_max_kw: float, low_fraction: float, high_fraction: float) -> list[dict]:
    low_cut = low_fraction * train_max_kw
    high_cut = high_fraction * train_max_kw
    rules = {
        'negative': pl.col('actual_kw') < 0,
        'zero': pl.col('actual_kw') == 0,
        'low': (pl.col('actual_kw') > 0) & (pl.col('actual_kw') <= low_cut),
        'normal': (pl.col('actual_kw') > low_cut) & (pl.col('actual_kw') <= high_cut),
        'high': pl.col('actual_kw') > high_cut,
    }
    out = []
    for name, cond in rules.items():
        part = frame.filter(cond)
        if part.height:
            out.append(dict(group=f'power_{name}', **basic_metrics(
                part['actual_kw'], part['prediction_kw'])))
    return out


def ramp_report(frame, threshold_kw: float) -> dict:
    """爬坡事件按 |目标前 30 分钟实际变化| >= 训练集 95 分位阈值（预注册）。"""
    f = frame.drop_nulls('diag_dp30_kw')
    events = f.filter(pl.col('diag_dp30_kw').abs() >= threshold_kw)
    if not events.height:
        return dict(threshold_kw=threshold_kw, events=0)
    pred_change = np.asarray(events['prediction_kw'], float) - np.asarray(events['p_lag1'], float)
    actual_change = np.asarray(events['actual_kw'], float) - np.asarray(events['p_lag1'], float)
    direction = np.sign(pred_change) == np.sign(actual_change)
    return dict(threshold_kw=round(float(threshold_kw), 2), events=events.height,
                event_share=events.height / f.height,
                MAE_on_events=basic_metrics(events['actual_kw'], events['prediction_kw'])['MAE'],
                direction_accuracy=float(np.mean(direction)))


def train_thresholds(train_frame, cfg) -> dict:
    """只用训练集推导的预注册阈值：功率分组边界与爬坡阈值。"""
    ramp = cfg['evaluation']['ramp']
    # 30 分钟目标变化直接来自构造期保存的 diag_dp30_kw。
    changes = train_frame['diag_dp30_kw'].drop_nulls().abs()
    return dict(
        train_max_kw=float(train_frame['actual_kw'].max()),
        ramp_threshold_kw=float(changes.quantile(ramp['train_abs_change_quantile'])),
        ramp_quantile=ramp['train_abs_change_quantile'],
        low_cut_fraction=cfg['evaluation']['power_group_factors']['low_max_fraction'],
        high_cut_fraction=cfg['evaluation']['power_group_factors']['high_fraction'],
    )


def gate_check(summary_by_model: dict, tests_passed: bool, cfg) -> dict:
    """预注册验证门禁：本轮只报告状态，测试集保持关闭。"""
    if 'persistence' not in summary_by_model or 'lightgbm' not in summary_by_model:
        raise ValueError('Gate requires persistence and lightgbm results')
    pooled_better = (summary_by_model['lightgbm']['RMSE']
                     < summary_by_model['persistence']['RMSE'])
    def _lead_mean(v) -> float:
        leads = [r['RMSE'] for r in v['per_lead']]
        # 无逐提前量证据时不能声称改进。
        return float(np.mean(leads)) if leads else float('inf')
    lead_mean = {m: _lead_mean(v) for m, v in summary_by_model.items()}
    lead_better = lead_mean['lightgbm'] < lead_mean['persistence']
    criteria = {
        'c1_pooled_rmse_beats_persistence': bool(pooled_better),
        'c2_lead_mean_rmse_beats_persistence': bool(lead_better),
        'c3_leakage_and_protocol_tests': bool(tests_passed),
    }
    return dict(name=cfg['gate']['name'], criteria=criteria,
                status='pass' if all(criteria.values()) else 'fail',
                action_on_pass=cfg['gate']['action_on_pass'],
                test_set='locked_this_round')


def policy_block(cfg) -> dict:
    """单机数据政策资格：显式 null，不虚构分数。"""
    return dict(
        asset_level='turbine', target_source='single_turbine_scada_10m',
        eligible=cfg['policy_eligibility']['eligible'],
        GX_policy_accuracy=cfg['policy_eligibility']['GX_policy_accuracy'],
        ineligible_reason=cfg['policy_eligibility']['ineligible_reason'],
        rule_versions=cfg['policy_eligibility']['rule_versions'],
        note=('F01 为单机网侧 10 分钟数据，非场站并网点 15 分钟参考曲线，'
              '且缺容量证据、历史 NWP 与 16 批历史发布版本；'
              '取得真实场站资料后经 guangxi.py 回放，仍属研究性考核复现。'))


def evaluate_split(frame, preds: dict, runtimes: dict, thresholds: dict, cfg) -> dict:
    """对一个数据分段做全模型评价；所有模型使用同一行集合。"""
    results = {}
    for name, pred in preds.items():
        if len(pred) != frame.height:
            raise ValueError(f'{name}: prediction length {len(pred)} != rows {frame.height}')
        scored = frame.with_columns(pl.Series('prediction_kw', np.asarray(pred, float)))
        rt = runtimes.get(name, {})
        summary = dict(
            model=name,
            **basic_metrics(scored['actual_kw'], scored['prediction_kw']),
            per_lead=per_lead(scored),
            per_day=per_day(scored),
            wind_groups=wind_groups(scored, cfg['evaluation']['wind_bins_ms']),
            state_groups=state_groups(scored),
            power_groups=power_groups(
                scored, thresholds['train_max_kw'],
                thresholds['low_cut_fraction'], thresholds['high_cut_fraction']),
            ramp=ramp_report(scored, thresholds['ramp_threshold_kw']),
            runtime=dict(
                fit_seconds=rt.get('fit_seconds'),
                predict_seconds=rt.get('predict_seconds'),
                per_issue_ms=round(1000 * rt.get('predict_seconds', 0)
                                   / max(scored['issue_at'].n_unique(), 1), 4)),
        )
        results[name] = summary
    return results
