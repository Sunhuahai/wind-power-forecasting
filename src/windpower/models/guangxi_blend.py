"""在预先指定的连续验证日上，按广西政策日准确率选择两个冻结预测的融合权重。"""
from datetime import date, datetime, timedelta
from math import isfinite, sqrt
from statistics import mean

from windpower.evaluation.guangxi import Forecast, Observation, business_day_targets, score_day


def select_blend(panel: dict, validation_start: date, validation_end: date,
                 product: str, rule_version: str) -> dict:
    """单一场站，左闭右开验证窗。每个发布/目标键的两项预测须在同一行。"""
    if panel["split"] != "validation" or validation_start >= validation_end:
        raise ValueError("Expected a validation panel and a positive validation interval")
    farm = panel["farm_id"]
    models = panel["model_versions"]
    if (not farm or not isinstance(models, list) or len(models) != 2
            or not all(isinstance(m, str) and m for m in models) or models[0] == models[1]):
        raise ValueError("Identify one farm and two distinct frozen model versions")
    if panel["product"] != product:
        raise ValueError("Panel product differs from the requested product")
    days = [date.fromisoformat(d["target_date"]) for d in panel["days"]]
    expected = [validation_start + timedelta(days=i)
                for i in range((validation_end - validation_start).days)]
    if sorted(days) != expected:
        raise ValueError("Supply every validation day exactly once, with no outside dates")

    # 预设 0..100%（步长 10%）；相同目标值保留较低候选权重。
    daily = [[] for _ in range(11)]
    for day, data in zip(days, panel["days"], strict=True):
        targets = set(business_day_targets(day))
        observations = [Observation(**{**r, "valid_at": datetime.fromisoformat(r["valid_at"])})
                        for r in data["observations"]]
        pairs = [(datetime.fromisoformat(r["issued_at"]), datetime.fromisoformat(r["valid_at"]),
                  r["incumbent_mw"], r["candidate_mw"]) for r in data["forecasts"]]
        if any(o.valid_at not in targets for o in observations) or any(t not in targets for _, t, _, _ in pairs):
            raise ValueError("Target outside declared validation day")
        if any(not isinstance(x, (int, float)) or not isfinite(x) or x < 0
               for _, _, a, b in pairs for x in (a, b)):
            raise ValueError("Both frozen predictions must be finite nonnegative MW")
        expected_count = 1536 if product == "ultra_short" else 96
        if len(pairs) != expected_count:
            raise ValueError(f"Expected {expected_count} paired forecasts for {day}")
        for k, results in enumerate(daily):
            forecasts = [Forecast(issue, t, b if k == 10 else a + (k / 10) * (b - a))
                         for issue, t, a, b in pairs]
            score = score_day(day, product, data["capacity_mw"], observations, forecasts,
                              rule_version=rule_version)
            if score["status"] != "complete":
                raise ValueError(f"Ineligible validation day {day}: {score['incomplete_reasons']}")
            results.append(score)

    candidates = []
    for k, results in enumerate(daily):
        paired = [r for r in results if r["raw_actual_pairs"]]
        n = sum(r["raw_actual_pairs"] for r in paired)
        abs_sum = sum(r["raw_actual_pairs"] * r["raw_actual_MAE_mw"] for r in paired)
        sq_sum = sum(r["raw_actual_pairs"] * r["raw_actual_RMSE_mw"]**2 for r in paired)
        candidates.append(dict(candidate_weight=k / 10, raw_actual_pairs=n,
                               raw_actual_MAE_mw=abs_sum / n if n else None,
                               raw_actual_RMSE_mw=sqrt(sq_sum / n) if n else None,
                               mean_daily_accuracy=mean(r["GX_policy_accuracy"] for r in results),
                               worst_daily_accuracy=min(r["GX_policy_accuracy"] for r in results),
                               pass_days=sum(r["GX_policy_pass"] for r in results)))
    winner = max(range(len(candidates)), key=lambda k: candidates[k]["mean_daily_accuracy"])
    return dict(farm_id=farm, model_versions=models, product=product, rule_version=rule_version,
                rule_status=daily[winner][0]["rule_status"], split="validation",
                validation_start=str(validation_start), validation_end_exclusive=str(validation_end),
                days=len(days), objective="equal_day_mean_GX_policy_accuracy",
                candidate_weight=candidates[winner]["candidate_weight"],
                incumbent_weight=(10-winner)/10, grid=candidates, selected_daily=daily[winner])
