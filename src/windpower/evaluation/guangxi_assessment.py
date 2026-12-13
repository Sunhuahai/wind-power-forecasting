"""广西正式版条文的单项电量折算。输入为已认定的百分数，输出为封顶前 MWh。"""
from decimal import Decimal, ROUND_CEILING

from windpower.evaluation.guangxi import POLICIES

PUBLIC = "GX_WIND_PUBLIC_2025"


def assessment_component(item: str, recognized_percent: Decimal, capacity_mw: Decimal) -> dict:
    if not capacity_mw.is_finite() or capacity_mw <= 0:
        raise ValueError("Capacity must be finite and positive MW")
    if not recognized_percent.is_finite() or recognized_percent > 100:
        raise ValueError("Expected a finite recognized percentage at most 100")
    if item in POLICIES[PUBLIC]["thresholds"]:
        threshold = Decimal(str(POLICIES[PUBLIC]["thresholds"][item])) * 100
        # 公开细则第22条及附表1：广西 A2=A3=A4=2。
        hours_per_point = Decimal("0.2") * 2
    elif item in ("reporting", "data_quality"):
        if recognized_percent < 0:
            raise ValueError("Reporting and data quality rates must be nonnegative")
        threshold = Decimal(100 if item == "reporting" else 95)
        hours_per_point = Decimal("0.5")
    else:
        raise ValueError("Expected day_ahead, medium, ultra_short, reporting or data_quality")
    gap = max(Decimal(0), threshold - recognized_percent)
    points = int(gap.to_integral_value(rounding=ROUND_CEILING))
    return dict(rule_version=PUBLIC, item=item, threshold_percent=str(threshold),
                recognized_percent=str(recognized_percent), capacity_mw=str(capacity_mw),
                shortfall_percentage_points=str(gap), chargeable_points=points,
                hours_per_point=str(hours_per_point),
                uncapped_energy_mwh=str(capacity_mw * points * hours_per_point),
                scope="single_component_before_monthly_aggregation_and_cap")
