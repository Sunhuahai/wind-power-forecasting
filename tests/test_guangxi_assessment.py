from decimal import Decimal

import pytest
from windpower.evaluation.guangxi_assessment import assessment_component


@pytest.mark.parametrize('item,percent,points,mwh', [
    ('medium', '40', 0, 0), ('medium', '39.9', 1, 40),
    ('day_ahead', '58.4', 2, 80), ('day_ahead', '59', 1, 40),
    ('day_ahead', '58.9999999999', 2, 80), ('day_ahead', '60', 0, 0),
    ('ultra_short', '64.99', 1, 40), ('ultra_short', '-1', 66, 2640),
    ('reporting', '99.9', 1, 50), ('data_quality', '94', 1, 50),
])
def test_recognized_percent_uses_upward_whole_points(item, percent, points, mwh):
    r = assessment_component(item, Decimal(percent), Decimal('100'))
    assert r['chargeable_points'] == points
    assert Decimal(r['uncapped_energy_mwh']) == mwh


def test_no_draft_conversion_or_negative_reporting_rate():
    for item in ('draft', 'reporting'):
        with pytest.raises(ValueError):
            assessment_component(item, Decimal('-1'), Decimal('100'))
