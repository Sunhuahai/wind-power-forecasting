"""只用手算可核对的场站合成验证数据。"""
import json
from datetime import timedelta
from hashlib import sha256

import pytest
from typer.testing import CliRunner

from tests.test_guangxi_policy import DAY, ISSUED
from windpower.cli import app
from windpower.evaluation.guangxi import business_day_targets
from windpower.models.guangxi_blend import select_blend

PUBLIC = 'GX_WIND_PUBLIC_2025'
END = DAY + timedelta(days=1)


def panel():
    targets = business_day_targets(DAY)
    return dict(split='validation', product='day_ahead', farm_id='synthetic',
                model_versions=['baseline', 'candidate'], days=[dict(
                    target_date=str(DAY), capacity_mw=100,
                    observations=[dict(valid_at=t.isoformat(), actual_mw=20 if i < 48 else 80)
                                  for i, t in enumerate(targets)],
                    forecasts=[dict(valid_at=t.isoformat(), issued_at=ISSUED.isoformat(),
                                    incumbent_mw=30 if i < 48 else 80,
                                    candidate_mw=20 if i < 48 else 100)
                               for i, t in enumerate(targets)])])


def test_cli_selects_policy_weight_and_identifies_input(tmp_path):
    path = tmp_path / 'validation.json'
    path.write_text(json.dumps(panel()))
    result = CliRunner().invoke(app, ['fit-guangxi-blend', str(path), str(DAY), str(END), 'day_ahead'])
    assert result.exit_code == 0, result.output
    r = json.loads(result.stdout)
    # 平方项为 .25(1-w)^2 + .0625w^2，最优 w=.8；普通 MW MSE 则为 .2。
    assert r['candidate_weight'] == 0.8
    assert r['panel_sha256'] == sha256(path.read_bytes()).hexdigest()
    assert r['selected_daily'][0]['GX_policy_accuracy'] == pytest.approx(1 - (.025)**.5)


def test_tie_keeps_incumbent():
    p = panel()
    for row in p['days'][0]['forecasts']:
        row['candidate_mw'] = row['incumbent_mw']
    assert select_blend(p, DAY, END, 'day_ahead', PUBLIC)['candidate_weight'] == 0


def test_refuse_test_dates_missing_days_and_missing_versions():
    p = panel()
    p['split'] = 'test'
    with pytest.raises(ValueError, match='validation panel'):
        select_blend(p, DAY, END, 'day_ahead', PUBLIC)
    p['split'] = 'validation'
    with pytest.raises(ValueError, match='every validation day'):
        select_blend(p, DAY, END + timedelta(days=1), 'day_ahead', PUBLIC)
    p['days'][0]['forecasts'].pop()
    with pytest.raises(ValueError, match='96 paired'):
        select_blend(p, DAY, END, 'day_ahead', PUBLIC)


def test_official_and_draft_choose_weights_independently():
    from windpower.evaluation.guangxi import STEP

    p = panel()
    p['product'] = 'ultra_short'
    day = p['days'][0]
    day['observations'] = [dict(valid_at=t.isoformat(), actual_mw=50, available_mw=50)
                           for t in business_day_targets(DAY)]
    day['forecasts'] = [dict(issued_at=(t-j*STEP).isoformat(), valid_at=t.isoformat(),
                             incumbent_mw=40 if j % 2 else 60, candidate_mw=50)
                        for t in business_day_targets(DAY) for j in range(1, 17)]
    public = select_blend(p, DAY, END, p['product'], PUBLIC)
    draft = select_blend(p, DAY, END, p['product'], 'GX_WIND_DRAFT_202608')
    assert public['candidate_weight'] == 0
    assert draft['candidate_weight'] == 1
    assert public['grid'][0]['mean_daily_accuracy'] == 1
    assert draft['grid'][0]['mean_daily_accuracy'] == pytest.approx(.8)


def test_multiday_scores_weight_days_equally_and_pool_raw_error_over_actual_pairs():
    from datetime import datetime

    p = panel()
    second = panel()['days'][0]
    second['target_date'] = str(END)
    for row in second['forecasts'] + second['observations']:
        for key in ('issued_at', 'valid_at'):
            if key in row:
                row[key] = (datetime.fromisoformat(row[key]) + timedelta(days=1)).isoformat()
    for i, row in enumerate(second['observations']):
        row.update(available_mw=50, curtailed=True, actual_mw=0 if i == 0 else None)
    for row in second['forecasts']:
        row.update(incumbent_mw=50, candidate_mw=50)
    p['days'].append(second)
    r = select_blend(p, DAY, END + timedelta(days=1), 'day_ahead', PUBLIC)
    base = r['grid'][0]
    assert base['mean_daily_accuracy'] == pytest.approx(1 - (.5**2 / 2)**.5 / 2)
    assert base['raw_actual_pairs'] == 97
    assert base['raw_actual_MAE_mw'] == pytest.approx((48 * 10 + 50) / 97)
    assert base['raw_actual_RMSE_mw'] == pytest.approx(((48 * 100 + 2500) / 97)**.5)
    assert min(r['grid'], key=lambda g: g['raw_actual_RMSE_mw'])['candidate_weight'] == .2
