"""PostgreSQL 事务内的合成场站，不提交输入或评分记录。"""
import os
from contextlib import nullcontext
from datetime import timedelta
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from tests.test_guangxi_policy import DAY, ISSUED
from windpower.evaluation import guangxi_db
from windpower.evaluation.guangxi import business_day_targets


@pytest.mark.skipif(os.getenv("WINDPOWER_TEST_DB") != "1", reason="Requires migrated PostgreSQL")
def test_historical_capacity_and_exemptions_use_recorded_at(monkeypatch):
    first = business_day_targets(DAY)[0]
    cutoff = first + timedelta(days=1)
    later = cutoff + timedelta(days=1)
    with guangxi_db.engine().connect() as conn:
        # The outer connection rolls back the fixture and the append on exit.
        db = MagicMock()
        db.connect.side_effect = db.begin.side_effect = lambda: nullcontext(conn)
        monkeypatch.setattr(guangxi_db, 'engine', lambda: db)
        # The historical GEFCom import assigns positive IDs explicitly.
        farm = conn.scalar(text("""INSERT INTO wind_farms(id,name,power_unit,time_semantics)
            SELECT LEAST(0, MIN(id)) - 1, 'synthetic-gx', 'MW', 'UTC'
            FROM wind_farms RETURNING id"""))
        params = dict(f=farm, t=first, issue=ISSUED, cutoff=cutoff, later=later)
        conn.execute(text("""INSERT INTO farm_capacity_history
            (farm_id,effective_at,capacity_mw,source,recorded_at) VALUES
            (:f,:issue,100,'fixture',:issue),(:f,:t,200,'late',:later)"""), params)
        conn.execute(text("""INSERT INTO operational_events
            (event_id,farm_id,start_at,end_at,event_type,approval_status,recorded_at)
            VALUES ('gx-test-event',:f,:t,:cutoff,'assessment_exemption','approved',:later)"""), params)
        conn.execute(text("""INSERT INTO forecast_issuances
            (issuance_id,farm_id,product,series_id,model_version,issued_at,cutoff_at,created_at)
            VALUES ('gx-test-issue',:f,'day_ahead','s','m',:issue,:issue,:issue)"""), params)
        rows = [dict(f=farm, t=t, lead=int((t-ISSUED).total_seconds()/60))
                for t in business_day_targets(DAY)]
        conn.execute(text("""INSERT INTO forecast_values(issuance_id,valid_at,lead_minutes,predicted_mw)
            VALUES ('gx-test-issue',:t,:lead,28)"""), rows)
        conn.execute(text("""INSERT INTO operational_power(farm_id,valid_at,source,received_at,actual_mw)
            VALUES (:f,:t,'scada',:t,20)"""), rows)
        args = dict(farm_id=farm, target_date=DAY, product='day_ahead', issuance_id='gx-test-issue')
        score = guangxi_db.score_from_database(**args, as_of=cutoff, save=True)
        assert score['GX_policy_accuracy'] == .6
        assert conn.scalar(text("SELECT detail->>'raw_actual_pairs' FROM gx_daily_evaluations "
                                "WHERE evaluation_id=:id"), {'id': score['evaluation_id']}) == '96'
        with pytest.raises(ValueError, match='capacity interval'):
            guangxi_db.score_from_database(**args, as_of=later)


def test_medium_requires_frozen_issuance_before_database_access():
    with pytest.raises(ValueError, match="issuance-id"):
        guangxi_db.score_from_database(farm_id=1, target_date=DAY, product="medium")
