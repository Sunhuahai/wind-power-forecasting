from datetime import date

import pytest

from scripts.fleet_gfs_seven_days import seven_day_leads
from scripts.import_fleet_gfs_d1 import DAY, HOUR, day_times


@pytest.mark.parametrize("cycle,count,last", [(12, 118, 195), (18, 122, 189)])
def test_seven_day_window_uses_native_leads_from_local_midnight(cycle, count, last):
    issued, start, _ = day_times(date(2025, 10, 21), cycle)
    leads = seven_day_leads(cycle)
    assert len(leads) == count
    assert issued + leads[0] * HOUR == start
    assert 121 not in leads and 122 not in leads
    assert leads[leads.index(120):leads.index(120)+3] == (120, 123, 126)
    assert leads[-1] == last
    assert issued + leads[-1] * HOUR < start + 7 * DAY
    assert issued + (leads[-1] + 3) * HOUR >= start + 7 * DAY
