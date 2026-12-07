from datetime import date
from urllib.error import HTTPError

import pytest

from scripts import fleet_gfs_seven_days as gfs
from scripts.import_fleet_gfs_d1 import DAY, HOUR, day_times


@pytest.mark.parametrize("cycle,count,last", [(12, 118, 195), (18, 122, 189)])
def test_seven_day_window_uses_native_leads_from_local_midnight(cycle, count, last):
    issued, start, _ = day_times(date(2025, 10, 21), cycle)
    leads = gfs.seven_day_leads(cycle)
    assert len(leads) == count
    assert issued + leads[0] * HOUR == start
    assert 121 not in leads and 122 not in leads
    assert leads[leads.index(120):leads.index(120)+3] == (120, 123, 126)
    assert leads[-1] == last
    assert issued + leads[-1] * HOUR < start + 7 * DAY
    assert issued + (leads[-1] + 3) * HOUR >= start + 7 * DAY


def test_hourly_quota_stops_requests_until_runner_restarts(monkeypatch):
    requests = []

    def capped(url, timeout):
        requests.append(url)
        raise HTTPError(url, 429, "Hourly quota reached", {"Retry-After": "900"}, None)

    monkeypatch.setattr(gfs, "urlopen", capped)
    client = gfs.PointClient()
    for _ in range(2):
        with pytest.raises(gfs.PointQuotaExceeded, match="Retry after 900s or use --direct-archive"):
            client.get("https://api.dynamical.org/example")
    assert len(requests) == 1
