from datetime import date
from struct import pack
from urllib.error import HTTPError

import pytest

from scripts import fleet_gfs_seven_days as gfs
from scripts.fleet_gfs_wind import gust_payload_prefix, gust_range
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


def test_gust_range_reads_only_surface_and_excludes_next_message():
    index = b"1:0:d=2024010112:PRMSL:mean sea level:\n2:421:d=2024010112:GUST:surface:\n3:510:d=2024010112:UGRD:10 m above ground:\n"
    assert gust_range(index) == (421, 509)
    with pytest.raises(ValueError, match="single indexed"):
        gust_range(index.splitlines()[1])


def test_gust_prefix_counts_packed_points_across_group_boundaries():
    half = 1440 * 721 // 2
    meta = bytearray(49)
    meta[:5] = pack(">IB", 49, 5)
    meta[9:11] = b"\x00\x03"
    meta[31:35] = (2).to_bytes(4, "big")
    meta[35] = 4
    meta[37:41] = half.to_bytes(4, "big")
    meta[41] = 1
    meta[42:46] = half.to_bytes(4, "big")
    meta[47:49] = b"\x02\x01"
    prefix = bytes(16) + meta + pack(">IBB", 6, 6, 255) + pack(">IB", 5 + 3 + half, 7) + bytes(3)
    assert gust_payload_prefix(prefix, 1) == len(prefix) + 1
    assert gust_payload_prefix(prefix, 2) == len(prefix) + 2
    assert gust_payload_prefix(prefix, half) == len(prefix) + half // 2 + 1
