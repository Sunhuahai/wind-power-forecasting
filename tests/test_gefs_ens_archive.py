from datetime import UTC, date, datetime, timedelta
import json
from pathlib import Path

import numpy as np
import pytest

from windpower.fleet import experiment
from windpower.fleet.ensemble_archive import ensemble_statistics, point_context_grid
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.gefs_ens_archive import MEMBERS


def test_gefs_uses_31_members_and_the_same_causal_context_as_ifs():
    u = np.arange(MEMBERS, dtype=float)[None, :]
    stats, counts = ensemble_statistics(u, np.zeros_like(u), MEMBERS)
    np.testing.assert_equal(counts, [31])
    np.testing.assert_allclose(stats[0], [15., 0., 15., np.std(u), 3., 27.])
    first = date(2025, 1, 10)
    issue = datetime(2025, 1, 5, tzinfo=UTC)
    rows = [(issue, 105, *stats[0], 31), (issue, 108, *stats[0], 31)]
    stop = first + timedelta(days=1)
    features = point_context_grid(rows, first, stop, 4, MEMBERS)
    np.testing.assert_allclose(features[0, 0], stats[0])
    with pytest.raises(ValueError, match="member count"):
        point_context_grid([(*rows[0][:-1], 51)], first, stop, 4, MEMBERS)


def test_gefs_is_appended_after_ifs_and_used_only_on_the_configured_day(monkeypatch):
    doc = json.loads(Path("configs/experiments/v6_med_01a_d4_ifs_ens_spatial_3x3.json").read_text())
    doc["data"]["gefs_ens"] = {"snapshot": "gefs-snapshot", "context_leads": [4]}
    config = parse_experiment_config(json.dumps(doc).encode())
    called = []

    def loader(value):
        def load(snapshot, grid, first, stop, lead):
            called.append((value, snapshot, lead))
            return np.full((1, 36, 6), value), str(value)
        return load

    monkeypatch.setattr(experiment, "load_ifs_context", loader(1.))
    monkeypatch.setattr(experiment, "load_ifs_spatial_context", loader(2.))
    monkeypatch.setattr(experiment, "load_gefs_context", loader(3.))
    first = date(2025, 1, 10)
    args = (config.document["data"], (24.75, 109.75), first, first + timedelta(days=1))
    assert experiment._ensemble_context(*args, 3, "digest") == (None, "digest", {})
    values, digest, audit = experiment._ensemble_context(*args, 4, "digest")
    np.testing.assert_equal(values[0, 0], np.repeat([1., 2., 3.], 6))
    assert called[-1] == (3., "gefs-snapshot", 4) and digest != "digest"
    assert audit["gefs_ens_coverage"]["covered_hours"] == 36
    doc["data"]["gefs_ens"]["context_leads"] = [1]
    with pytest.raises(ValueError, match=r"same D\+1 or D\+4"):
        parse_experiment_config(json.dumps(doc).encode())
