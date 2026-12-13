"""Synthetic checks for the V7-input tree controls and frozen validation blends."""
import json
from pathlib import Path

import numpy as np
import pytest

from windpower.fleet import experiment, experiment_comparison
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.rolling_tree import train_rolling_tree, tree_matrix


def config(name):
    return json.loads(Path(f"configs/experiments/v9_us_{name}.json").read_text())


def parse(doc):
    return parse_experiment_config(json.dumps(doc).encode())


def test_tree_matrix_order_and_preissue_statistics():
    arrays = {"train_history": np.array([[[1., 2.], [3., 4.]]]),
              "train_clock": np.array([[.5, .75]]), "train_wind": np.array([[[5.], [7.]]])}
    x = tree_matrix(arrays, "train", True)
    np.testing.assert_allclose(x[2], [3, 4, .5, .75, 1, 5, 1, 2, 3, 1, 1])
    np.testing.assert_allclose(x[1], [1, 2, .5, .75, 0, 7, 2, 2, 3, 1, 1])
    np.testing.assert_equal(tree_matrix(arrays, "train", False), x[:, :-4])


@pytest.mark.parametrize("name", ["a_lgbm", "b_catboost", "c_lgbm_fleet"])
def test_tree_training_uses_complete_targets_only(name):
    if name == "b_catboost":
        pytest.importorskip("catboost")
    doc = config(name)
    doc["model"]["params"]["iterations"] = 3
    params = parse(doc).document["model"]["params"]
    rng = np.random.default_rng(12)
    arrays = {"labels": rng.uniform(0, 1, (50, 2, 3)), "capacity": np.array([1., 2.]), "fleet_capacity": 3.}
    for part, n in (("train", 50), ("future", 4)):
        arrays[part + "_history"] = rng.normal(size=(n, 2, 4))
        arrays[part + "_clock"] = rng.normal(size=(n, 2))
        arrays[part + "_wind"] = rng.normal(size=(n, 3, 2))
    arrays["labels"][0, 0, 1] = np.nan
    y, record = train_rolling_tree(arrays, params)
    assert y.shape == (4, 2, 3) and record["training_rows"] == 298
    assert ((0 <= y) & (y <= arrays["capacity"][:, None])).all()
    arrays["labels"][0, 1, 1] = 999.
    np.testing.assert_allclose(y, train_rolling_tree(arrays, params)[0])
    arrays["labels"][:] = np.nan
    with pytest.raises(ValueError, match="complete fleet"):
        train_rolling_tree(arrays, params)


def test_equal_weight_replay_checks_alignment_and_provenance(tmp_path, monkeypatch):
    doc = config("e_v7_lgbm")
    doc["data"]["windows"].update(train_start="2025-01-01", train_end_exclusive="2025-01-07",
                                  validation_start="2025-01-08", validation_end_exclusive="2025-01-09",
                                  test_start="2025-01-09", test_end_exclusive="2025-01-10")
    sources = doc["product"]["equal_weight_sources"]
    cfg = parse(doc)
    runs = {}
    for name in sources:
        src = json.loads(Path(f"configs/experiments/{name}.json").read_text())
        src["data"] = doc["data"]
        runs[name] = (dict(scored_splits=["validation"], test_unlocked=False, data_sha256="same",
                           weather_sha256="weather"), parse(src))
        (tmp_path / name).mkdir()
        (tmp_path / name / "predictions.parquet").write_bytes(b"synthetic")
    monkeypatch.setattr(experiment_comparison, "_load_manifest", lambda path: runs[path.name])
    monkeypatch.setattr(experiment, "ULTRA_LEADS", (10,))
    power = np.ones((144 * 8, 10))
    second = np.full((144, 10), 3.)
    monkeypatch.setattr(experiment_comparison, "_align", lambda path, *args, **kw:
                        (power[-144:], second if path.name == sources[1] else power[-144:]))

    def replay():
        return experiment._equal_weight_forecasts(cfg, tmp_path, power, "same")[0][10].turbines_kw

    result = replay()
    assert np.isnan(result[:-144]).all() and (result[-144:] == 2).all()
    second[0, 0] = np.nan
    with pytest.raises(ValueError, match="prediction mask"):
        replay()
    runs[sources[1]][0]["weather_sha256"] = "changed"
    with pytest.raises(ValueError, match="Weather"):
        replay()
    runs[sources[1]][0]["test_unlocked"] = True
    with pytest.raises(ValueError, match="validation-only"):
        replay()
    sources[0] = doc["experiment_id"]
    with pytest.raises(ValueError, match="separate"):
        parse(doc)
