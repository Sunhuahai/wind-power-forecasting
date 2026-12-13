"""Pooled turbine/lead trees using the causal joint-network inputs."""
import numpy as np


def tree_matrix(arrays, part, fleet_stats):
    history = arrays[part + "_history"]
    weather = arrays[part + "_wind"]
    n, turbines, _ = history.shape
    steps = weather.shape[1]
    features = [history[:, :, None], arrays[part + "_clock"][:, None, None],
                np.arange(turbines)[None, :, None, None], weather[:, None],
                np.arange(1, steps + 1)[None, None, :, None]]
    if fleet_stats:
        # Include valid fractions as well as zero-imputed normalized power and wind.
        features.extend(f(history, axis=1)[:, None, None] for f in (np.mean, np.std))
    matrix = np.empty((n, turbines, steps, sum(x.shape[-1] for x in features)), dtype=np.float32)
    offset = 0
    for block in features:
        size = block.shape[-1]
        matrix[..., offset:offset + size] = block
        offset += size
    return matrix.reshape(-1, offset)


def train_rolling_tree(arrays, settings):
    labels = arrays["labels"]
    capacity = arrays["capacity"][:, None]
    # Use the fleet denominator only when the full ten-machine target is observed.
    total = labels.sum(axis=1, keepdims=True)
    weights = (arrays["fleet_capacity"] / np.maximum(.2 * arrays["fleet_capacity"], total)) ** 2
    valid = np.broadcast_to(np.isfinite(total), labels.shape).ravel()
    y = (labels / capacity).ravel()[valid]
    w = np.broadcast_to(weights, labels.shape).ravel()[valid]
    if not y.size:
        raise ValueError("No complete fleet training targets")
    x = tree_matrix(arrays, "train", settings["fleet_stats"])[valid]
    params = dict(iterations=settings["iterations"], learning_rate=settings["learning_rate"],
                  random_seed=settings["random_state"])
    if settings["backend"] == "catboost":
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(**params, depth=6, border_count=64, thread_count=4,
                                  allow_writing_files=False, verbose=False)
    else:
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(n_estimators=params["iterations"], random_state=params["random_seed"],
                              learning_rate=params["learning_rate"], num_leaves=31, max_bin=63,
                              n_jobs=1, force_col_wise=True, verbosity=-1)
    model.fit(x, y, sample_weight=w / w.mean())
    record = {"training_rows": len(y), "columns": x.shape[1], **settings}
    del x
    future = tree_matrix(arrays, "future", settings["fleet_stats"])
    if settings["backend"] == "catboost":
        output = model.predict(future, thread_count=4)
    else:
        output = model.booster_.predict(future, num_threads=1)
    return output.reshape(-1, *labels.shape[1:]).clip(0, 1) * capacity, record
