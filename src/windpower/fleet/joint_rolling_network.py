"""Joint PyTorch worker for weather-aware ultra-short fleet forecasts."""
from __future__ import annotations

import json
import os
import sys
from time import perf_counter

import numpy as np


def build_joint_network(lag_width, weather_width, turbines, horizons, width):
    import torch
    from torch import nn

    class JointRollingNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.local = nn.Sequential(nn.Linear(lag_width + 2, width), nn.GELU(), nn.Linear(width, width))
            self.turbine = nn.Embedding(turbines, width)
            self.lead = nn.Embedding(horizons, width)
            self.weather = nn.Linear(weather_width, width)
            self.fleet = nn.Linear(width, width)
            self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

        def forward(self, history, clock, wind, latest, capacity):
            phase = clock[:, None, :].expand(-1, history.shape[1], -1)
            local = self.local(torch.cat((history, phase), dim=-1)) + self.turbine.weight
            state = local + self.fleet(local.mean(dim=1, keepdim=True))
            future = self.weather(wind) + self.lead.weight
            adjustment = self.head(state[:, :, None, :] + future[:, None, :, :]).squeeze(-1)
            anchor = torch.logit((latest / capacity).clamp(.02, .98))
            return (adjustment + anchor[..., None]).sigmoid() * capacity[:, None]

    return JointRollingNetwork()


def rolling_gx_loss(predicted, labels, target_days, capacities, fleet_capacity):
    """Optimize daily fleet GX RMSE by target day and lead on observed points."""
    import torch
    from torch.nn import functional as F

    known = torch.isfinite(labels)
    actual = torch.where(known, labels, 0.)
    fleet_known = known.all(dim=1)
    fleet_actual = actual.sum(dim=1)
    denominator = fleet_actual.clamp_min(.2 * fleet_capacity)
    squared = ((predicted.sum(dim=1) - fleet_actual) / denominator).square()
    _, groups = torch.unique(target_days, return_inverse=True)
    columns = torch.arange(squared.shape[-1], device=squared.device)
    bins = (groups * squared.shape[-1] + columns).flatten()
    total = torch.zeros((int(groups.max()) + 1) * len(columns), device=squared.device)
    counts = torch.zeros_like(total)
    total.scatter_add_(0, bins, torch.where(fleet_known, squared, 0.).flatten())
    counts.scatter_add_(0, bins, fleet_known.float().flatten())
    rmse = (total / counts.clamp_min(1.) + 1e-8).sqrt()
    fleet = torch.where(counts > 0, rmse, 0.).sum() / (counts > 0).sum().clamp_min(1)
    individual = F.smooth_l1_loss(predicted / capacities[:, None], actual / capacities[:, None],
                                  reduction="none", beta=.1)
    return fleet + .15 * torch.where(known, individual, 0.).sum() / known.sum().clamp_min(1)


def train_joint_rolling(arrays, settings):
    started = perf_counter()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    device = "cuda" if settings["device"] != "cpu" and torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    cpu_days = arrays["issue_days"]
    daily_indices = np.split(np.arange(len(cpu_days)), np.flatnonzero(np.diff(cpu_days)) + 1)
    tensors = {name: torch.as_tensor(value, device=device) for name, value in arrays.items() if name != "issue_days"}
    capacity = tensors["capacity"]
    original = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    devices = [torch.cuda.current_device()] if device == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(settings["random_state"])
            net = build_joint_network(tensors["train_history"].shape[-1], tensors["train_wind"].shape[-1],
                                      len(capacity), tensors["labels"].shape[-1], settings["hidden_size"]).to(device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=settings["learning_rate"])

            def predict(part, indices):
                inputs = [tensors[f"{part}_{name}"][indices] for name in ("history", "clock", "wind", "latest")]
                return net(*inputs, capacity)

            for _ in range(settings["epochs"]):
                for day_indices in torch.randperm(len(daily_indices)).split(settings["batch_days"]):
                    indices = torch.as_tensor(np.concatenate([daily_indices[j] for j in day_indices.tolist()]), device=device)
                    optimizer.zero_grad(set_to_none=True)
                    estimate = predict("train", indices)
                    loss = rolling_gx_loss(estimate, tensors["labels"][indices], tensors["target_days"][indices],
                                           capacity, float(arrays["fleet_capacity"]))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                    optimizer.step()
            net.eval()
            with torch.no_grad():
                predictions = np.concatenate([predict("future", slice(row, row + 512)).cpu().numpy()
                                              for row in range(0, len(tensors["future_history"]), 512)])
    finally:
        torch.use_deterministic_algorithms(original)
    return predictions, {"torch": str(torch.__version__), "device": device,
                         "elapsed_seconds": perf_counter() - started,
                         "parameters": sum(x.numel() for x in net.parameters())}


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    with np.load(source, allow_pickle=False) as bundle:
        settings = json.loads(bundle["config"].item())
        arrays = {name: bundle[name] for name in bundle.files if name != "config"}
    forecast, runtime = train_joint_rolling(arrays, settings)
    np.savez(destination, predictions=forecast, runtime=json.dumps(runtime))
