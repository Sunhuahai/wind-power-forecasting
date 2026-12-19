"""Joint PyTorch worker for weather-aware ultra-short fleet forecasts."""
from __future__ import annotations

import json
import os
import sys
from time import perf_counter

import numpy as np


def project_advection(direction, relative_km):
    import torch

    u, v = direction[:, :, None, None].unbind(1)
    dx, dy = relative_km.unbind(-1)
    r = torch.hypot(dx, dy).expand(len(direction), -1, -1)
    return torch.stack((u * dx + v * dy, -v * dx + u * dy, r), dim=-1)


def build_joint_network(lag_width, weather_width, turbines, horizons, width, *,
                        weather_temporal_conv=False, fleet_attention=False, bounded_residual_head=False,
                        wind_auxiliary=False, physics=None, advection_graph=False, dropout=0.):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class JointRollingNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            local_layers = [nn.Linear(lag_width + 2, width), nn.GELU()]
            if dropout:
                local_layers.append(nn.Dropout(dropout))
            local_layers.append(nn.Linear(width, width))
            self.local = nn.Sequential(*local_layers)
            self.turbine = nn.Embedding(turbines, width)
            self.lead = nn.Embedding(horizons, width)
            self.weather = nn.Linear(weather_width, width)
            if not advection_graph:
                self.fleet = nn.Linear(width, width)
            head_layers = [nn.LayerNorm(width), nn.Linear(width, width), nn.GELU()]
            if dropout:
                head_layers.append(nn.Dropout(dropout))
            head_layers.append(nn.Linear(width, 1))
            self.head = nn.Sequential(*head_layers)
            if weather_temporal_conv:
                bottleneck = min(width, 16)
                self.weather_down = nn.Linear(width, bottleneck)
                self.weather_conv = nn.ModuleList(nn.Conv1d(bottleneck, bottleneck, k, padding=k // 2) for k in (3, 5))
                self.weather_up = nn.Linear(bottleneck, width)
                self.weather_norm = nn.LayerNorm(width)
            if fleet_attention or advection_graph:
                self.fleet_attention = nn.MultiheadAttention(width, 4, batch_first=True)
                self.fleet_norm = nn.LayerNorm(width)
            if advection_graph:
                self.advection_bias = nn.Sequential(nn.Linear(3, 8), nn.GELU(), nn.Linear(8, 4))
                nn.init.zeros_(self.fleet_attention.out_proj.weight)
                nn.init.zeros_(self.fleet_attention.out_proj.bias)
            if wind_auxiliary:
                self.wind_head = nn.Linear(width, 1)
            if physics is not None:
                self.availability_head = nn.Linear(width, 1)
                for name, values in physics.items():
                    self.register_buffer(name, values)

        def weather_encoding(self, wind):
            encoded = self.weather(wind)
            if weather_temporal_conv:
                sequence = self.weather_down(encoded).transpose(1, 2)
                for layer in self.weather_conv:
                    sequence = sequence + F.gelu(layer(sequence))
                encoded = self.weather_norm(encoded + self.weather_up(sequence.transpose(1, 2)))
            return encoded

        def physical_anchor(self, state, history, wind, capacity):
            wind_ms = wind * self.wind_scale[:, None] + self.wind_mean[:, None]
            position = ((wind_ms - self.curve_start) * self.curve_inv_step).clamp(0., self.power_curves.shape[1] - 1)
            lower = position.long().clamp_max(self.power_curves.shape[1] - 2)
            curve = self.power_curves.expand(wind.shape[0], -1, -1)
            healthy = torch.lerp(curve.gather(-1, lower), curve.gather(-1, lower + 1), position - lower)
            observed, known = history[..., -2:].unbind(-1)
            baseline_logit = torch.logit((observed / 1.1).clamp(.01, .99)) * known
            availability = 1.1 * (baseline_logit[..., None] + self.availability_head(state).squeeze(-1)).sigmoid()
            return (availability * healthy / capacity[:, None]).clamp(0., 1.)

        def forward(self, history, clock, wind, latest, capacity, advection=None):
            phase = clock[:, None, :].expand(-1, history.shape[1], -1)
            local = self.local(torch.cat((history, phase), dim=-1)) + self.turbine.weight
            weather = self.weather_encoding(wind)
            if advection_graph:
                bias = self.advection_bias(advection).permute(0, 3, 1, 2).flatten(0, 1)
                shared, _ = self.fleet_attention(local, local, local, attn_mask=bias, need_weights=False)
                state = self.fleet_norm(local + shared)
            elif fleet_attention:
                conditioned = local + weather[:, :1]
                shared, _ = self.fleet_attention(conditioned, conditioned, local, need_weights=False)
                state = self.fleet_norm(local + self.fleet(shared))
            else:
                state = local + self.fleet(local.mean(dim=1, keepdim=True))
            future = weather + self.lead.weight
            state = state[:, :, None, :] + future[:, None, :, :]
            adjustment = self.head(state).squeeze(-1)
            wind_prediction = self.wind_head(state).squeeze(-1) if wind_auxiliary and (self.training or physics is not None) else None
            if bounded_residual_head:
                anchor = ((latest / capacity).clamp(0., 1.)[..., None] if physics is None
                          else self.physical_anchor(state, history, wind_prediction, capacity))
                delta = adjustment.tanh()
                power = (anchor + delta * torch.where(delta >= 0, 1. - anchor, anchor)) * capacity[:, None]
            else:
                anchor = torch.logit((latest / capacity).clamp(.02, .98))
                power = (adjustment + anchor[..., None]).sigmoid() * capacity[:, None]
            return (power, wind_prediction) if wind_auxiliary and self.training else power

    return JointRollingNetwork()


def future_wind_loss(predicted, labels):
    """Smooth L1 in training-normalized wind units, over observed SCADA only."""
    import torch
    from torch.nn import functional as F

    known = torch.isfinite(labels)
    actual = torch.where(known, labels, 0.)
    error = F.smooth_l1_loss(predicted, actual, reduction="none", beta=.1)
    return torch.where(known, error, 0.).sum() / known.sum().clamp_min(1)


def rolling_gx_loss(predicted, labels, target_days, capacities, fleet_capacity, *,
                    individual_l1_weight=.15, fleet_l1_weight=0., health_weights=None, fleet_health_weights=None,
                    temporal_weights=None):
    """Optimize daily fleet GX RMSE with optional health and temporal power weights."""
    import torch
    from torch.nn import functional as F

    known = torch.isfinite(labels)
    actual = torch.where(known, labels, 0.)
    fleet_known = known.all(dim=1)
    fleet_actual = actual.sum(dim=1)
    fleet_prediction = predicted.sum(dim=1)
    denominator = fleet_actual.clamp_min(.2 * fleet_capacity)
    squared = ((fleet_prediction - fleet_actual) / denominator).square()
    _, groups = torch.unique(target_days, return_inverse=True)
    columns = torch.arange(squared.shape[-1], device=squared.device)
    bins = (groups * squared.shape[-1] + columns).flatten()
    total = torch.zeros((int(groups.max()) + 1) * len(columns), device=squared.device)
    counts = torch.zeros_like(total)
    fleet_squared = squared if temporal_weights is None else squared * temporal_weights
    total.scatter_add_(0, bins, torch.where(fleet_known, fleet_squared, 0.).flatten())
    counts.scatter_add_(0, bins, fleet_known.float().flatten())
    rmse = (total / counts.clamp_min(1.) + 1e-8).sqrt()
    fleet = torch.where(counts > 0, rmse, 0.).sum() / (counts > 0).sum().clamp_min(1)
    individual = F.smooth_l1_loss(predicted / capacities[:, None], actual / capacities[:, None],
                                  reduction="none", beta=.1)
    if health_weights is None and temporal_weights is None:
        loss = fleet + individual_l1_weight * torch.where(known, individual, 0.).sum() / known.sum().clamp_min(1)
    else:
        weight = health_weights if health_weights is not None else torch.ones_like(individual)
        if temporal_weights is not None:
            weight = weight * temporal_weights[:, None, :]
        weight = torch.where(known, weight, 0.)
        loss = fleet + individual_l1_weight * (individual * weight).sum() / (weight.sum() + 1e-8)
    if fleet_l1_weight:
        fleet_l1 = F.smooth_l1_loss(fleet_prediction / fleet_capacity, fleet_actual / fleet_capacity,
                                   reduction="none", beta=.1)
        if fleet_health_weights is None and temporal_weights is None:
            loss = loss + fleet_l1_weight * torch.where(fleet_known, fleet_l1, 0.).sum() / fleet_known.sum().clamp_min(1)
        else:
            weight = fleet_health_weights if fleet_health_weights is not None else torch.ones_like(fleet_l1)
            if temporal_weights is not None:
                weight = weight * temporal_weights
            weight = torch.where(fleet_known, weight, 0.)
            loss = loss + fleet_l1_weight * (fleet_l1 * weight).sum() / (weight.sum() + 1e-8)
    return loss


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
    fleet_capacity = float(arrays["fleet_capacity"])
    loss_weights = {"individual_l1_weight": settings.get("individual_l1_weight", .15),
                    "fleet_l1_weight": settings.get("fleet_l1_weight", 0.)}
    use_health = settings.get("curtailment_gating_enabled", False) and "train_health" in tensors
    train_temporal_weight = tensors.get("train_temporal_weight")
    wind_weight = settings.get("wind_aux_weight", 0.)
    physics = None
    if settings.get("physics_power_synthesis", False):
        physics = {name: tensors[name] for name in ("power_curves", "wind_mean", "wind_scale", "curve_start", "curve_inv_step")}
    advection_graph = settings.get("advection_graph_attn", False)
    if advection_graph:
        advection = {part: project_advection(tensors[f"{part}_direction"], tensors["relative_km"])
                     for part in ("train", "future", "inner") if f"{part}_history" in tensors}
    patience = settings.get("early_stopping_rounds")
    original = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    devices = [torch.cuda.current_device()] if device == "cuda" else []

    def fit_seed(seed):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            net = build_joint_network(tensors["train_history"].shape[-1], tensors["train_wind"].shape[-1],
                                      len(capacity), tensors["labels"].shape[-1], settings["hidden_size"],
                                      weather_temporal_conv=settings.get("weather_temporal_conv", False),
                                      fleet_attention=settings.get("fleet_attention", False),
                                      bounded_residual_head=settings.get("bounded_residual_head", False),
                                      wind_auxiliary=bool(wind_weight), physics=physics, advection_graph=advection_graph,
                                      dropout=settings.get("dropout", 0.)).to(device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=settings["learning_rate"])
            cosine = settings.get("cosine_lr", False)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"]) if cosine else None
            learning_rates = []

            def predict(part, indices):
                inputs = [tensors[f"{part}_{name}"][indices] for name in ("history", "clock", "wind", "latest")]
                if advection_graph:
                    return net(*inputs, capacity, advection[part][indices])
                return net(*inputs, capacity)

            def predict_batches(part):
                return (predict(part, slice(row, row + 512))
                        for row in range(0, len(tensors[f"{part}_history"]), 512))

            best_state, best_score, best_epoch = None, float("inf"), 0
            for epoch in range(1, settings["epochs"] + 1):
                if scheduler is not None:
                    learning_rates.append(scheduler.get_last_lr()[0])
                net.train()
                for day_indices in torch.randperm(len(daily_indices)).split(settings["batch_days"]):
                    indices = torch.as_tensor(np.concatenate([daily_indices[j] for j in day_indices.tolist()]), device=device)
                    optimizer.zero_grad(set_to_none=True)
                    estimate = predict("train", indices)
                    if wind_weight:
                        estimate, future_wind = estimate
                    health = {"health_weights": tensors["train_health"][indices],
                              "fleet_health_weights": tensors["train_fleet_health"][indices]} if use_health else {}
                    if train_temporal_weight is not None:
                        health = health | {"temporal_weights": train_temporal_weight[indices]}
                    loss = rolling_gx_loss(estimate, tensors["labels"][indices], tensors["target_days"][indices],
                                           capacity, fleet_capacity, **loss_weights, **health)
                    if wind_weight:
                        loss = loss + wind_weight * future_wind_loss(future_wind, tensors["wind_labels"][indices])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                if patience is not None:
                    net.eval()
                    with torch.no_grad():
                        score = float(rolling_gx_loss(torch.cat(tuple(predict_batches("inner"))), tensors["inner_labels"],
                                                     tensors["inner_target_days"], capacity, fleet_capacity,
                                                     **loss_weights))
                    if score < best_score:
                        best_score, best_epoch = score, epoch
                        best_state = {name: value.detach().clone() for name, value in net.state_dict().items()}
                    if epoch - best_epoch >= patience:
                        break
            if patience is not None:
                if best_state is None:
                    raise ValueError("Joint rolling early stopping did not find a finite inner-fold loss")
                net.load_state_dict(best_state)
            net.eval()
            captured.setdefault("net", net)
            with torch.no_grad():
                predictions = np.concatenate([batch.cpu().numpy() for batch in predict_batches("future")])
            metadata = {"seed": seed}
            if patience is not None:
                metadata.update(epochs_run=epoch, best_epoch=best_epoch, inner_loss=best_score)
            if scheduler is not None:
                metadata["epoch_learning_rates"] = learning_rates
            return predictions, sum(x.numel() for x in net.parameters()), metadata

    seeds = settings.get("seeds", [settings["random_state"]])
    captured = {}
    try:
        fits = [fit_seed(seed) for seed in seeds]
    finally:
        torch.use_deterministic_algorithms(original)
    first, parameters, first_fit = fits[0]
    predictions = first if len(fits) == 1 else np.mean([fit[0] for fit in fits], axis=0, dtype=np.float64).astype(first.dtype)
    runtime = {"torch": str(torch.__version__), "device": device,
               "elapsed_seconds": perf_counter() - started, "parameters": parameters}
    if "seeds" in settings:
        runtime["seed_fits"] = [fit[2] for fit in fits]
    else:
        runtime.update({key: value for key, value in first_fit.items() if key != "seed"})
    export_path = os.environ.get("WINDPOWER_EXPORT_MODEL_PATH")
    if export_path:
        if len(fits) != 1:
            raise ValueError("Portable joint model export requires one fitted seed")
        net = captured["net"]
        torch.save({
            "state_dict": {name: value.detach().cpu() for name, value in net.state_dict().items()},
            "architecture": {
                "lag_width": int(arrays["train_history"].shape[-1]),
                "weather_width": int(arrays["train_wind"].shape[-1]),
                "turbines": int(arrays["capacity"].shape[0]),
                "horizons": int(arrays["labels"].shape[-1]),
                "hidden_size": int(settings["hidden_size"]),
                "weather_temporal_conv": bool(settings.get("weather_temporal_conv", False)),
                "fleet_attention": bool(settings.get("fleet_attention", False)),
                "bounded_residual_head": bool(settings.get("bounded_residual_head", False)),
                "wind_auxiliary": bool(settings.get("wind_aux_weight", 0.)),
                "physics": bool(settings.get("physics_power_synthesis", False)),
                "advection_graph": bool(settings.get("advection_graph_attn", False)),
                "dropout": float(settings.get("dropout", 0.0)),
            },
            "torch_version": str(torch.__version__),
        }, export_path)
    return predictions, runtime


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    with np.load(source, allow_pickle=False) as bundle:
        settings = json.loads(bundle["config"].item())
        arrays = {name: bundle[name] for name in bundle.files if name != "config"}
    forecast, runtime = train_joint_rolling(arrays, settings)
    np.savez(destination, predictions=forecast, runtime=json.dumps(runtime))
