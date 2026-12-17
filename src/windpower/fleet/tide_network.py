"""PyTorch worker for a low-parameter, attention-free TiDE D+1 encoder-decoder."""
from __future__ import annotations

import json
import os
import platform
import sys
from time import perf_counter

import numpy as np


def multitask_loss(predicted, observed, capacity, fleet_capacity, turbine_weight, fleet_weight, beta, gamma,
                   smooth_beta):
    import torch
    from torch.nn import functional as F

    def valid_mean(values, available):
        return torch.where(available, values, 0.).sum() / available.sum().clamp_min(1)

    def gx(estimate, reference, scale, weights, available):
        denominator = torch.maximum(reference, .2 * scale)
        squared = weights * ((estimate - reference) / denominator).square()
        per_day = (squared * available).sum(dim=-1) / available.sum(dim=-1).clamp_min(1)
        return valid_mean((per_day + 1e-8).sqrt(), available.any(dim=-1))

    known = torch.isfinite(observed)
    reference = torch.where(known, observed, 0.)
    turbine = gx(predicted, reference, capacity[:, None], turbine_weight, known)
    fleet = gx(predicted.sum(dim=1), reference.sum(dim=1), fleet_capacity, fleet_weight, known.all(dim=1))
    normalized = F.smooth_l1_loss(predicted / capacity[:, None], reference / capacity[:, None],
                                  reduction="none", beta=smooth_beta)
    return fleet + beta * turbine + gamma * valid_mean(normalized, known)


def quantile_pinball(predicted, observed, capacity, weights, levels):
    """Masked pinball risk averaged over turbine, valid time and quantile."""
    import torch

    known = torch.isfinite(observed)
    actual = torch.where(known, observed, 0.)
    residual = (actual[..., None] - predicted) / capacity[:, None, None]
    penalty = torch.maximum(levels * residual, (levels - 1.) * residual).mean(dim=-1)
    return (torch.where(known, penalty, 0.) * weights).sum() / known.sum().clamp_min(1)


def gx_bayes_terms(samples, capacity):
    """Numerator and normalizer for squared GX risk under equally weighted quantiles."""
    import torch

    scale = capacity[:, None, None]
    precision = torch.maximum(samples / scale, torch.as_tensor(.2, device=samples.device)).reciprocal().square()
    return (samples * precision).sum(dim=-1), precision.sum(dim=-1)


def borderline_pass_loss(predicted, labels, fleet_capacity, steepness):
    """Smooth 60% pass indicator, evaluated only for complete training days."""
    import torch

    known = torch.isfinite(labels)
    complete = known.all(dim=(1, 2))
    actual = torch.where(known, labels, 0.).sum(dim=1)
    denominator = torch.maximum(actual, .2 * fleet_capacity)
    error = ((predicted.sum(dim=1) - actual) / denominator).square().mean(dim=-1)
    penalty = torch.sigmoid(steepness * ((error + 1e-8).sqrt() - .40))
    return torch.where(complete, penalty, 0.).sum() / complete.sum().clamp_min(1)


def build_tide(weather_width, turbines, settings):
    import torch
    from torch import nn

    temporal_width = settings.get("temporal_width", 8)
    hidden_dim = settings.get("hidden_dim", 64)
    decoder_hidden = settings.get("decoder_hidden", 16)
    temporal_hidden = settings.get("temporal_hidden", 32)
    turbine_dim = settings.get("turbine_dim", 16)
    dropout = settings.get("dropout", .2)
    quantiles = len(settings.get("quantiles", ()))
    output_width = 6 * max(quantiles, 1)
    history_width = int(settings.get("history_width", 0))
    if history_width <= 0:
        raise ValueError("TiDE requires the registered standardized history channel width")

    class DenseResidual(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(width, width), nn.Dropout(dropout),
            )
            self.norm = nn.LayerNorm(width)

        def forward(self, values):
            return self.norm(values + self.mlp(values))

    class TideD1(nn.Module):
        def __init__(self):
            super().__init__()
            self.temporal_width = temporal_width
            self.turbines = turbines
            self.weather = nn.Linear(weather_width, temporal_width)
            self.history = nn.Linear(history_width, temporal_width)
            self.turbine = nn.Embedding(turbines, turbine_dim)
            nn.init.normal_(self.turbine.weight, std=.02)
            encoder_input = 36 * temporal_width + 24 * temporal_width + turbine_dim
            self.encoder_input = nn.Linear(encoder_input, hidden_dim)
            self.encoder = DenseResidual(hidden_dim)
            self.decoder = DenseResidual(hidden_dim)
            self.decoder_output = nn.Linear(hidden_dim, 24 * decoder_hidden)
            self.temporal_input = nn.Linear(decoder_hidden + temporal_width + turbine_dim, temporal_hidden)
            self.temporal = DenseResidual(temporal_hidden)
            self.temporal_output = nn.Linear(temporal_hidden, output_width)
            self.use_global_residual = bool(settings.get("global_residual", True))
            if self.use_global_residual:
                self.global_residual = nn.Linear(history_width, output_width)
                nn.init.zeros_(self.global_residual.weight)
                nn.init.zeros_(self.global_residual.bias)

        def forward(self, weather, padding, history, capacity, memory=None, memory_padding=None,
                    bypass=None, bypass_mask=None):
            batch = weather.shape[0]
            weather = torch.where(torch.isfinite(weather), weather, torch.zeros_like(weather))
            history = torch.where(torch.isfinite(history), history, torch.zeros_like(history))
            valid = (~padding).unsqueeze(-1).to(weather.dtype)
            projected_weather = self.weather(weather).relu() * valid
            # Per-turbine history representation, shared across turbines and hours.
            projected_history = self.history(history).relu()
            # projected_history: (B, 24, turbines, temporal_width) -> (B, turbines, 24, temporal_width)
            projected_history = projected_history.permute(0, 2, 1, 3)
            turbine_embedding = self.turbine.weight.unsqueeze(0).expand(batch, self.turbines, turbine_dim)
            weather_flat = projected_weather.reshape(batch, 36 * temporal_width, 1)
            weather_flat = weather_flat.expand(batch, 36 * temporal_width, self.turbines).permute(0, 2, 1)
            history_flat = projected_history.reshape(batch, self.turbines, 24 * temporal_width)
            encoded = self.encoder(self.encoder_input(torch.cat(
                (weather_flat, history_flat, turbine_embedding), dim=-1)))
            decoded = self.decoder_output(self.decoder(encoded)).reshape(
                batch, self.turbines, 24, -1)
            target_weather = projected_weather[:, 6:30].unsqueeze(1).expand(
                batch, self.turbines, 24, temporal_width)
            turbine_hours = turbine_embedding.unsqueeze(2).expand(batch, self.turbines, 24, turbine_dim)
            temporal_hidden = self.temporal(self.temporal_input(torch.cat(
                (decoded, target_weather, turbine_hours), dim=-1)))
            logits = self.temporal_output(temporal_hidden)
            if self.use_global_residual:
                logits = logits + self.global_residual(history.permute(0, 2, 1, 3))
            # (B, turbines, 24, 6 or 6*quantiles) -> (B, turbines, 144)
            normalized = logits.sigmoid()
            if quantiles:
                samples = normalized.unflatten(-1, (6, quantiles)).flatten(2, 3)
                return samples.sort(dim=-1).values * capacity[None, :, None, None]
            return normalized.reshape(batch, self.turbines, 144) * capacity[None, :, None]

    return TideD1()


def train_tide(arrays, settings):
    started = perf_counter()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    requested = settings["device"]
    device = "cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    tensors = {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}
    use_memory = "predict_memory" in tensors
    use_bypass = "predict_bypass" in tensors
    levels = torch.tensor(settings["quantiles"], device=device) if "quantiles" in settings else None

    def estimate(network, split, capacity, indices=slice(None)):
        inputs = tuple(tensors[f"{split}_{name}"][indices] for name in ("weather", "padding", "history"))
        memory = {name: tensors[f"{split}_{name}"][indices] for name in ("memory", "memory_padding")} if use_memory else {}
        bypass = ({name: tensors[f"{split}_{name}"][indices] for name in ("bypass", "bypass_mask")}
                  if use_bypass else {})
        return network(*inputs, capacity, **memory, **bypass)

    def loss(estimate_values, reference, capacity, fleet_capacity, turbine_weight, fleet_weight):
        if levels is None:
            objective = multitask_loss(estimate_values, reference, capacity, fleet_capacity, turbine_weight,
                                       fleet_weight, settings["beta"], settings["gamma"], settings["smooth_beta"])
        else:
            objective = quantile_pinball(estimate_values, reference, capacity, turbine_weight, levels)
        if weight := settings.get("pass_weight"):
            point = estimate_values
            if levels is not None:
                numerator, denominator = gx_bayes_terms(estimate_values, capacity)
                point = numerator / denominator
            objective = objective + weight * borderline_pass_loss(point, reference, fleet_capacity,
                                                                  settings["pass_slope"])
        return objective

    old_determinism = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    devices = [torch.cuda.current_device()] if device == "cuda" else []
    final_capacity = tensors["refit_capacity"]
    history_width = tensors["predict_history"].shape[-1]
    mean = torch.zeros((len(tensors["predict_weather"]), len(final_capacity), 144), device=device)
    mass = torch.zeros_like(mean) if levels is not None else None

    def fit(split, seed, epochs, *, select_epoch=False):
        capacity, fleet_capacity = tensors[f"{split}_capacity"], tensors[f"{split}_fleet_capacity"]
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            network = build_tide(tensors[f"{split}_weather"].shape[-1], len(capacity),
                                 settings | {"history_width": history_width}).to(device)
            optimizer = torch.optim.AdamW(network.parameters(), lr=settings["learning_rate"],
                                          weight_decay=settings["weight_decay"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings["epochs"])
            best, best_epoch = float("inf"), 0
            if select_epoch:
                inner = tensors["inner_power"]
                inner_turbine_weight, inner_fleet_weight = torch.ones_like(inner), torch.ones_like(inner[:, 0])
            for epoch in range(1, epochs + 1):
                network.train()
                for batch in torch.randperm(len(tensors[f"{split}_power"]), device=device).split(settings["batch_size"]):
                    optimizer.zero_grad(set_to_none=True)
                    predicted = estimate(network, split, capacity, batch)
                    objective = loss(predicted, tensors[f"{split}_power"][batch], capacity, fleet_capacity,
                                     tensors[f"{split}_turbine_weight"][batch], tensors[f"{split}_fleet_weight"][batch])
                    objective.backward()
                    torch.nn.utils.clip_grad_norm_(network.parameters(), settings["max_grad_norm"])
                    optimizer.step()
                scheduler.step()
                if select_epoch:
                    network.eval()
                    with torch.no_grad():
                        predicted = estimate(network, "inner", capacity)
                        score = float(loss(predicted, inner, capacity, fleet_capacity, inner_turbine_weight,
                                           inner_fleet_weight))
                    if score < best - 1e-5:
                        best, best_epoch = score, epoch
                    if epoch - best_epoch >= settings["patience"]:
                        break
        if select_epoch and best_epoch == 0:
            raise ValueError("Day Tide early stopping did not find a finite inner-fold loss")
        return network.eval(), {"seed": seed, "epochs_run": epoch, "best_epoch": best_epoch, "inner_loss": best}

    try:
        early_stop = settings.get("early_stop")
        seed_records = early_stop if early_stop is not None else [
            fit("train", seed, settings["epochs"], select_epoch=True)[1] for seed in settings["seeds"]
        ]
        for record in seed_records:
            network, _ = fit("refit", record["seed"], record["best_epoch"])
            with torch.no_grad():
                for start in range(0, len(mean), settings["batch_size"]):
                    batch = slice(start, start + settings["batch_size"])
                    estimate_batch = estimate(network, "predict", final_capacity, batch)
                    if mass is None:
                        mean[batch] += estimate_batch / len(seed_records)
                    else:
                        numerator, denominator = gx_bayes_terms(estimate_batch, final_capacity)
                        mean[batch] += numerator
                        mass[batch] += denominator
    finally:
        torch.use_deterministic_algorithms(old_determinism)
    predictions = (mean if mass is None else mean / mass).cpu().numpy()
    return predictions, {
        "architecture": "tide_d1",
        "torch": str(torch.__version__), "python": platform.python_version(),
        "requested_device": requested, "device": device,
        "device_name": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "parameters": sum(parameter.numel() for parameter in network.parameters()),
        "bypass_channels": int(tensors["predict_bypass"].shape[-1]) if use_bypass else 0,
        "elapsed_seconds": perf_counter() - started, "seeds": seed_records,
        "early_stopping_reused": early_stop is not None,
    }


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    with np.load(source, allow_pickle=False) as data:
        settings = json.loads(data["config"].item())
        arrays = {name: data[name] for name in data.files if name != "config"}
    predictions, runtime = train_tide(arrays, settings)
    np.savez(destination, predictions=predictions, runtime=json.dumps(runtime))
