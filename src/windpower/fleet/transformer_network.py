"""PyTorch worker for joint ten-minute turbine curves from an issued weather sequence."""
from __future__ import annotations

import json
import os
import platform
import sys
from time import perf_counter

import numpy as np


def transformer_layers(settings):
    from torch import nn

    return nn.ModuleList(
        nn.TransformerEncoderLayer(
            settings["d_model"], settings["nhead"], settings["dim_feedforward"], settings["dropout"],
            activation="gelu", batch_first=True, norm_first=True,
        )
        for _ in range(settings["num_layers"])
    )


def build_transformer(weather_width, turbines, settings, *, memory_width=0, bypass_width=0,
                      turbine_channels=(), raw_weather_channels=None):
    import torch
    from torch import nn

    width = settings["d_model"]
    quantiles = len(settings.get("quantiles", ()))
    turbine_channels = tuple(turbine_channels)
    use_wind_film = bool(settings.get("turbine_wind_film", False)) and bool(turbine_channels)
    if use_wind_film and raw_weather_channels is None:
        raise ValueError("Turbine wind FiLM requires the raw weather channel count")

    class DayTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.weather = nn.Linear(weather_width, width)
            self.position = nn.Parameter(torch.empty(36, width))
            nn.init.normal_(self.position, std=.02)
            self.encoder = transformer_layers(settings)
            self.norm = nn.LayerNorm(width)
            self.turbine = nn.Embedding(turbines, width)
            self.history = nn.Linear(12, width)
            self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 6 * max(quantiles, 1)))
            self.turbine_channels = turbine_channels if use_wind_film else ()
            self.raw_weather_channels = raw_weather_channels
            if use_wind_film:
                # Condition turbine modulations on each turbine's issued wind and validity mask.
                self.wind_cond = nn.Linear(2, width)
                self.film = nn.Linear(width, 2 * width)
                # Zero-initialize the modulation head so the model starts exactly at the champion trunk.
                nn.init.zeros_(self.film.weight)
                nn.init.zeros_(self.film.bias)
            if settings.get("multi_scale_conv", False):
                # Multi-scale depthwise temporal filters between encoder layers.
                self.conv_norm = nn.LayerNorm(width)
                self.conv3 = nn.Conv1d(width, width, 3, padding=1, groups=width)
                self.conv5 = nn.Conv1d(width, width, 5, padding=2, groups=width)
                self.conv_gate = nn.Parameter(torch.zeros(2))
            if bypass_width:
                # Pointwise residual bypass: each target hour is transformed independently by an MLP.
                # Its final layer starts at zero so enabling the bypass is identical to the champion trunk.
                self.bypass = nn.Sequential(
                    nn.Linear(bypass_width, width), nn.GELU(), nn.Linear(width, width),
                )
                nn.init.zeros_(self.bypass[-1].weight)
                nn.init.zeros_(self.bypass[-1].bias)
            if memory_width:
                self.memory = nn.Linear(memory_width, width)
                self.memory_position = nn.Parameter(torch.empty(settings["memory_hours"], width))
                nn.init.normal_(self.memory_position, std=.02)
                self.memory_norm = nn.LayerNorm(width)
                self.query_norm = nn.LayerNorm(width)
                self.cross = nn.MultiheadAttention(width, settings["nhead"], dropout=settings["dropout"],
                                                   batch_first=True)
            if settings.get("exogenous_cross_attention", False):
                # TimeXer-style dual-stream cross attention: per-turbine history queries
                # target-day weather states, gated by a zero-initialized scalar so the
                # starting point is numerically identical to the champion trunk.
                self.exogenous_query_norm = nn.LayerNorm(width)
                self.exogenous_key_norm = nn.LayerNorm(width)
                self.exogenous_cross = nn.MultiheadAttention(width, settings["nhead"], dropout=settings["dropout"],
                                                             batch_first=True)
                self.exogenous_norm = nn.LayerNorm(width)
                self.exogenous_gate = nn.Parameter(torch.zeros(1))

        def forward(self, weather, padding, history, capacity, memory=None, memory_padding=None,
                    bypass=None, bypass_mask=None):
            # Give an entirely masked sequence a finite attention key.
            padding = torch.cat((padding[:, :1] & ~padding.all(dim=1, keepdim=True), padding[:, 1:]), dim=1)
            tokens = self.weather(weather) + self.position
            use_conv = hasattr(self, "conv_norm")
            for index, layer in enumerate(self.encoder):
                if use_conv and index == 1:
                    valid = (~padding).unsqueeze(-1).to(tokens.dtype)
                    masked = tokens * valid
                    normalized = self.conv_norm(masked).transpose(1, 2)
                    residual3 = self.conv3(normalized).transpose(1, 2)
                    residual5 = self.conv5(normalized).transpose(1, 2)
                    gate = torch.tanh(self.conv_gate)
                    tokens = tokens + valid * (gate[0] * residual3 + gate[1] * residual5)
                tokens = layer(tokens, src_key_padding_mask=padding)
            if memory is not None:
                unavailable = memory_padding.all(dim=1)
                keys = torch.cat((memory_padding[:, :1] & ~unavailable[:, None], memory_padding[:, 1:]), dim=1)
                values = self.memory_norm(self.memory(memory) + self.memory_position)
                context, _ = self.cross(self.query_norm(tokens), values, values, key_padding_mask=keys,
                                        need_weights=False)
                tokens = tokens + torch.where(unavailable[:, None, None], 0., context)
            target_weather = self.norm(tokens[:, 6:30])
            target_hours = target_weather[:, :, None, :]
            if bypass_width:
                if bypass is None or bypass_mask is None:
                    raise ValueError("Pointwise bypass inputs require bypass and bypass_mask")
                valid = bypass_mask.bool()
                values = torch.where(valid, bypass, torch.zeros_like(bypass))
                residual = self.bypass(values)
                valid_hour = valid.any(dim=-1, keepdim=True)
                residual = torch.where(valid_hour, residual, torch.zeros_like(residual))
                target_hours = target_hours + residual[:, :, None, :]
            history_embedding = self.history(history)
            if hasattr(self, "exogenous_cross"):
                batch_size = history_embedding.shape[0]
                turbine_count = history_embedding.shape[2]
                focused = batch_size * turbine_count
                weather_keys = self.exogenous_key_norm(
                    target_weather.unsqueeze(1).expand(batch_size, turbine_count, 24, width)
                    .reshape(focused, 24, width))
                history_queries = self.exogenous_query_norm(
                    history_embedding.permute(0, 2, 1, 3).reshape(focused, 24, width))
                target_padding = padding[:, 6:30]
                target_padding = torch.cat((
                    target_padding[:, :1] & ~target_padding.all(dim=1, keepdim=True),
                    target_padding[:, 1:],
                ), dim=1)
                key_padding_mask = (target_padding.unsqueeze(1)
                                    .expand(batch_size, turbine_count, 24)
                                    .reshape(focused, 24))
                exogenous_context, _ = self.exogenous_cross(
                    history_queries, weather_keys, weather_keys,
                    key_padding_mask=key_padding_mask, need_weights=False)
                exogenous_context = self.exogenous_norm(exogenous_context)
                exogenous_context = (exogenous_context.reshape(batch_size, turbine_count, 24, width)
                                     .permute(0, 2, 1, 3))
                target_hours = target_hours + self.exogenous_gate * exogenous_context
            joint = target_hours + self.turbine.weight + history_embedding
            if self.turbine_channels:
                target_weather = weather[:, 6:30]
                turbines = torch.tensor(self.turbine_channels, dtype=torch.long, device=weather.device)
                masks = self.raw_weather_channels + turbines
                wind = target_weather[..., turbines]
                valid = target_weather[..., masks]
                condition = torch.stack((wind, valid), dim=-1)
                hidden = torch.nn.functional.gelu(self.wind_cond(condition) + self.turbine.weight[None, None, :, :])
                gamma, beta = self.film(hidden).chunk(2, dim=-1)
                gate = valid.unsqueeze(-1)
                joint = joint * (1.0 + gate * gamma) + gate * beta
            normalized = self.head(joint).sigmoid()
            if quantiles:
                samples = normalized.unflatten(-1, (6, quantiles)).transpose(1, 2).flatten(2, 3)
                return samples.sort(dim=-1).values * capacity[None, :, None, None]
            return normalized.transpose(1, 2).flatten(2) * capacity[None, :, None]

    return DayTransformer()


def multitask_loss(predicted, observed, capacity, fleet_capacity, turbine_weight, fleet_weight, beta, gamma, smooth_beta):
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


def train_transformer(arrays, settings):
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

    def loss(estimate, reference, capacity, fleet_capacity, turbine_weight, fleet_weight):
        if levels is None:
            objective = multitask_loss(estimate, reference, capacity, fleet_capacity, turbine_weight, fleet_weight,
                                       settings["beta"], settings["gamma"], settings["smooth_beta"])
        else:
            objective = quantile_pinball(estimate, reference, capacity, turbine_weight, levels)
        if weight := settings.get("pass_weight"):
            point = estimate
            if levels is not None:
                numerator, denominator = gx_bayes_terms(estimate, capacity)
                point = numerator / denominator
            objective = objective + weight * borderline_pass_loss(point, reference, fleet_capacity, settings["pass_slope"])
        return objective

    old_determinism = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    devices = [torch.cuda.current_device()] if device == "cuda" else []
    final_capacity = tensors["refit_capacity"]
    bypass_channels = int(tensors["predict_bypass"].shape[-1]) if use_bypass else 0
    mean = torch.zeros((len(tensors["predict_weather"]), len(final_capacity), 144), device=device)
    mass = torch.zeros_like(mean) if levels is not None else None

    def fit(split, seed, epochs, *, select_epoch=False):
        capacity, fleet_capacity = tensors[f"{split}_capacity"], tensors[f"{split}_fleet_capacity"]
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            memory_width = tensors[f"{split}_memory"].shape[-1] if use_memory else 0
            bypass_width = tensors[f"{split}_bypass"].shape[-1] if use_bypass else 0
            network = build_transformer(tensors[f"{split}_weather"].shape[-1], len(capacity), settings,
                                        memory_width=memory_width, bypass_width=bypass_width,
                                        turbine_channels=settings.get("turbine_channels", ()),
                                        raw_weather_channels=settings.get("raw_weather_channels")).to(device)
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
            raise ValueError("Transformer early stopping did not find a finite inner-fold loss")
        return network.eval(), {"seed": seed, "epochs_run": epoch, "best_epoch": best_epoch, "inner_loss": best}

    try:
        early_stop = settings.get("early_stop")
        seed_records = early_stop if early_stop is not None else [
            fit("train", seed, settings["epochs"], select_epoch=True)[1] for seed in settings["seeds"]
        ]
        exported_states = []
        for record in seed_records:
            network, _ = fit("refit", record["seed"], record["best_epoch"])
            if export_path := os.environ.get("WINDPOWER_EXPORT_TRANSFORMER_PATH"):
                exported_states.append({k: v.detach().cpu() for k, v in network.state_dict().items()})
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
    if export_path := os.environ.get("WINDPOWER_EXPORT_TRANSFORMER_PATH"):
        torch.save({"state_dicts": exported_states}, export_path)
    predictions = (mean if mass is None else mean / mass).cpu().numpy()
    return predictions, {
        "torch": str(torch.__version__), "python": platform.python_version(),
        "requested_device": requested, "device": device,
        "device_name": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "parameters": sum(parameter.numel() for parameter in network.parameters()),
        "bypass_channels": bypass_channels,
        "elapsed_seconds": perf_counter() - started, "seeds": seed_records,
        "early_stopping_reused": early_stop is not None,
    }


def train_rolling_transformer(arrays, settings):
    """A short lead head over the SCADA lag tokens available at each rolling issue."""
    started = perf_counter()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from torch import nn

    use_cuda = settings["device"] != "cpu" and torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    torch.set_num_threads(1)
    x, future, labels = (torch.as_tensor(arrays[name], device=device) for name in ("x", "future", "labels"))
    known = torch.isfinite(labels)
    labels = torch.where(known, labels, 0.)
    width = settings["d_model"]
    lag_count = x.shape[1] // 2 - 2

    class RollingTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(2, width)
            self.position = nn.Parameter(torch.empty(lag_count, width))
            nn.init.normal_(self.position, std=.02)
            self.encoder = transformer_layers(settings)
            self.norm = nn.LayerNorm(width)
            self.output = nn.Linear(width + 2, labels.shape[1])

        def forward(self, values):
            values, mask = values.chunk(2, dim=-1)
            lags = torch.stack((values[:, :-2], mask[:, :-2]), dim=-1)
            tokens = self.projection(lags) + self.position
            for layer in self.encoder:
                tokens = layer(tokens, src_key_padding_mask=mask[:, :-2] == 0)
            return self.output(torch.cat((self.norm(tokens[:, 0]), values[:, -2:]), dim=-1))

    old_determinism = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if use_cuda else []):
            torch.manual_seed(settings["random_state"])
            model = RollingTransformer().to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
            batch_size = settings["batch_size"]
            for _ in range(settings["epochs"]):
                for indices in torch.randperm(len(x), device=device).split(batch_size):
                    opt.zero_grad(set_to_none=True)
                    residual = (model(x[indices]) - labels[indices]).square() * known[indices]
                    denominator = known[indices].sum(axis=-1).clamp_min(1)
                    (residual.sum(axis=-1) / denominator + 1e-8).sqrt().mean().backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                predictions = torch.cat([model(batch) for batch in future.split(batch_size)], dim=0).cpu().numpy()
    finally:
        torch.use_deterministic_algorithms(old_determinism)
    return predictions, {
        "device": device, "torch": str(torch.__version__),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "elapsed_seconds": perf_counter() - started,
    }


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    with np.load(source, allow_pickle=False) as data:
        settings = json.loads(data["config"].item())
        arrays = {name: data[name] for name in data.files if name != "config"}
    train = train_rolling_transformer if settings.get("rolling") else train_transformer
    predictions, runtime = train(arrays, settings)
    np.savez(destination, predictions=predictions, runtime=json.dumps(runtime))
