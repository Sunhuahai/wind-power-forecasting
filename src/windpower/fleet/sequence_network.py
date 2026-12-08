"""Train an issued-day power network in the project's or a local CUDA runtime."""
from __future__ import annotations

import json
import os
import platform
import sys

import numpy as np


def train_network(x, y, multiplier, config, weighted):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from torch import nn

    device = config.get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("The selected PyTorch environment cannot use CUDA")
    torch.set_num_threads(1)
    x = torch.as_tensor(x, device=device)
    known = torch.as_tensor(np.isfinite(y), device=device)
    y = torch.as_tensor(np.where(np.isfinite(y), y, 0.).astype(np.float32), device=device)
    weights = torch.as_tensor(multiplier.astype(np.float32), device=device)
    denominator = y.clamp_min(.2) if weighted else torch.ones_like(y)
    devices = [torch.cuda.current_device()] if device == "cuda" else []
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(config["random_state"])
            network = nn.Sequential(nn.Linear(x.shape[1], config["hidden_size"]), nn.GELU(),
                                    nn.Linear(config["hidden_size"], y.shape[1])).to(device)
            optimizer = torch.optim.AdamW(network.parameters(), lr=config["learning_rate"])
            for _ in range(config["epochs"]):
                for batch in torch.randperm(len(x)).split(config["batch_size"]):
                    optimizer.zero_grad()
                    forecast = network(x[batch])
                    error = ((forecast - y[batch]) / denominator[batch]).square()
                    per_day = (error * weights[batch] * known[batch]).sum(axis=1) / known[batch].sum(axis=1)
                    (per_day + 1e-8).sqrt().mean().backward()
                    optimizer.step()
    finally:
        torch.use_deterministic_algorithms(previous_determinism)
    layers = [value.detach().cpu().numpy() for value in network.parameters()]
    return layers, {
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "device": device,
        "device_name": torch.cuda.get_device_name() if device == "cuda" else "CPU",
    }


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    with np.load(source, allow_pickle=False) as data:
        settings = json.loads(data["config"].item())
        layers, runtime = train_network(data["x"], data["y"], data["multiplier"], settings["params"], settings["weighted"])
    np.savez(destination, *layers, runtime=json.dumps(runtime))
