"""Local forecast downscaling on a 3×3 directed wind graph and 36-hour sequence."""
from __future__ import annotations

import json
import os
import sys

import numpy as np


def graph_inputs(wind):
    """Row order north to south. Adjacency[receiver, sender] favours incoming flow."""
    if wind.ndim != 4 or wind.shape[-2:] != (9, 2):
        raise ValueError("Expected nine row-major U/V vectors per forecast hour")
    x, y = np.meshgrid([-1., 0., 1.], [1., 0., -1.])
    xy = np.stack((x.ravel(), y.ravel()), axis=-1)
    delta = xy[:, None] - xy[None, :]
    edges = (np.abs(delta).sum(-1) == 1)
    known = np.isfinite(wind).all(axis=-1)
    uv = np.where(known[..., None], wind, 0.)
    speed = np.linalg.norm(uv, axis=-1, keepdims=True)
    unit = uv / np.maximum(speed, 1.)
    alignment = np.einsum("btsc,rsc->btrs", unit, delta)
    weights = np.exp(alignment) * edges * known[..., None, :]
    weights /= np.maximum(weights.sum(-1, keepdims=True), 1e-8)
    nodes = np.concatenate((uv / 10., speed / 10., np.broadcast_to(xy, uv.shape), known[..., None]), axis=-1)
    return nodes.astype("f4"), weights.astype("f4")


def network(width, site_channels, risk):
    import torch
    from torch import nn

    class SiteGraph(nn.Module):
        def __init__(self):
            super().__init__()
            self.encode = nn.Linear(6, width)
            # Two hops connect each corner to the centre on the four-neighbour graph.
            self.steps = nn.ModuleList([
                nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
                for _ in range(2)
            ])
            self.site = nn.Linear(width + site_channels, width)
            self.time = nn.ModuleList([
                nn.Sequential(nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.SiLU(),
                              nn.Conv1d(width, width, 1)) for d in (1, 3)
            ])
            self.decode = nn.Linear(width, 1)
            self.risk = nn.Linear(width, 1) if risk else None

        def forward(self, nodes, edges, site):
            state = self.encode(nodes)
            for layer in self.steps:
                incoming = edges @ state
                state = state + layer(torch.cat((state, incoming), dim=-1))
            hidden = self.site(torch.cat((state[:, :, 4], site), dim=-1)).transpose(1, 2)
            # Both sides of every hour are forecasts from the same admissible issue.
            for layer in self.time:
                hidden = hidden + layer(hidden)
            decoded = hidden.transpose(1, 2)
            return self.decode(decoded).squeeze(-1), self.risk(decoded).squeeze(-1) if self.risk else None

    return SiteGraph()


def train_graph(arrays, params):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = params["device"]
    nodes, edges = graph_inputs(arrays["wind"])
    if params.get("ablation") == "centre_only":
        # Identical weights and layers. Only the central node can influence the decoder.
        edges = np.broadcast_to(np.eye(9, dtype="f4"), edges.shape).copy()
    raw = arrays["features"]
    # Fixed physical scales, no statistics from unissued days.
    scaled = raw / np.array([10.] * 13 + [1., 1.])
    site = np.concatenate((np.where(np.isfinite(scaled), scaled, 0.), np.isfinite(raw)), axis=-1)
    inputs = [torch.as_tensor(x, device=device, dtype=torch.float32) for x in (nodes, edges, site)]
    target = torch.as_tensor(arrays["target"], device=device, dtype=torch.float32)
    valid = torch.isfinite(target)
    filled = target.nan_to_num()
    output = np.full(raw.shape[:2], np.nan)
    risk = params.get("low_power_risk", False)
    if risk:
        low_power = torch.as_tensor(arrays["low_power"], device=device)
        probability = np.full_like(output, np.nan)
    for i, (left, stop, first, right) in enumerate(arrays["windows"]):
        torch.manual_seed(params["random_state"])
        model = network(params["hidden_size"], site.shape[-1], risk).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"])
        for _ in range(params["epochs"]):
            order = torch.randperm(int(stop - left), device=device) + int(left)
            for batch in order.split(params["batch_days"]):
                prediction, logits = model(*(x[batch] for x in inputs))
                mask = valid[batch]
                loss = (((prediction[:, 6:30] - filled[batch]) ** 2) * mask).sum() / mask.sum().clamp_min(1)
                if risk:
                    labels = low_power[i, batch]
                    known = mask & torch.isfinite(labels)
                    bce = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits[:, 6:30], labels.nan_to_num(), reduction="none")
                    loss = loss + (bce * known).sum() / known.sum().clamp_min(1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
        with torch.no_grad():
            model.eval()
            prediction, logits = model(*(x[first:right] for x in inputs))
            output[first:right] = prediction.cpu().numpy()
            if risk:
                probability[first:right] = logits.sigmoid().cpu().numpy()
    result = {"predictions": output}
    if risk:
        result["risk"] = probability
    return result, {"parameters": sum(p.numel() for p in model.parameters()), "torch": str(torch.__version__),
                    "device": device, "folds": len(arrays["windows"])}


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    with np.load(source, allow_pickle=False) as data:
        predictions, runtime = train_graph(data, json.loads(data["config"].item()))
    np.savez(destination, **predictions, runtime=json.dumps(runtime))
