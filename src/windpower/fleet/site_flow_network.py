"""Conditional rational-quadratic spline flow for hourly site-wind residuals.

One-dimensional flow per forecast hour: context features (IFS ensemble, spatial
aggregates, analogue correction, clock) condition a monotone spline over the
standardized observed-minus-ensemble wind residual. Prediction returns the
p10/p50/p90 residual quantiles per hour; inverse CDF values come from bisection
on the monotone spline, which avoids quadratic root-selection failures.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np


def build_flow(context_dim, hidden, bins, bound=4.):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ConditionalSplineFlow(nn.Module):
        def __init__(self):
            super().__init__()
            self.bins = bins
            self.bound = float(bound)
            self.trunk = nn.Sequential(
                nn.Linear(context_dim, hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.SiLU(),
            )
            self.head = nn.Linear(hidden, 3 * bins + 1)

        def parameters_for(self, context):
            raw = self.head(self.trunk(context))
            widths = torch.softmax(raw[:, :self.bins], dim=-1) * (2 * self.bound)
            heights = torch.softmax(raw[:, self.bins:2 * self.bins], dim=-1) * (2 * self.bound)
            derivatives = F.softplus(raw[:, 2 * self.bins:]) + 1e-3
            xknots = torch.cat((-self.bound * torch.ones_like(widths[:, :1]),
                                torch.cumsum(widths, dim=-1) - self.bound), dim=-1)
            yknots = torch.cat((-self.bound * torch.ones_like(heights[:, :1]),
                                torch.cumsum(heights, dim=-1) - self.bound), dim=-1)
            return widths, heights, derivatives, xknots, yknots

        @staticmethod
        def _gather(knots, index):
            return knots.gather(-1, index.unsqueeze(-1)).squeeze(-1)

        def _spline(self, x, widths, heights, derivatives, xknots, yknots):
            index = (torch.searchsorted(xknots, x.unsqueeze(-1), right=True).squeeze(-1) - 1).clamp(
                0, self.bins - 1)
            wk = self._gather(widths, index)
            xk = self._gather(xknots, index)
            yk = self._gather(yknots, index)
            yk1 = self._gather(yknots, index + 1)
            dk = self._gather(derivatives, index)
            dk1 = self._gather(derivatives, index + 1)
            xi = (x - xk) / wk
            slope = (yk1 - yk) / wk
            denom = slope + (dk1 + dk - 2 * slope) * xi * (1 - xi)
            numerator = slope * xi ** 2 + dk * xi * (1 - xi)
            y = yk + (yk1 - yk) * numerator / denom
            dy = slope ** 2 * (dk1 * xi ** 2 + 2 * slope * xi * (1 - xi) + dk * (1 - xi) ** 2) / denom ** 2
            return y, dy.log().clamp(-20., 20.), index, xi

        def forward(self, x, context):
            widths, heights, derivatives, xknots, yknots = self.parameters_for(context)
            inside = x.abs() < self.bound
            y_inside, logdet_inside, _, _ = self._spline(x, widths, heights, derivatives, xknots, yknots)
            y = torch.where(inside, y_inside, x)
            logdet = torch.where(inside, logdet_inside, torch.zeros_like(x))
            return y, logdet

        def inverse(self, z, context, iterations=48):
            widths, heights, derivatives, xknots, yknots = self.parameters_for(context)
            inside = z.abs() < self.bound
            index = (torch.searchsorted(yknots, z.unsqueeze(-1), right=True).squeeze(-1) - 1).clamp(
                0, self.bins - 1)
            wk = self._gather(widths, index)
            xk = self._gather(xknots, index)
            yk = self._gather(yknots, index)
            yk1 = self._gather(yknots, index + 1)
            dk = self._gather(derivatives, index)
            dk1 = self._gather(derivatives, index + 1)
            lo, hi = torch.zeros_like(z), torch.ones_like(z)
            for _ in range(iterations):
                mid = 0.5 * (lo + hi)
                slope = (yk1 - yk) / wk
                denom = slope + (dk1 + dk - 2 * slope) * mid * (1 - mid)
                value = yk + (yk1 - yk) * (slope * mid ** 2 + dk * mid * (1 - mid)) / denom
                too_low = value < z
                lo = torch.where(too_low, mid, lo)
                hi = torch.where(too_low, hi, mid)
            x = xk + 0.5 * (lo + hi) * wk
            return torch.where(inside, x, z)

    return ConditionalSplineFlow()


def train_flow(arrays, params):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = params["device"]
    raw = arrays["features"]
    # Fixed physical scales, no statistics from unissued days (same convention as the graph worker).
    scaled = raw / np.array([10.] * 13 + [1., 1.])
    context_np = np.concatenate((np.where(np.isfinite(scaled), scaled, 0.),
                                 np.isfinite(raw)), axis=-1).astype(np.float32)
    context = torch.as_tensor(context_np, device=device)
    context_flat = context.reshape(-1, context.shape[-1])
    quantiles = np.full((*raw.shape[:2], 3), np.nan)
    levels = torch.tensor([.1, .5, .9], device=device)
    z_levels = torch.erfinv(2 * levels - 1) * np.sqrt(2.)
    for left, stop, first, right in arrays["windows"]:
        train_target = arrays["target"][left:stop, 6:30]
        finite = np.isfinite(train_target)
        if not finite.any():
            raise ValueError("No complete site wind hours for flow training")
        center = float(np.nanmean(train_target))
        scale = float(np.nanstd(train_target)) or 1.
        torch.manual_seed(params["random_state"])
        model = build_flow(context.shape[-1], params["hidden_size"], params.get("bins", 6)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"])
        rows, values = [], []
        for day in range(int(left), int(stop)):
            for hour in range(6, 30):
                value = arrays["target"][day, hour - 6]
                if np.isfinite(value):
                    rows.append(day * 36 + hour)
                    values.append(value)
        rows = torch.as_tensor(rows, device=device)
        values = torch.as_tensor(np.asarray(values, dtype=np.float32), device=device)
        for _ in range(params["epochs"]):
            order = torch.randperm(len(rows), device=device)
            for batch in order.split(params["batch_days"] * 24):
                z, logdet = model(values[batch].sub(center).div(scale), context_flat[rows[batch]])
                logpdf = -0.5 * z ** 2 - 0.5 * np.log(2 * np.pi) + logdet
                loss = -logpdf.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
        with torch.no_grad():
            model.eval()
            block = context[first:right].reshape(-1, context.shape[-1])
            lifted = block.repeat_interleave(len(levels), dim=0)
            z = z_levels.repeat(len(block))
            samples = model.inverse(z, lifted).reshape(len(block), len(levels)).cpu().numpy()
            quantiles[first:right] = (samples * scale + center).reshape(right - first, 36, 3)
    return {"quantiles": quantiles}, {"parameters": sum(p.numel() for p in model.parameters()),
                                      "torch": str(torch.__version__), "device": device,
                                      "folds": len(arrays["windows"])}


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    with np.load(source, allow_pickle=False) as data:
        predictions, runtime = train_flow(data, json.loads(data["config"].item()))
    np.savez(destination, **predictions, runtime=json.dumps(runtime))
