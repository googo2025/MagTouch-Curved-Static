"""Preserved random-initialized optimization math; no archived fields or weights."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
ROOT = Path(__file__).resolve().parent
REGIONS = ("lower_sidewall", "middle_sidewall", "seam_sidewall", "seam_cap", "cap_interior")
OFFSET = np.array([0., 0., 60.])
SCALE = np.array([20., 20., 60.])

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def save(path, payload):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    partial.replace(path)

def project(xyz):
    x, y, z = xyz
    angle = math.atan2(y, x)
    side = np.array([20 * math.cos(angle), 20 * math.sin(angle), np.clip(z, 0, 100)])
    direction = np.array([x, y, max(z - 100, 0.)])
    norm = np.linalg.norm(direction)
    if norm == 0:
        return side
    cap = np.array([0., 0., 100.]) + 20 * direction / norm
    return min((side, cap), key=lambda p: np.linalg.norm(p - xyz))

def forward(data, parameters):
    layers = [data]
    for i, (weight, bias) in enumerate(zip(parameters[::2], parameters[1::2], strict=True)):
        value = layers[-1] @ weight + bias
        layers.append(value if i == len(parameters) // 2 - 1 else np.tanh(value))
    return layers

def metrics(errors, development):
    positions = defaultdict(list)
    for value, (row, _) in zip(errors, development, strict=True):
        positions[(row["region"], row["site"])].append(float(value))
    region_means = {region: float(np.mean([np.mean(values)
                                         for (region_key, _), values in positions.items()
                                         if region_key == region])) for region in REGIONS}
    return {"dev_score_mm": float(np.mean(list(region_means.values()))),
            "per_region_mean_of_position_means_mm": region_means,
            "dev_pooled_p95_mm": float(np.percentile(errors, 95))}

def features(rows, preprocessing):
    data = np.stack([value for _, value in rows])
    if preprocessing == "unit_norm":
        data = data / np.linalg.norm(data, axis=1, keepdims=True)
    target = np.array([row["xyz_mm"] for row, _ in rows])
    return data, target

def train(job):
    architecture, preprocessing, seed, widths, limit, lr, training, development = job
    started = time.perf_counter()
    train_raw, targets_mm = features(training, preprocessing)
    dev_raw, dev_xyz = features(development, preprocessing)
    center = train_raw.mean(0)
    spread = train_raw.std(0)
    if not np.isfinite(spread).all() or spread.max() <= 0:
        raise RuntimeError("Invalid training feature scale")
    spread = np.maximum(spread, spread.max() * 1e-6)
    train_x, dev_x = (train_raw - center) / spread, (dev_raw - center) / spread
    target = (targets_mm - OFFSET) / SCALE
    site_counts = Counter(row["site"] for row, _ in training)
    weights = np.array([1 / site_counts[row["site"]] for row, _ in training])[:, None]
    weights = weights / weights.sum()

    rng = np.random.default_rng(seed)
    params = []
    for n, m in zip(widths[:-1], widths[1:], strict=True):
        params.extend((rng.normal(0, np.sqrt(2 / (n + m)), (n, m)), np.zeros(m)))
    first = [np.zeros_like(value) for value in params]
    second = [np.zeros_like(value) for value in params]
    best, best_parameters = None, None
    history = []
    for step in range(1, limit + 1):
        progress = max(0., (step - limit / 2) / (limit / 2))
        rate = lr * (.1 + .45 * (1 + math.cos(math.pi * progress)))
        layers = forward(train_x, params)
        error = layers[-1] - target
        grad = 2 * weights * error / target.shape[1]
        gradients = [None] * len(params)
        for i in range(len(layers) - 2, -1, -1):
            gradients[2*i:2*i+2] = layers[i].T @ grad, grad.sum(0)
            if i:
                grad = (grad @ params[2*i].T) * (1 - layers[i] ** 2)
        for i, grad in enumerate(gradients):
            first[i] = .9 * first[i] + .1 * grad
            second[i] = .999 * second[i] + .001 * grad * grad
            params[i] -= rate * (first[i] / (1 - .9**step)) / (np.sqrt(second[i] / (1 - .999**step)) + 1e-8)
        if step % 50 == 0:
            xyz = np.array([project(q) for q in forward(dev_x, params)[-1] * SCALE + OFFSET])
            scores = np.linalg.norm(xyz - dev_xyz, axis=1)
            record = {"step": step, "train_weighted_scaled_MSE": float(np.sum(weights * error**2) / 3),
                      **metrics(scores, development)}
            if not np.isfinite([record["train_weighted_scaled_MSE"], record["dev_score_mm"]]).all():
                raise RuntimeError("Training diverged")
            history.append(record)
            if best is None or record["dev_score_mm"] < best["dev_score_mm"]:
                best = record
                best_parameters = [p.copy() for p in params]
    key = f"{architecture}_{preprocessing}_{seed}"
    model = ROOT / f"{key}.npz"
    with (ROOT / f"{key}.part").open("xb") as stream:
        np.savez_compressed(stream, *best_parameters, center=center, spread=spread)
    (ROOT / f"{key}.part").replace(model)
    result = {"key": key, "architecture": architecture, "widths": widths, "preprocessing": preprocessing,
              "seed": seed, "steps": limit, "trainable_parameters": sum(v.size for v in best_parameters),
              "best": best, "history": history, "weights_sha256": sha(model), "wall_seconds": time.perf_counter()-started,
              "training_cpu": next(iter(os.sched_getaffinity(0)))}
    save(ROOT / f"{key}.json", result)
    return {k: v for k, v in result.items() if k != "history"}
