"""Float64 CUDA version of the preserved full-batch tanh/manual-Adam kernel.

All model/data/optimizer rules are inherited. This backend needs separate
numerical and useful-throughput qualification before any formal fitting.
"""
from collections import Counter
import json
import math
import os
from pathlib import Path
import runpy
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
_reference = runpy.run_path(str(ROOT/'cpu_reference_kernel.py'))
REGIONS = _reference['REGIONS']
OFFSET, SCALE = _reference['OFFSET'], _reference['SCALE']
features, forward, project = (_reference[k] for k in ['features', 'forward', 'project'])
metrics, save, sha = (_reference[k] for k in ['metrics', 'save', 'sha'])


def cuda_runtime():
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ['0', '1']:
        raise RuntimeError('Explicit physicalGPU0 or1 is required')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly the explicitly selected CUDA device is required')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.04, 0)
    if torch.cuda.mem_get_info(0)[0] < 3*2**30:
        raise RuntimeError('Selected GPU lacks3GiB free; no eviction or card substitution')
    return torch


def cuda_forward(x, parameters, torch):
    layers = [x]
    for i in range(len(parameters)//2):
        value = layers[-1] @ parameters[2*i]+parameters[2*i+1]
        layers.append(torch.tanh(value) if i < len(parameters)//2-1 else value)
    return layers


def cuda_update(x, target, weights, parameters, first, second, step, limit, lr, torch):
    progress = max(0., (step-limit/2)/(limit/2))
    rate = lr*(.1+.45*(1+math.cos(math.pi*progress)))
    layers = cuda_forward(x, parameters, torch)
    error = layers[-1]-target
    grad = 2*weights*error/target.shape[1]
    gradients = [None]*len(parameters)
    for i in range(len(layers)-2, -1, -1):
        gradients[2*i:2*i+2] = layers[i].T @ grad, grad.sum(0)
        if i:
            grad = (grad @ parameters[2*i].T)*(1-layers[i]**2)
    for i, value in enumerate(gradients):
        first[i] = .9*first[i]+.1*value
        second[i] = .999*second[i]+.001*value*value
        parameters[i] -= rate*(first[i]/(1-.9**step))/(torch.sqrt(second[i]/(1-.999**step))+1e-8)
    return error


def train(job):
    architecture, preprocessing, seed, widths, limit, lr, training, development = job
    started, cpu_started = time.perf_counter(), time.process_time()
    torch = cuda_runtime()
    device = torch.device('cuda:0')
    raw, targets_mm = features(training, preprocessing)
    dev_raw, dev_xyz = features(development, preprocessing)
    center, spread = raw.mean(0), raw.std(0)
    if not np.isfinite(spread).all() or spread.max() <= 0:
        raise RuntimeError('Invalid training feature scale')
    spread = np.maximum(spread, spread.max()*1e-6)
    train_x, dev_x = (raw-center)/spread, (dev_raw-center)/spread
    target = (targets_mm-OFFSET)/SCALE
    counts = Counter(row['site'] for row, _ in training)
    weights = np.array([1/counts[row['site']] for row, _ in training])[:, None]
    weights /= weights.sum()
    rng = np.random.default_rng(seed)
    initial = []
    for n, m in zip(widths[:-1], widths[1:], strict=True):
        initial.extend((rng.normal(0, np.sqrt(2/(n+m)), (n, m)), np.zeros(m)))
    make = lambda v: torch.tensor(v, dtype=torch.float64, device=device)
    x, y, w, dx = map(make, [train_x, target, weights, dev_x])
    params = [make(v) for v in initial]
    first, second = ([torch.zeros_like(v) for v in params] for _ in range(2))
    best, best_parameters = None, None
    history = []
    for step in range(1, limit+1):
        error = cuda_update(x, y, w, params, first, second, step, limit, lr, torch)
        if step % 50 == 0:
            coordinates = cuda_forward(dx, params, torch)[-1].cpu().numpy()*SCALE+OFFSET
            xyz = np.array([project(q) for q in coordinates])
            scores = np.linalg.norm(xyz-dev_xyz, axis=1)
            record = {'step': step, 'train_weighted_scaled_MSE': float((w*error**2).sum().item()/3),
                      **metrics(scores, development)}
            if not np.isfinite([record['train_weighted_scaled_MSE'], record['dev_score_mm']]).all():
                raise RuntimeError('Training diverged')
            history.append(record)
            if best is None or record['dev_score_mm'] < best['dev_score_mm']:
                best, best_parameters = record, [v.detach().clone() for v in params]
    if best_parameters is None:
        raise RuntimeError('No registered evaluation checkpoint')
    parameters = [v.cpu().numpy().copy() for v in best_parameters]
    native = cuda_forward(dx, best_parameters, torch)[-1].cpu().numpy()*SCALE+OFFSET
    native = np.array([project(q) for q in native])
    portable = np.array([project(q) for q in forward(dev_x, parameters)[-1]*SCALE+OFFSET])
    difference = float(np.max(abs(native-portable)))
    if difference > 1e-10:
        raise RuntimeError('Native CUDA and portable selected-weight predictions differ beyond original bound')
    key = f'{architecture}_{preprocessing}_{seed}'
    model = ROOT/(key+'.npz')
    with (ROOT/(key+'.part')).open('xb') as stream:
        np.savez_compressed(stream, *parameters, center=center, spread=spread)
    (ROOT/(key+'.part')).replace(model)
    result = {'key': key, 'architecture': architecture, 'widths': widths, 'preprocessing': preprocessing,
        'seed': seed, 'steps': limit, 'trainable_parameters': sum(v.size for v in parameters),
        'best': best, 'history': history, 'weights_sha256': sha(model),
        'wall_seconds': time.perf_counter()-started, 'CPU_seconds': time.process_time()-cpu_started,
        'training_cpu': min(os.sched_getaffinity(0)), 'backend': 'CUDA_float64_manual_Adam',
        'native_portable_selected_prediction_maximum_difference_mm': difference,
        'peak_device_allocated_MiB': torch.cuda.max_memory_allocated(0)/2**20,
        'peak_device_reserved_MiB': torch.cuda.max_memory_reserved(0)/2**20,
        'physical_GPU': os.environ['CUDA_VISIBLE_DEVICES']}
    save(ROOT/(key+'.json'), result)
    return {k: v for k, v in result.items() if k != 'history'}
