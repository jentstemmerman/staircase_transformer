"""Count FLOPs recognized by PyTorch's operator profiler, with explicit coverage.

This is a partial operator count. In particular fused SDPA and many backward
operators may report zero. It must not be called total executed hardware FLOPs.
"""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from src.benchmarks import make_dataset
from src.benchmarks.graph_reachability import collate
from src.models import ModelConfig, TransformerClassifier
from src.training.metrics import flop_estimate
from src.training.trainer import load_config, runtime, seed_everything, sync, write_json


def profile(config, output):
    seed_everything(config['training'].get('seed', 0))
    device, amp, scaler, precision = runtime(config['training'])
    data = make_dataset(config['data'], 'train')
    model = TransformerClassifier.from_config(ModelConfig(**config['model']), data.vocab_size, data.num_classes,
                                  getattr(data, 'token_factors', None)).to(device)
    batch_size = config['training'].get('batch_size', 32)
    tokens, labels, _ = collate([data[i % len(data)] for i in range(batch_size)])
    tokens, labels = tokens.to(device), labels.to(device)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    def step():
        model.zero_grad(set_to_none=True)
        with amp():
            loss = F.cross_entropy(model(tokens).float(), labels)
        scaler.scale(loss).backward()
    step()  # warmup before profiling
    sync(device)
    with torch.profiler.profile(activities=activities, record_shapes=True, with_flops=True) as profiler:
        step()
        sync(device)
    operators = [{'operator': event.key, 'flops': event.flops, 'count': event.count}
                 for event in profiler.key_averages()]
    result = {'precision': precision, 'device': str(device),
              'recognized_operator_flops': sum(x['flops'] for x in operators),
              'coverage': 'partial forward/backward operator count; no optimizer; zero-FLOP fused attention/backward ops are uncounted',
              'algorithmic_estimate': flop_estimate(model, batch_size, tokens.shape[1]),
              'operators': operators}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/smoke.yaml')
    parser.add_argument('--output', default='results/compute_profile.json')
    args = parser.parse_args()
    profile(load_config(args.config), args.output)
