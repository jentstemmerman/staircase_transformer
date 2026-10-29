"""Audit matched readouts through backward, global clipping, and AdamW.

The last-only control holds earlier-slot classifier weights at zero by masking
their gradients. This is an audit intervention, not a model/training option.
"""

import argparse
import copy
from pathlib import Path

import torch
from torch.nn import functional as F

from src.benchmarks import make_dataset
from src.benchmarks.graph_reachability import collate
from src.models import ModelConfig, TransformerClassifier
from src.training.trainer import load_config, runtime, seed_everything, training_examples, write_json


def _backbone(model, gradients=False):
    return {name: (p.grad if gradients else p).detach().clone()
            for name, p in model.named_parameters()
            if not name.startswith('classifier.') and (not gradients or p.grad is not None)}


def _difference(a, b):
    return max((a[name] - b[name]).abs().max().item() for name in a)


def audit_readouts(config, seeds=(0, 1, 2), steps=5, device_override=None):
    config = copy.deepcopy(config)
    settings = config['training']
    if device_override is not None:
        settings['device'] = device_override
    warmup = settings.get('warmup_steps', 50)
    if not 1 <= steps <= min(warmup, settings.get('steps', 1000)):
        raise ValueError('Audit steps must lie within the configured warmup and training budget')
    device, amp, _, precision = runtime(settings)
    dataset = make_dataset(config['data'], 'train')
    batch_size = settings.get('batch_size', 32)
    clip = settings.get('grad_clip', 1.0)
    options = {**config['model'], 'architecture': 'shifted', 'readout_init': 'last_slot'}
    result = {'device': str(device), 'precision': precision, 'grad_clip': clip,
              'config': config, 'cases': []}
    for seed in seeds:
        for frozen in (False, True):
            models, optimizers, scalers = {}, {}, {}
            for mode in ('last', 'concat'):
                seed_everything(seed)
                model = TransformerClassifier.from_config(ModelConfig(**{**options, 'readout': mode}),
                                              dataset.vocab_size, dataset.num_classes,
                                              getattr(dataset, 'token_factors', None)).to(device)
                models[mode] = model
                optimizers[mode] = torch.optim.AdamW(model.parameters(), lr=settings.get('lr', 3e-4),
                                                     weight_decay=settings.get('weight_decay', 0.01))
                scalers[mode] = torch.amp.GradScaler(device.type, enabled=precision == 'float16')
            width = models['last'].config.d_model
            if frozen:
                def last_only(gradient):
                    masked = gradient.clone()
                    masked[:, :-width] = 0
                    return masked
                models['concat'].classifier.weight.register_hook(last_only)
            generator = torch.Generator().manual_seed(seed + 1234567)
            case = {'seed': seed, 'earlier_weights_held_zero': frozen, 'steps': []}
            for step in range(steps):
                indices = torch.randint(len(dataset), (batch_size,), generator=generator).tolist()
                tokens, labels, _ = collate(training_examples(dataset, indices, step, batch_size, seed))
                tokens, labels = tokens.to(device), labels.to(device)
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state(device) if device.type == 'cuda' else None
                snapshots = {}
                before = _difference(_backbone(models['last']), _backbone(models['concat']))
                for mode, model in models.items():
                    torch.set_rng_state(cpu_rng)
                    if cuda_rng is not None:
                        torch.cuda.set_rng_state(cuda_rng, device)
                    optimizer, scaler = optimizers[mode], scalers[mode]
                    for group in optimizer.param_groups:
                        group['lr'] = settings.get('lr', 3e-4) * (step + 1) / warmup
                    optimizer.zero_grad(set_to_none=True)
                    with amp():
                        logits = model(tokens)
                        loss = F.cross_entropy(logits.float(), labels)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    raw = _backbone(model, gradients=True)
                    extra_grad = model.classifier.weight.grad[:, :-width].norm().item() if mode == 'concat' else 0.0
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip,
                                                          error_if_nonfinite=not scaler.is_enabled()).item()
                    clipped = _backbone(model, gradients=True)
                    scaler.step(optimizer)
                    scaler.update()
                    snapshots[mode] = {'logits': logits.detach(), 'raw': raw, 'clipped': clipped,
                                       'norm': norm, 'extra_grad': extra_grad}
                last, concat = snapshots['last'], snapshots['concat']
                case['steps'].append({
                    'step': step + 1, 'backbone_parameters_before_max_abs': before,
                    'logits_max_abs': (last['logits'] - concat['logits']).abs().max().item(),
                    'raw_backbone_grad_max_abs': _difference(last['raw'], concat['raw']),
                    'last_global_grad_norm': last['norm'], 'concat_global_grad_norm': concat['norm'],
                    'last_clip_factor': min(1.0, clip / (last['norm'] + 1e-6)),
                    'concat_clip_factor': min(1.0, clip / (concat['norm'] + 1e-6)),
                    'extra_head_grad_norm': concat['extra_grad'],
                    'clipped_backbone_grad_max_abs': _difference(last['clipped'], concat['clipped']),
                    'backbone_parameters_after_max_abs': _difference(_backbone(models['last']),
                                                                     _backbone(models['concat'])),
                    'extra_head_weight_norm': models['concat'].classifier.weight[:, :-width].norm().item()})
            result['cases'].append(case)
            first, final = case['steps'][0], case['steps'][-1]
            print(f"seed={seed} last_only={frozen} initial_logit_diff={first['logits_max_abs']:.3g} "
                  f"grad_norms={first['last_global_grad_norm']:.4f}/{first['concat_global_grad_norm']:.4f} "
                  f"clipped_grad_diff={first['clipped_backbone_grad_max_abs']:.3g} "
                  f"final_parameter_diff={final['backbone_parameters_after_max_abs']:.3g}", flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/phase1_edge_tokens_matched_readout.yaml')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--output', default='results/readout_path_audit.json')
    args = parser.parse_args()
    result = audit_readouts(load_config(args.config), args.seeds, args.steps, args.device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
