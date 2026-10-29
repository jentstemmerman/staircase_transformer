"""Plan and run architecture/readout comparisons with matched training streams."""

import copy
from pathlib import Path
from statistics import mean, stdev

from src.models import ModelConfig
from src.models.common.factory import build_readout
from .trainer import evaluate_checkpoint, train, write_json


def comparison_plan(base, architectures, seeds, readouts=None):
    """Validate all variants before training; preserve legacy directory names."""
    runs = []
    modes = readouts if readouts is not None else [base['model'].get('readout', 'last')]
    for architecture in architectures:
        for readout in modes:
            for seed in seeds:
                config = copy.deepcopy(base)
                config['model'].update(architecture=architecture, readout=readout)
                config['training']['seed'] = seed
                c = ModelConfig(**config['model'])
                build_readout(c)
                variant = f'{architecture}_{readout}' if readouts is not None else architecture
                runs.append((f'{variant}_seed{seed}', config))
    names = [name for name, _ in runs]
    if not runs:
        raise ValueError('Comparison must contain at least one run')
    if len(set(names)) != len(names):
        raise ValueError('Comparison contains duplicate runs')
    return runs


def summarize_runs(rows):
    summaries = []
    variants = sorted({(r['architecture'], r['readout']) for r in rows})
    for architecture, readout in variants:
        group = [r for r in rows if (r['architecture'], r['readout']) == (architecture, readout)]
        summary = {'architecture': architecture, 'readout': readout, 'seeds': [r['seed'] for r in group]}
        for metric in ('validation_accuracy', 'test_accuracy', 'parameters', 'train_flops_estimate'):
            values = [r[metric] for r in group if metric in r]
            if values:
                summary[metric] = {'mean': mean(values), 'std': stdev(values) if len(values) > 1 else None}
        summaries.append(summary)
    return summaries


def run_comparison(base, output, architectures, seeds, readouts=None, evaluate_test=False):
    runs = comparison_plan(base, architectures, seeds, readouts)
    output = Path(output)
    # Refuse existing checkpoints before starting any variant.
    for name, _ in runs:
        if (output / name / 'last.pt').exists():
            raise FileExistsError(f'{output / name} already contains a run; choose a new output')
    rows = []
    for name, config in runs:
        directory = output / name
        architecture, readout = config['model']['architecture'], config['model']['readout']
        seed = config['training']['seed']
        print(f'Training {architecture}, readout {readout}, seed {seed}', flush=True)
        train(config, directory)
        validation = evaluate_checkpoint(directory / 'best.pt', 'validation')
        row = {'run': name, 'architecture': architecture, 'readout': readout, 'seed': seed,
               'parameters': validation['parameters'], 'train_flops_estimate': validation['train_flops_estimate'],
               'selected_step': validation['checkpoint_step'],
               'validation_accuracy': validation['metrics']['accuracy']}
        if evaluate_test:
            result = evaluate_checkpoint(directory / 'best.pt', 'test')
            row['test_accuracy'] = result['metrics']['accuracy']
            print(f"TEST {architecture} readout={readout} seed={seed} accuracy={row['test_accuracy']:.3f} "
                  f"loss={result['metrics']['loss']:.4f} selected_step={result['checkpoint_step']}", flush=True)
            for group, metrics in sorted(result['metrics']['groups'].items()):
                if group.startswith('hops='):
                    print(f"  {group} accuracy={metrics['accuracy']:.3f} n={metrics['count']}", flush=True)
        rows.append(row)
        summary = {'runs': rows, 'summary': summarize_runs(rows)}
        write_json(output / 'comparison.json', summary)
    for group in summary['summary']:
        metric = 'test_accuracy' if evaluate_test else 'validation_accuracy'
        score = group[metric]
        spread = f" ± {score['std']:.3f}" if score['std'] is not None else ''
        print(f"{group['architecture']} readout={group['readout']} {metric}={score['mean']:.3f}{spread} "
              f"seeds={len(group['seeds'])}", flush=True)
    return summary
