"""Aggregate seeds without merging distinct model/data configurations."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/sct-matplotlib')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import yaml


def plot_results(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    series = defaultdict(lambda: defaultdict(list))
    rows = []
    for path in sorted(root.rglob('run.json')):
        run = json.loads(path.read_text())
        config = yaml.safe_load((path.parent / 'config.yaml').read_text())
        model, data = config['model'], config['data']
        # Full configuration except architecture/depth is part of the series key.
        signature = json.dumps({'model': {k: v for k, v in model.items()
                                           if k not in ('architecture', 'n_layers')},
                                'data': data,
                                'training': {k: v for k, v in config['training'].items()
                                             if k != 'seed'},
                                'runtime': {'name': run['name'], 'precision': run['precision']}}, sort_keys=True)
        import hashlib
        tag = hashlib.sha256(signature.encode()).hexdigest()[:6]
        architecture = model['architecture']
        readout = model.get('readout', 'last')
        label = f"{architecture}/{readout} L{model['n_layers']} {tag}"
        history_path = path.parent / 'history.csv'
        if history_path.exists():
            history = list(csv.DictReader(history_path.open()))
            for row in history:
                for metric, key in [('steps', 'step'), ('compute', 'train_flops_estimate')]:
                    series[(metric, label)][float(row[key])].append(float(row['validation_accuracy']))
                for kind, column in (('train', 'train_loss'), ('validation', 'validation_loss')):
                    series[('loss', label + ' ' + kind)][float(row['step'])].append(float(row[column]))
                if row.get('train_accuracy'):
                    series[('training_accuracy', label)][float(row['step'])].append(float(row['train_accuracy']))
        test_path = path.parent / 'test.json'
        if test_path.exists():
            result = json.loads(test_path.read_text())
            rows.append({'run': str(path.parent), 'architecture': architecture,
                         'readout': readout,
                         'seed': result['seed'], 'layers': model['n_layers'],
                         'parameters': run['parameters'], 'test_accuracy': result['metrics']['accuracy'],
                         'train_flops_estimate': result['train_flops_estimate']})
            for group, values in result['metrics']['groups'].items():
                key, value = group.split('=', 1)
                metric = {'hops': 'reasoning_depth', 'input_length': 'input_length',
                          'queried_position': 'queried_position'}.get(key)
                if metric:
                    series[(metric, label)][float(value)].append(values['accuracy'])
            series[('transformer_depth', f'{architecture}/{readout} {tag}')][model['n_layers']].append(result['metrics']['accuracy'])
    axes = {'steps': ('Training steps', 'Validation accuracy'),
            'loss': ('Training steps', 'Cross entropy loss'),
            'training_accuracy': ('Training steps', 'Training batch accuracy'),
            'compute': ('Estimated dense training FLOPs', 'Validation accuracy'),
            'reasoning_depth': ('Reasoning depth (negative queries: matched positive hops)', 'Test accuracy'),
            'input_length': ('Input slots (including left padding)', 'Test accuracy'),
            'transformer_depth': ('Transformer blocks', 'Test accuracy'),
            'queried_position': ('Queried pair / digit position (zero based)', 'Test accuracy')}
    manifest = {}
    for metric, (xlabel, ylabel) in axes.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        plotted = False
        manifest[metric] = []
        for (name, label), points in series.items():
            if name != metric:
                continue
            x = sorted(points)
            mean = np.array([np.mean(points[t]) for t in x])
            std = np.array([np.std(points[t], ddof=1) if len(points[t]) > 1 else 0 for t in x])
            ax.plot(x, mean, marker='o', label=label)
            upper = mean + std if metric == 'loss' else np.minimum(1, mean + std)
            ax.fill_between(x, np.maximum(0, mean - std), upper, alpha=0.15)
            manifest[metric].append({'series': label, 'x': x, 'mean': mean.tolist(),
                                     'std': std.tolist(), 'n': [len(points[t]) for t in x]})
            plotted = True
        if plotted:
            ax.set(xlabel=xlabel, ylabel=ylabel, ylim=(0, None) if metric == 'loss' else (0, 1))
            ax.legend(fontsize=7)
            ax.grid(alpha=0.2)
            fig.tight_layout()
            fig.savefig(output / f'{metric}.png', dpi=150)
        plt.close(fig)
    (output / 'plot_data.json').write_text(json.dumps(manifest, indent=2))
    if rows:
        with (output / 'summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='results/comparison')
    parser.add_argument('--output', default='results/plots')
    args = parser.parse_args()
    plot_results(args.results, args.output)
