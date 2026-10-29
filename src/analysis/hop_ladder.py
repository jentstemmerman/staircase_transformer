"""Report validation-selected scores from separately trained single-hop tasks."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/sct-matplotlib')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import yaml

from src.training.trainer import write_json


def report_ladder(output):
    output = Path(output)
    status = json.loads((output / 'status.json').read_text())
    variants = {(architecture, readout)
                for architecture in status.get('architectures', ['shifted'])
                for readout in status.get('readouts', ['last', 'concat'])}
    rows, scores = [], []
    for hop in status['completed_hops']:
        directory = output / f'hops_{hop}'
        comparison = json.loads((directory / 'comparison.json').read_text())
        audit = json.loads((directory / 'dataset_audit.json').read_text())
        assert {(r['architecture'], r['readout'], r['seed']) for r in comparison['runs']} == {
            (architecture, readout, seed) for architecture, readout in variants
            for seed in status['seeds']}
        assert len(comparison['runs']) == len(variants) * len(status['seeds'])
        for run in comparison['runs']:
            run_dir = directory / run['run']
            runtime = json.loads((run_dir / 'run.json').read_text())
            test = json.loads((run_dir / 'test.json').read_text())
            history = list(csv.DictReader((run_dir / 'history.csv').open()))
            assert runtime['completed_steps'] == status['steps_per_run'] == test['step']
            assert all(value == audit['splits'][split]['fingerprint']
                       for split, value in runtime['fingerprints'].items())
            assert test['dataset_fingerprint'] == audit['splits']['test']['fingerprint']
            selected = max(history, key=lambda row: float(row['validation_accuracy']))
            assert int(selected['step']) == run['selected_step'] == test['checkpoint_step']
            rows.append(dict(run, hops=hop, final_train_accuracy=float(history[-1]['train_accuracy']),
                             final_validation_accuracy=float(history[-1]['validation_accuracy'])))
        scores.extend(dict(group, hops=hop) for group in comparison['summary'])
    write_json(output / 'ladder_summary.json', {'status': status, 'runs': rows, 'summary': scores,
               'dataset_fingerprints_and_selection_verified': True})
    lines = ['# Random-graph hop ladder', '',
             f"State: {status['state']}. Budget: {status['steps_per_run']:,} steps per run; "
             f"seeds: {status['seeds']}.", '',
             'Each hop is a separately trained task with fresh model and optimizer state, '
             'not a curriculum or a mixed-hop task. Only data.hops changes within the ladder. '
             'The base configuration declares the training budget and a higher rejection '
             'attempt cap to allow rare long-path graphs; acceptance rules are unchanged. '
             'All scores use the earliest maximum '
             'validation-accuracy checkpoint. SD is sample SD across model seeds; the data seed '
             'is fixed. Each hop has its own audited, graph-disjoint dataset splits.', '',
             '| Positive hops | Architecture | Readout | Test mean ± seed SD |',
             '|---:|---|---|---:|']
    for group in scores:
        metric = group['test_accuracy']
        spread = f" ± {100 * metric['std']:.2f}%" if metric['std'] is not None else ''
        lines.append(f"| {group['hops']} | {group['architecture']} | {group['readout']} | "
                     f"{100 * metric['mean']:.2f}%{spread} |")
    lines.extend(['', 'Negatives are unreachable; the hop label refers to their paired positive query. '
                  'Changing the hop restriction changes the graphs accepted by the rejection sampler. '
                  'This ladder measures learnability at increasing depths, with seed variation and '
                  'optimization limits; chance-level performance alone does not identify a reasoning limit.', '',
                  'The GPU may be shared with gaming; elapsed-time throughput is not a readout speed comparison.', '',
                  '## Individual runs', '',
                  '| Hops | Architecture | Readout | Seed | Selected step | Test |',
                  '|---:|---|---|---:|---:|---:|'])
    for row in rows:
        lines.append(f"| {row['hops']} | {row['architecture']} | {row['readout']} | {row['seed']} | "
                     f"{row['selected_step']} | {100 * row['test_accuracy']:.2f}% |")
    (output / 'analysis.md').write_text('\n'.join(lines) + '\n')
    if not scores:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for architecture, readout in sorted(variants):
        groups = [group for group in scores if (group['architecture'], group['readout']) ==
                  (architecture, readout)]
        ax.errorbar([g['hops'] for g in groups], [g['test_accuracy']['mean'] for g in groups],
                    yerr=[g['test_accuracy']['std'] or 0 for g in groups], marker='o',
                    capsize=4, label=f'{architecture}/{readout}')
    ax.axhline(.5, color='gray', linestyle='--', linewidth=1)
    ax.set(xlabel='Positive shortest-path hops (separate training runs)',
           ylabel='Validation-selected test accuracy', ylim=(0, 1),
           xticks=list(range(1, status['max_hops'] + 1)))
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'test_by_hops.png', dpi=150)
    plt.close(fig)


def compare_ladders(reference, baseline):
    """Compare completed matching tasks without altering the reference artifacts."""
    reference, baseline = Path(reference), Path(baseline)
    reports = [json.loads((root / 'ladder_summary.json').read_text())
               for root in (reference, baseline)]
    first, second = (report['status'] for report in reports)
    for key in ('steps_per_run', 'seeds', 'max_hops'):
        if first[key] != second[key]:
            raise ValueError(f'Ladders differ in {key}')
    if first['state'] != 'complete':
        raise ValueError('Reference ladder must be complete')
    for hop in second['completed_hops']:
        directories = [root / f'hops_{hop}' for root in (reference, baseline)]
        configs = [yaml.safe_load((directory / 'base_config.yaml').read_text())
                   for directory in directories]
        for config in configs:
            config['model'].pop('architecture', None)
            config['model'].pop('readout', None)
        if configs[0] != configs[1]:
            raise ValueError(f'Non-architecture settings differ at hop {hop}')
        audits = [json.loads((directory / 'dataset_audit.json').read_text())
                  for directory in directories]
        if audits[0] != audits[1]:
            raise ValueError(f'Dataset audits differ at hop {hop}')
    groups = [dict(group, source=str(root))
              for root, report in zip((reference, baseline), reports)
              for group in report['summary']]
    variants = sorted({(g['architecture'], g['readout']) for g in groups})
    if len({(g['hops'], g['architecture'], g['readout']) for g in groups}) != len(groups):
        raise ValueError('Ladders contain overlapping model variants')
    write_json(baseline / 'architecture_comparison.json', {
        'baseline_state': second['state'], 'reference': str(reference),
        'completed_baseline_hops': second['completed_hops'],
        'matched_configs_and_datasets_verified': True, 'summary': groups})
    lines = ['# Matched Transformer architecture comparison', '',
             f"Baseline state: {second['state']}. {second['steps_per_run']:,} steps per run; "
             f"seeds {second['seeds']}.", '',
             'Scores are validation-selected test mean ± sample seed SD. Each hop '
             'uses separate fresh training runs. Model architecture/readout varies; '
             'other declared settings and full dataset audits match across roots. '
             'Pending baseline stages have no measured score yet.', '',
             '| Positive hops | ' + ' | '.join(f'{a}/{r}' for a, r in variants) + ' |',
             '|---:|' + '---:|' * len(variants)]
    lookup = {(g['hops'], g['architecture'], g['readout']): g['test_accuracy'] for g in groups}
    for hop in range(1, second['max_hops'] + 1):
        cells = []
        for architecture, readout in variants:
            metric = lookup.get((hop, architecture, readout))
            if metric is None:
                cells.append('pending')
            else:
                spread = f" ± {100 * metric['std']:.2f}%" if metric['std'] is not None else ''
                cells.append(f"{100 * metric['mean']:.2f}%{spread}")
        lines.append(f'| {hop} | ' + ' | '.join(cells) + ' |')
    (baseline / 'architecture_comparison.md').write_text('\n'.join(lines) + '\n')
    fig, ax = plt.subplots(figsize=(7, 4))
    for architecture, readout in variants:
        values = sorted((g for g in groups if (g['architecture'], g['readout']) ==
                         (architecture, readout)), key=lambda g: g['hops'])
        ax.errorbar([g['hops'] for g in values], [g['test_accuracy']['mean'] for g in values],
                    yerr=[g['test_accuracy']['std'] or 0 for g in values], marker='o',
                    capsize=4, label=f'{architecture}/{readout}')
    ax.axhline(.5, color='gray', linestyle='--', linewidth=1)
    ax.set(xlabel='Positive shortest-path hops (separate training runs)',
           ylabel='Validation-selected test accuracy', ylim=(0, 1),
           xticks=list(range(1, second['max_hops'] + 1)))
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(baseline / 'architecture_comparison.png', dpi=150)
    plt.close(fig)
