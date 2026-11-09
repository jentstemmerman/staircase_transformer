"""Matched graph one-hop pretraining and two-hop weight-transfer experiment."""

import argparse
import copy
from pathlib import Path
from statistics import mean, stdev

from .trainer import evaluate_checkpoint, load_config, train, write_json


def transfer_plan(base, seeds):
    if base['data'].get('task') != 'graph':
        raise ValueError('Hop transfer requires graph reachability')
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Provide distinct training seeds')
    runs = []
    for seed in seeds:
        for variant in ('normal', 'staircase_sigreg'):
            config = copy.deepcopy(base)
            config['training']['seed'] = seed
            config['training'].pop('regularizer', None)
            if variant == 'normal':
                config['model'].update(architecture='causal', readout='last')
            else:
                config['model'].update(architecture='shifted', readout='concat',
                                       retain_input_slots=True)
                config['training']['regularizer'] = copy.deepcopy(
                    base['study']['staircase_regularizer'])
            config.pop('study', None)
            one, two = copy.deepcopy(config), copy.deepcopy(config)
            one['data']['hops'], two['data']['hops'] = [1], [2]
            runs.append((f'{variant}_seed{seed}', variant, seed, one, two))
    return runs


def report(output, rows):
    write_json(output / 'summary.json', {'runs': rows})
    lines = ['# One-hop to two-hop transfer', '',
             'Best validation checkpoint initializes stage two; optimizer and LR schedule restart.',
             'Both stages have the same step budget. Test sets do not select checkpoints.',
             'Staircase appends slots and uses per-example SIGReg.', '',
             '| Model | Seed | One-hop test | Two-hop before | Two-hop after | One-hop after |',
             '|---|---:|---:|---:|---:|---:|']
    keys = ('one_hop_test', 'two_hop_before', 'two_hop_test', 'one_hop_after')
    for row in rows:
        values = ' | '.join(f'{row[k]:.2%}' for k in keys)
        lines.append(f"| {row['variant']} | {row['seed']} | {values} |")
    for variant in ('normal', 'staircase_sigreg'):
        group = [r for r in rows if r['variant'] == variant]
        if len(group) > 1:
            scores = [r['two_hop_test'] for r in group]
            lines.extend(['', f'{variant} two-hop test: {mean(scores):.2%} '
                          f'± {stdev(scores):.2%} (sample SD, n={len(scores)}).'])
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def run_transfer(base, output, seeds):
    plan = transfer_plan(base, seeds)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    status = {'state': 'running', 'completed': [], 'steps_per_stage': base['training']['steps'],
              'seeds': list(seeds), 'checkpoint_selection': 'best_one_hop_validation',
              'stage_two_optimizer': 'reset'}
    write_json(output / 'status.json', status)
    try:
        for name, variant, seed, one, two in plan:
            directory = output / name
            status['active_run'] = name
            status['stage'] = 'one_hop'
            write_json(output / 'status.json', status)
            print(f'=== {name}: one-hop pretraining ===', flush=True)
            train(one, directory / 'one_hop')
            source = directory / 'one_hop' / 'best.pt'
            one_result = evaluate_checkpoint(source, 'test')
            before = evaluate_checkpoint(source, 'test', {'hops': [2]},
                                         output=directory / 'two_hop_before.json')
            status['stage'] = 'two_hop'
            write_json(output / 'status.json', status)
            print(f'=== {name}: two-hop fine-tuning ===', flush=True)
            train(two, directory / 'two_hop', initialize_from=source)
            selected = directory / 'two_hop' / 'best.pt'
            after = evaluate_checkpoint(selected, 'test')
            retained = evaluate_checkpoint(selected, 'test', {'hops': [1]},
                                           output=directory / 'one_hop_after.json')
            rows.append({'run': name, 'variant': variant, 'seed': seed,
                         'one_hop_test': one_result['metrics']['accuracy'],
                         'two_hop_before': before['metrics']['accuracy'],
                         'two_hop_test': after['metrics']['accuracy'],
                         'one_hop_after': retained['metrics']['accuracy'],
                         'source_step': one_result['checkpoint_step'],
                         'selected_two_hop_step': after['checkpoint_step']})
            report(output, rows)
            status['completed'].append(name)
            write_json(output / 'status.json', status)
    except Exception as error:
        status.update(state='failed', error=f'{type(error).__name__}: {error}')
        write_json(output / 'status.json', status)
        raise
    status.update(state='complete', active_run=None, stage=None)
    write_json(output / 'status.json', status)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/graph_one_to_two_hop.yaml')
    parser.add_argument('--output', required=True)
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--steps', type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.steps is not None:
        if args.steps < 1:
            parser.error('--steps must be positive')
        config['training']['steps'] = args.steps
        config['training']['eval_every'] = min(config['training']['eval_every'], args.steps)
    run_transfer(config, args.output, args.seeds or config['study']['seeds'])
